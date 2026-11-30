# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Four-rank HCCL tests for causal-document KV transport and its adjoint."""
from dataclasses import replace
from types import SimpleNamespace
import os
from typing import Any
from unittest.mock import patch

import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore.communication import init, get_rank, get_group_size
from mindspore.communication.management import GlobalComm

from hyper_parallel.core.context_parallel.dsa_interval_runtime import DSAIntervalRuntime
from hyper_parallel.platform import get_platform
from hyper_parallel.platform.mindspore.autograd_compat import enable_mindspore_backward_compat
from hyper_parallel.platform.mindspore.platform import inner_comm_all_to_all_v_op
from hyper_parallel.core.context_parallel.tnd_kv_exchange import (
    exchange_tnd_kv, plan_tnd_kv_exchange, reduce_tnd_kv_gradients,
)


def _assert_directions(counter: Any, directions: tuple) -> None:
    """Count actual backend primitive entries, including any nested autograd replay."""
    assert counter.call_count == len(directions), (counter.call_count, len(directions))
    for call, (sends, receives) in zip(counter.call_args_list, directions):
        assert tuple(call.args[2]) == sends
        assert tuple(call.args[3]) == receives
    counter.reset_mock()


def test_tnd_kv_partial_exchange() -> None:
    """Unequal messages, idle ranks and duplicate consumers preserve owner gradients."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend",
                   device_id=int(os.environ.get("DEVICE_ID", os.environ.get("LOCAL_RANK", "0"))))
    init()
    enable_mindspore_backward_compat()
    rank = get_rank()
    if get_group_size() != 4:
        raise ValueError("This routing regression requires exactly four ranks.")
    pairs = ((2, 7), (1, 5), (0, 3), (4, 6))
    owned = np.concatenate([np.arange(chunk * 4, (chunk + 1) * 4) for chunk in pairs[rank]])
    natural = np.arange(96, dtype=np.float32).reshape(32, 3)
    for gather in (False, True):
        for dtype in (ms.float32, ms.bfloat16):
            local = ms.Tensor(natural[owned], dtype)
            for ends in (tuple(range(4, 33, 4)), (2, 6, 17, 32, 32), (12, 16, 20, 24, 28, 32)):
                plans = plan_tnd_kv_exchange(ends, pairs)
                plan = replace(plans[rank], use_allgather=gather)
                with patch("hyper_parallel.platform.mindspore.platform.inner_comm_all_to_all_v_op",
                           wraps=inner_comm_all_to_all_v_op) as counter:
                    bank = exchange_tnd_kv(local, plan, GlobalComm.WORLD_COMM_GROUP)
                    active = int(plan.global_remote_rows > 0)
                    sends = tuple(3*count for count in plan.send_rows)
                    receives = tuple(3*count for count in plan.recv_rows)
                    if ends == (12, 16, 20, 24, 28, 32):
                        assert plan.global_remote_rows > 0
                        assert sum(plans[3].send_rows) == sum(plans[3].recv_rows) == 0
                    wanted = np.concatenate([np.arange(start, stop) for start, stop in plan.intervals])
                    np.testing.assert_array_equal(bank.float().asnumpy(), natural[wanted])
                    forward = ((sends, receives),) if active and not gather else ()
                    reverse = ((receives, sends),) if active and not gather else ()
                    _assert_directions(counter, forward)

                    def objective(value: ms.Tensor) -> ms.Tensor:
                        """Accumulate two consumers through the same communicated bank."""
                        selected = exchange_tnd_kv(value, plan, GlobalComm.WORLD_COMM_GROUP)
                        return (selected * (rank + 1)).sum() + (selected * 2).sum()

                    gradient = ms.grad(objective)(local).float().asnumpy()
                    _assert_directions(counter, forward + reverse)
                    expected = np.zeros_like(natural)
                    for peer, route in enumerate(plans):
                        for start, stop in route.intervals:
                            expected[start:stop] += peer + 3
                    np.testing.assert_array_equal(gradient, expected[owned])
                    explicit = tuple(ms.Tensor(np.full((block.key_interval[1] - block.key_interval[0], 3),
                                                       rank + 1, np.float32), dtype) for block in plan.blocks)
                    actual = reduce_tnd_kv_gradients(explicit, plan, GlobalComm.WORLD_COMM_GROUP)
                    expected[:] = 0
                    for peer, route in enumerate(plans):
                        for block in route.blocks:
                            expected[slice(*block.key_interval)] += peer + 1
                    np.testing.assert_array_equal(actual.float().asnumpy(), expected[owned])
                    _assert_directions(counter, reverse)
                    print(f"KV_COLLECTIVES rank={rank} dtype={dtype} global_remote={plan.global_remote_rows} "
                          f"idle={sum(plan.send_rows) == sum(plan.recv_rows) == 0} "
                          f"gather={gather} a2av_forward={len(forward)} a2av_explicit_reverse={len(reverse)}", flush=True)


def test_packed_key_interval_attention() -> None:
    """Compare real SFA and KL outputs, distinct input adjoints and physical exchanges."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend",
                   device_id=int(os.environ.get("DEVICE_ID", os.environ.get("LOCAL_RANK", "0"))))
    init()
    enable_mindspore_backward_compat()
    rank = get_rank()
    assert get_group_size() == 4
    mesh = SimpleNamespace(get_group=lambda: GlobalComm.WORLD_COMM_GROUP,
                           get_local_rank=lambda: rank, size=lambda: 4)
    runtime = DSAIntervalRuntime(mesh, share_key_value=True)
    meta = SimpleNamespace(_hp_compact_ends=(1024,), _hp_fold_pairs=None)
    plan = replace(plan_tnd_kv_exchange((1024,), tuple((2*i, 7-2*i) for i in range(4)))[rank],
                   use_allgather=True)
    rng = np.random.default_rng(130 + rank)

    def tensor(shape):
        return ms.Tensor(rng.normal(0, 0.1, shape).astype(np.float32), ms.bfloat16)

    q, key, qr = tensor((256, 32, 512)), tensor((256, 1, 576)), tensor((256, 32, 64))
    value = ms.Tensor(key[..., :512].asnumpy(), ms.bfloat16)
    qi, ki, weights = tensor((256, 16, 128)), tensor((256, 1, 128)), tensor((256, 16))
    rows = np.concatenate([np.arange(chunk*128, (chunk+1)*128) for chunk in plan.pairs[rank]])
    indices = np.broadcast_to(np.arange(2048, dtype=np.int32), (256, 1, 2048))
    indices = ms.Tensor(np.where(indices <= rows[:, None, None], indices, -1).astype(np.int32))
    scale = 576 ** -0.5
    references = None
    with patch("hyper_parallel.core.context_parallel.dsa_interval_runtime.plan_tnd_kv_exchange",
               return_value=(plan,) * 4) as planner:
        for use_gather, packed in ((False, True), (True, False), (True, True)):
            plan = replace(plan, use_allgather=use_gather)
            planner.return_value = (plan,) * 4
            def objective(query, full_key, val, rope_q, index_q, index_k, w):
                with runtime.scope():
                    latent, rope_k = full_key[..., :512], full_key[..., 512:]
                    if packed:
                        outputs = runtime.attention_packed_key(ops.sparse_flash_attention, query, full_key,
                            val, indices, scale, rope_q, meta, meta, 2)
                    else:
                        outputs = runtime.attention(ops.sparse_flash_attention, query, latent, val,
                            indices, scale, rope_q, rope_k, meta, meta, 2)
                    out, maximum, summation = outputs
                    kl = runtime.indexer_loss(query, latent, index_q, index_k, w, indices,
                                              maximum, summation, scale, rope_q, rope_k, meta, meta)
                    return (out.float().sum() + kl.sum(), out, maximum, summation, kl)

            with patch("hyper_parallel.platform.mindspore.platform.inner_comm_all_to_all_v_op",
                       wraps=inner_comm_all_to_all_v_op) as counter, \
                 patch.object(get_platform(), "all_gather_single", wraps=get_platform().all_gather_single) as ag, \
                 patch.object(get_platform(), "reduce_scatter_single", wraps=get_platform().reduce_scatter_single) as rs:
                outputs, grads = ms.value_and_grad(objective, grad_position=tuple(range(7)), has_aux=True)(
                    q, key, value, qr, qi, ki, weights)
            assert counter.call_count == (0 if use_gather else 5)
            assert ag.call_count == ((2 if packed else 3) if use_gather else 0)
            assert rs.call_count == ((3 if packed else 4) if use_gather else 0)
            arrays = [t.float().asnumpy() for t in (*outputs, *grads)]
            if references is None:
                references = arrays
            else:
                for actual, expected in zip(arrays, references):
                    np.testing.assert_allclose(actual, expected, rtol=0.005, atol=1e-4)
