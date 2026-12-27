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
"""V3.2 decoder tests with real native DSA kernels."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.sequence import DSASequence, _IndexerSlice
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import deepseek_sparse_attention as dsa
from hyper_parallel.components.ops.impl.dsa._dsa_sparse_attention import _cann_sparse_attention
from hyper_parallel.components.ops.impl.dsa.topk_cache import TopKCache, current_cache
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.models.deepseek_v32.adapter.decoder import DSADecoderLayer
from tests.ut.components.modules.test_dsa_indexer_share import config


def decoder(config_obj, index):
    """Build a small dense FFN with native MLA attention."""
    source = nn.Module()
    source.self_attn = DeepseekSparseAttention(config=config_obj, layer_idx=index)
    source.mlp = nn.Linear(16, 16)
    source.input_layernorm = nn.LayerNorm(16)
    source.post_attention_layernorm = nn.LayerNorm(16)
    return DSADecoderLayer(source)


class TestDecoder(unittest.TestCase):
    """Exercise the actual per-layer return contract."""

    def test_cann_replay_restores_selection_cache(self) -> None:
        """The CANN adapter must omit the same ID slot from both saved-tensor lists."""
        q = torch.ones(3, 1, 4, requires_grad=True)
        ids = TopKCache(torch.zeros(3, 1, 1, dtype=torch.int32))
        lengths = (torch.tensor([3]), torch.tensor([3]))
        observed = []

        def fused(query, key, qr, kr, indices, scale, qlen, klen, **_kwargs):
            observed.append(current_cache(indices))
            return _cann_sparse_attention(
                query, key, indices, scale, query_rope=qr, key_rope=kr,
                query_lengths=qlen, key_lengths=klen, layout="TND",
                attention_op=lambda x, *args, **kwargs: (x.clone(), torch.ones(1), torch.ones(1)),
                grad_op=lambda: lambda *args, **kwargs: (torch.ones_like(q), torch.zeros_like(q), None, None, None),
            )

        with patch.object(dsa, "deepseek_sparse_attention_absorbed", side_effect=fused):
            out, _, _ = checkpoint(dsa._sparse_kernel, q, q.detach(), None, None, ids, 1., lengths)
            ids.evict()
            out.sum().backward()
        self.assertEqual(observed, [ids, ids])
        torch.testing.assert_close(q.grad, torch.ones_like(q))

    def test_selective_replay_keeps_kl_outside_checkpoint(self) -> None:
        """Replaying SFA and FFN must not double the shared student's backward."""
        cfg = config()
        plain = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
        candidate = nn.Sequential(*(decoder(config(dsa_layerwise_indexer_backward=True,
                                                  dsa_indexer_share_topk_offload=True,
                                                  dsa_recompute_sfa=True, dsa_recompute_mlp=True), i)
                                    for i in range(3)))
        candidate.load_state_dict(plain.state_dict())
        x = torch.randn(1, 7, 16)
        plain(x).sum().backward()
        with patch.object(candidate[0].mlp, "forward", wraps=candidate[0].mlp.forward) as mlp:
            candidate(x).sum().backward()
            self.assertEqual(mlp.call_count, 2)
        torch.testing.assert_close([p.grad for p in plain.parameters()], [p.grad for p in candidate.parameters()])

    def test_offload_at_group_tail(self) -> None:
        """No module-global cache is shared across pending microbatches."""
        cfg = config(dsa_indexer_share_topk_offload=True)
        layers = [decoder(cfg, i).self_attn for i in range(3)]
        x = torch.randn(1, 6, 16)
        y, _, first = layers[0](x)
        _, _, other = layers[0](x + 1)
        expected = first.topk.clone()
        y, _, first = layers[1](y, index_state=first)
        y, _, first = layers[2](y, index_state=first)
        self.assertIsNone(first.selection.resident)
        self.assertIsNotNone(other.selection.resident)
        torch.testing.assert_close(first.topk, expected)
        y.square().mean().backward()
        self.assertIsNotNone(layers[0].indexer.wq_b.weight.grad)

    def test_group_backward_respects_late_scale(self) -> None:
        """A late Trainer multiplier reaches a shared Indexer once, including a short final group."""
        for dense in (True, False):
            for mode in ("served", "leader"):
                cfg = config(dsa_indexer_types=["full", "shared", "full"], dsa_index_share_loss=mode,
                             dsa_dense_warm_up=dense)
                normal = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
                cfg.dsa_layerwise_indexer_backward = True
                early = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
                early.load_state_dict(normal.state_dict())
                x = torch.randn(1, 5, 16)
                with self.subTest(mode=mode, dense=dense):
                    for model in (normal, early):
                        with aux_loss_scale_context():
                            loss = model(x).square().mean()
                            bind_aux_loss_scale(loss)
                            (loss * 0.125).backward()
                    torch.testing.assert_close([p.grad for p in normal.parameters()],
                                               [p.grad for p in early.parameters()])
                    self.assertTrue(early[0].early_backward)

    def test_tp_sequence_gradient_and_topology(self) -> None:
        """Replicated Indexer gradients must include rows owned by other TP ranks."""
        tp = Mock(ndim=1)
        tp.size.return_value = 2
        tp.get_local_rank.return_value = 1
        ctx = DSASequence(tp, tp, 1)
        x = torch.randn(1, 6, 4, requires_grad=True)
        local = _IndexerSlice.apply(x, ctx.tp.mesh)
        torch.testing.assert_close(local, x[:, 3:])
        with patch("torch.distributed._functional_collectives.all_gather_tensor",
                   return_value=torch.cat((x[:, :3], local), 1)), patch(
                       "torch.distributed._functional_collectives.wait_tensor", side_effect=lambda value: value):
            local.backward(local.detach())
        torch.testing.assert_close(x.grad, x)
        with self.assertRaisesRegex(ValueError, "divisible"):
            ctx.exchange(nn.Identity(), x[:, :5], None, None, {}, False)

    def test_short_group_and_resume(self) -> None:
        """Only live intra-group edges carry state, including after restoration."""
        cfg = config(num_hidden_layers=3, dsa_indexer_types=None, dsa_indexer_topk_freq=2,
                     dsa_indexer_share_loss="served", dsa_indexer_hadamard=True)
        model = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
        x = torch.randn(1, 6, 16)
        output = model(x)
        output.square().mean().backward()
        self.assertIsNone(model[1].self_attn.indexer)
        for i in (0, 2):
            self.assertGreater(model[i].self_attn.indexer.wq_b.weight.grad.norm().item(), 0)
        restored = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(x), output)
