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
"""Packed DSA document and optimizer-step invariants."""

import unittest

import numpy as np
import torch

from hyper_parallel.data.distributed.dsa_packing import (
    DSAStepSource, PackedSequencePlanner, balance_step, reorder_packed_batch,
)
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.models.deepseek_v32.adapter.batch import DSATextParallelBatch


class TestPacking(unittest.TestCase):
    """Check aligned tokens, atomic microbatches and restart after prefetch."""

    def test_get_batch(self) -> None:
        """Training positions follow tokens even when an original row spans CP owners."""
        ids = torch.arange(16).view(2, 8)
        raw = {"input_ids": ids, "labels": ids + 1, "cu_seq_lens": torch.tensor([0, 3, 8, 16])}
        runtime = DSATextParallelBatch(
            topk=4, roles=["full", "shared"], source_type="online", mesh_context=None, device="cpu",
            tokenizer=None, data_config={}, pp_shared_data=False,
            dataloader_context=DataLoaderParallelContext(cp_rank=0, cp_world_size=2),
        )
        data, loss = runtime(iter([raw]))
        self.assertEqual(data["input_ids"].tolist(), [[0, 1, 2, 3, 12, 13, 14, 15]])
        self.assertEqual(data["position_ids"].tolist(), [[0, 1, 2, 0, 4, 5, 6, 7]])
        torch.testing.assert_close(loss["labels"], data["input_ids"] + 1)
        self.assertEqual(data["dsa_fold_plan"].ends, (3, 8, 16))
        runtime.reset_position_ids = False
        data, _ = runtime(iter([raw]))
        self.assertEqual(data["position_ids"].tolist(), [[0, 1, 2, 3, 4, 5, 6, 7]])

    def test_documents(self) -> None:
        """Moving documents must preserve boundaries, labels and masked positions."""
        planner = PackedSequencePlanner(2, 4, [0, 1, 0, 0, 0])
        ids = torch.arange(24)[None]
        batch = {"input_ids": ids, "labels": ids + 1, "loss_mask": ids % 2, "actual_seq_len": (1, 5, 12, 24)}
        out = reorder_packed_batch(batch, planner)
        torch.testing.assert_close(out["labels"], out["input_ids"] + 1)
        torch.testing.assert_close(out["loss_mask"], out["input_ids"] % 2)
        self.assertLessEqual(planner.sample_load(np.array(out["actual_seq_len"])),
                             int(round(planner.rank_costs(np.array([1, 4, 7, 12])).max() * 1e6)))
        self.assertEqual(sorted(out["input_ids"].flatten().tolist()), list(range(24)))

    def test_step(self) -> None:
        """The accepted permutation never splits a microbatch or consumes prefetched data."""
        loads = np.array([[18, 16], [12, 10], [8, 6], [5, 3]])
        order = balance_step(loads)
        self.assertEqual(order.tolist(), [[7, 0], [6, 1], [5, 2], [4, 3]])
        rows = [[(i, i + 1), (i + 2, i + 3)] for i in range(0, 16, 4)]
        source = DSAStepSource(range(16), lambda step: rows if step < 2 else None, 0,
                               lambda group: loads.flat[group[0] // 2])
        it = iter(source)
        self.assertEqual(next(it), [[14, 15], [0, 1]])
        pending = next(it)
        source.commit()
        state = source.state_dict()
        source.load_state_dict(state)
        self.assertEqual(list(source), [pending])
