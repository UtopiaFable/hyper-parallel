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
"""Packed DSA scheduling and gradient contracts."""

import unittest

import torch

from hyper_parallel.distributed.context_parallel.dsa_fold import DSAFoldPlan, operator_weights
from hyper_parallel.distributed.context_parallel.dsa_calibration import fit_pairing_cost
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.cp_deepseek_sparse_attention import (
    _pack_key_prefixes,
)


class TestDSAFold(unittest.TestCase):
    """Check causal visibility in natural document coordinates."""

    def test_cost_calibration(self) -> None:
        """Measured terms must round-trip into the owner planner without per-model scaling."""
        timings = {"indexer": 1., "sfa": 2., "indexer_loss": 3., "sfa_grad": 4.}
        rows = [{"ends": (i, 16), "start": 4, "stop": 8, "layout_id": i,
                 "status": "ok", "operator_times": timings} for i in range(1, 6)]
        cost, errors = fit_pairing_cost(rows, 4)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(len(DSAFoldPlan.build((5, 16), 2, topk=4, cost=cost).pairs), 2)
        with self.assertRaises(ValueError):
            fit_pairing_cost(rows[:2], 4)

    def test_all_queries_and_duplicate_keys(self) -> None:
        """Each prefix must end exactly at the natural query position."""
        ends = (3, 14, 17, 24)
        for size in (2, 3, 4):
            plan = DSAFoldPlan.build(ends, size)
            tokens = torch.arange(24.).reshape(1, 24).requires_grad_()
            rows = [plan.shard(tokens, i) for i in range(size)]
            gathered = torch.cat(rows, 1)
            self.assertEqual(sorted(gathered[0].tolist()), list(range(24)))
            for rank, row in enumerate(rows):
                q_ends, k_ends, ranges = plan.prefixes(rank)
                keys = _pack_key_prefixes(gathered, ranges)
                left = start = 0
                for q, k in zip(q_ends, k_ends):
                    for i in range(left, q):
                        token = int(row[0, i])
                        first = max(e for e in (0, *ends) if e <= token)
                        self.assertEqual(keys[0, start:k - q + i + 1].tolist(), list(range(first, token + 1)))
                    left, start = q, k
                keys.sum().backward()
            self.assertGreater(tokens.grad.max().item(), 1)

    def test_weighted_pairing(self) -> None:
        """Shared and checkpointed layers have distinct operator counts."""
        self.assertEqual(operator_weights(("full", "shared"), "leader", replay=True, exclude_li=True),
                         (0.5, 2., 1., 1.))
        cost = {"operators": {"indexer": {"per_dense_pair_ms": 1}, "indexer_loss": {}, "sfa": {}, "sfa_grad": {}}}
        plan = DSAFoldPlan.build((4, 16), 2, cost=cost)
        self.assertEqual(sorted(sum(plan.pairs, ())), list(range(4)))
        with self.assertRaises(ValueError):
            DSAFoldPlan.build((15,), 2)

    def test_masked_objectives(self) -> None:
        """Reassignment preserves both fixed-shard and global-token means."""
        fixed = DSAFoldPlan.build((5, 16), 4)
        moved = DSAFoldPlan((5, 16), ((0, 3), (1, 2), (4, 5), (6, 7)))
        x = torch.arange(16.).reshape(1, 16)
        mask = (x % 3 == 0) | (x < 4)
        for per_token in (True, False):
            values = [sum((p.shard(x, r, 2) * p.loss_weights(mask, r, 2, per_token=per_token)).sum()
                          for r in range(2)) / 2 for p in (fixed, moved)]
            torch.testing.assert_close(*values)
