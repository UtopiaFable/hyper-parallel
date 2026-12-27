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
"""Fold globally aligned packed text before CP and reconstruct its plan after TP broadcast."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.distributed.dsa_packing import PackedSequencePlanner, reorder_packed_batch
from hyper_parallel.data.parallel.batch_parallel import flatten_packed_batch
from hyper_parallel.distributed.context_parallel.dsa_fold import DSAFoldPlan, operator_weights


class _FoldSharder:
    """Keep TP broadcast restricted to existing tensor fields."""

    def __init__(self, batch):
        self.batch = batch

    def shard(self, canonical):
        if canonical is None:
            return None
        plan = self.batch.plan(canonical["actual_seq_len"])
        local = plan.shard_batch(canonical, self.batch.parallel_context.cp_rank, self.batch.tp)
        return {key: local[key] for key in ("input_ids", "position_ids", "labels", "shift_labels",
                                           "loss_mask", "logical_batch_size", "token_valid_mask") if key in local}


class DSATextParallelBatch(TextParallelBatch):
    """Get-batch provider for fixed or cost-based folding in the V3.2 training recipe."""

    def __init__(
        self, *, topk: int, roles: Sequence[str], loss_mode: str = "served", tp_sequence: bool = False,
        pairing_cost: Mapping | None = None, packed_sequence_cost: Sequence[float] | None = None,
        replay: bool = False, exclude_li: bool = False, early_backward: bool = False, **kwargs: Any,
    ) -> None:
        """Use global document boundaries, pre-shifted targets and HP's existing TP transport."""
        kwargs.setdefault("attention_mode", "compressed")
        kwargs.setdefault("reset_position_ids", True)
        kwargs.setdefault("runtime_input_adapter", PackedAttentionRuntime())
        super().__init__(**kwargs)
        if not self.labels_are_shifted or self.attention_runtime.mode != "compressed":
            raise ValueError("DSA folding expects pre-shifted targets and compressed attention")
        self.tp = self.parallel_context.tp_world_size if tp_sequence else 1
        self.size = self.parallel_context.cp_world_size * self.tp
        if self.size <= 1:
            raise ValueError("DSA folding needs CP or TP-sequence parallelism")
        self.topk = topk
        self.weights = operator_weights(tuple(roles), loss_mode, replay=replay, exclude_li=exclude_li,
                                        early_backward=early_backward)
        self.cost = None if pairing_cost is None else {
            **pairing_cost, "operators": {name: dict(terms) for name, terms in pairing_cost["operators"].items()},
        }
        self.planner = (PackedSequencePlanner(self.size, topk, packed_sequence_cost)
                        if packed_sequence_cost is not None else None)
        self.cp_sharder = _FoldSharder(self)

    def plan(self, ends: tuple[int, ...]) -> DSAFoldPlan:
        """Use identical immutable owner plans on every rank, including non-readers."""
        return DSAFoldPlan.build(ends, self.size, topk=self.topk, cost=self.cost, weights=self.weights)

    def _read_source_batch(self, data_iterator: Any) -> dict | None:
        raw = super()._read_source_batch(data_iterator)
        if raw is None:
            return None
        offsets = super()._resolve_sequence_boundaries(raw)
        data = flatten_packed_batch(raw, offsets, reset_position_ids=self.reset_position_ids,
                                    labels_are_shifted=True)
        data.update(cu_seq_lens=offsets, actual_seq_len=tuple(offsets.tolist()[1:]))
        if self.planner is not None:
            data = reorder_packed_batch(data, self.planner)
        return data

    def _resolve_sequence_boundaries(self, canonical_batch):
        return None if canonical_batch is None else canonical_batch["cu_seq_lens"]

    def _build_runtime_inputs(self, parallel_batch):
        ends = tuple(parallel_batch["cu_seq_lens"].tolist()[1:])
        return {"actual_seq_len": ends, "dsa_fold_plan": self.plan(ends),
                "attention_mask": {"deepseek_sparse_attention": None}, "use_cache": False}
