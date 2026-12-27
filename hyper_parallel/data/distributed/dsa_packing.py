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
"""Host-side whole-document ordering for folded sparse DSA training.

The cost vector multiplies calls, dense pairs / 1e9, sparse pairs / 1e6,
physical K / 262144, and active document K / 262144, respectively. It is
provided by the caller. Adapted from the MindFormers packed sequence planner.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import Any, Callable, Iterator, Sequence, Tuple

import numpy as np
import torch


class PackedSequencePlanner:
    """Choose a bounded, deterministic document permutation; retain identity.

    Args:
        shards: Number of DSA sequence shards, CP times sequence-parallel TP.
        topk: Sparse attention's selected-key count.
        coefficients: Five nonnegative cost coefficients documented above.
        trials: Number of deterministic local search candidates.
        reorder: Whether to optimise order or only estimate original load.
    """

    def __init__(self, shards: int, topk: int, coefficients: Sequence[float],
                 trials: int = 32, reorder: bool = True) -> None:
        """Validate cost coefficients and initialize a per-worker planning cache."""
        if shards < 1 or topk < 1 or trials < 0:
            raise ValueError("Packed sequence shards/topk must be positive and trials nonnegative.")
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        if (self.coefficients.shape != (5,) or not np.isfinite(self.coefficients).all()
                or np.any(self.coefficients < 0) or not self.coefficients.any()):
            raise ValueError("packed_sequence_cost must contain five finite nonnegative coefficients.")
        self.shards = shards
        self.topk = topk
        self.trials = trials
        self.reorder = reorder
        self._cache = OrderedDict()
        self._cache_lock = Lock()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_cache_lock")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache_lock = Lock()

    @staticmethod
    def document_lengths(cumulative: np.ndarray) -> np.ndarray:
        """Extract positive lengths, omitting repeated-end metadata padding."""
        cumulative = np.asarray(cumulative)
        if (cumulative.ndim != 1 or not cumulative.size or cumulative.dtype.kind not in "iu"
                or np.any(np.diff(cumulative) < 0)):
            raise ValueError("actual_seq_len must be a nonempty monotonic vector.")
        lengths = np.diff(np.concatenate(([0], cumulative))).astype(np.int64)
        if np.any(lengths < 0) or cumulative[-1] <= 0:
            raise ValueError("actual_seq_len must end at a positive token count.")
        return lengths[lengths > 0]

    def rank_costs(self, lengths: np.ndarray) -> np.ndarray:
        """Estimate each folded rank using exact document-local causal spans."""
        lengths = np.asarray(lengths, dtype=np.int64)
        total = int(lengths.sum())
        if lengths.ndim != 1 or not lengths.size or np.any(lengths <= 0):
            raise ValueError("Packed document lengths must be positive.")
        if total % (2 * self.shards):
            raise ValueError("Packed token count must divide 2 * CP * TP for folding.")
        bounds = np.concatenate(([0], np.cumsum(lengths)))
        width = total // (2 * self.shards)
        starts = np.arange(2 * self.shards) * width
        ends = starts + width
        left = np.maximum(starts[:, None], bounds[:-1])
        right = np.minimum(ends[:, None], bounds[1:])
        count = np.maximum(right - left, 0)
        begin = np.clip(left - bounds[:-1], 0, lengths)
        end = np.clip(right - bounds[:-1], 0, lengths)
        dense = (count * begin + count * (count + 1) // 2).sum(axis=1)

        def sparse_prefix(position):
            capped = np.minimum(position, self.topk)
            return capped * (capped + 1) // 2 + self.topk * np.maximum(position - self.topk, 0)

        sparse = (sparse_prefix(end) - sparse_prefix(begin)).sum(axis=1)
        active = (end * (count > 0)).sum(axis=1)
        first = np.arange(self.shards) * 2
        pair = np.stack((first, 2 * self.shards - 1 - first), axis=1)
        features = np.stack((np.full(self.shards, 2), dense[pair].sum(axis=1) / 1e9,
                             sparse[pair].sum(axis=1) / 1e6, ends[pair].sum(axis=1) / 262144,
                             active[pair].sum(axis=1) / 262144), axis=1)
        return features @ self.coefficients

    def plan(self, lengths: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return new-to-old document order and predicted maximum rank cost."""
        lengths = np.asarray(lengths, dtype=np.int64)
        key = tuple(int(value) for value in lengths)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                order, cost = self._cache[key]
                return order.copy(), cost
        identity = np.arange(len(lengths))
        best = identity
        best_cost = float(self.rank_costs(lengths).max())
        if self.reorder and len(lengths) > 1:
            ascending = np.argsort(lengths, kind="stable")
            descending = ascending[::-1]
            alternating = np.empty_like(identity)
            split = (len(lengths) + 1) // 2
            alternating[::2] = descending[:split]
            alternating[1::2] = descending[split:][::-1]
            candidates = (identity[::-1], ascending, descending, alternating)
            for order in candidates:
                cost = float(self.rank_costs(lengths[order]).max())
                if cost < best_cost:
                    best, best_cost = order.copy(), cost
            rng = np.random.default_rng(0)
            for trial in range(self.trials):
                order = best.copy()
                if trial % 4 == 0:
                    order = np.roll(order, int(rng.integers(1, len(order))))
                else:
                    first, second = sorted(rng.choice(len(order), 2, replace=False))
                    if trial % 4 == 1:
                        order[first:second + 1] = order[first:second + 1][::-1]
                    else:
                        order[first], order[second] = order[second], order[first]
                cost = float(self.rank_costs(lengths[order]).max())
                if cost < best_cost:
                    best, best_cost = order, cost
        with self._cache_lock:
            self._cache[key] = (best.copy(), best_cost)
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return best.copy(), best_cost

    def sample_load(self, cumulative: np.ndarray) -> int:
        """Return integer nanoseconds for the existing DP SNAKE scheduler."""
        _, cost = self.plan(self.document_lengths(cumulative))
        return int(round(cost * 1e6))

    def microbatch_load(self, cumulative_vectors: Sequence[np.ndarray]) -> int:
        """Score the actual concatenated TND layout, including document ordering."""
        lengths = np.concatenate([self.document_lengths(vector) for vector in cumulative_vectors])
        _, cost = self.plan(lengths)
        return int(round(cost * 1e6))


def reorder_packed_batch(batch: dict, planner: PackedSequencePlanner,
                         fields: tuple[str, ...] = ("input_ids", "labels", "shift_labels", "loss_mask",
                                                    "position_ids", "inputs_embeds", "token_valid_mask",
                                                    "stream_loss_mask")) -> dict:
    """Reorder whole documents and aligned tensors before sharding or moving them to the accelerator."""
    lengths = planner.document_lengths(np.asarray(batch["actual_seq_len"]))
    order, _ = planner.plan(lengths)
    bounds = np.cumsum(lengths[order])
    result = dict(batch)
    if "attention_mask" in batch and batch["attention_mask"] is not None:
        raise ValueError("DSA packing expects causal document ends without a dense mask")
    for field in fields:
        value = batch.get(field)
        if value is None:
            continue
        if not torch.is_tensor(value) or value.shape[:2] != (1, bounds[-1]):
            raise ValueError(f"Expected one complete aligned packed row for {field}")
        parts = value.split(lengths.tolist(), 1)
        result[field] = torch.cat([parts[i] for i in order], dim=1)
    result["actual_seq_len"] = tuple(bounds.tolist())
    if "cu_seq_lens" in batch:
        result["cu_seq_lens"] = batch["cu_seq_lens"].new_tensor([0, *bounds])
    return result


def balance_step(loads: np.ndarray) -> np.ndarray:
    """Return flattened source microbatch IDs in rank-major order, accepting only Pareto improvements."""
    costs = np.asarray(loads)
    if costs.ndim != 2 or not costs.size or costs.dtype.kind not in "iu" or np.any(costs < 0):
        raise ValueError("Expected a nonnegative integer load matrix [DP, accumulation]")
    if sum(map(int, costs.flat)) > np.iinfo(np.int64).max:
        raise OverflowError("Step attention load exceeds int64")
    ranks, micros = costs.shape
    identity = np.arange(costs.size).reshape(costs.shape)
    if ranks == 1 or micros == 1:
        return identity
    order = costs.ravel().argsort(kind="stable").reshape(micros, ranks)
    order[1::2] = order[1::2, ::-1].copy()
    candidate = costs.ravel()[order.T]

    def proxy(matrix):
        return int(matrix.sum(axis=1).max()), int(matrix.max(axis=0).sum())

    old, new = proxy(costs), proxy(candidate)
    return order.T if new != old and all(a <= b for a, b in zip(new, old)) else identity


class DSAStepSource:
    """Provide complete local steps for HP ExternalStepSource without advancing a checkpoint on prefetch.

    The global provider takes an absolute step ID and returns rank-major rows of microbatches.
    Return None at end of input. Mark epoch transitions or partial steps in the provider via
    balanceable. The dataset must replay an index deterministically.
    """

    def __init__(self, dataset: Any, provider: Callable, rank: int, load: Callable,
                 balanceable: Callable | None = None) -> None:
        """Track issued and committed steps independently."""
        self.dataset = dataset
        self.provider = provider
        self.rank = rank
        self.load = load
        self.balanceable = balanceable
        self.committed = 0
        self.issued = 0

    def _select(self, rows, step):
        if not 0 <= self.rank < len(rows) or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Invalid rank-major DSA step")
        batches = [tuple(micro) for row in rows for micro in row]
        if any(not group for group in batches):
            raise ValueError("Empty DSA microbatch")
        if len(set(map(len, batches))) != 1 or (self.balanceable is not None and not self.balanceable(step)):
            return rows[self.rank]
        loads = np.asarray([self.load(group) for group in batches]).reshape(len(rows), -1)
        return [batches[i] for i in balance_step(loads)[self.rank]]

    def __iter__(self) -> Iterator[list]:
        """Read the next complete step from the committed boundary."""
        step = self.committed
        self.issued = step
        while (rows := self.provider(step)) is not None:
            local = self._select(rows, step)
            step += 1
            self.issued = step
            yield [[self.dataset[i] for i in group] for group in local]

    def commit(self) -> None:
        """Record one successfully consumed optimizer step."""
        if self.committed >= self.issued:
            raise RuntimeError("No outstanding DSA step")
        self.committed += 1

    def state_dict(self) -> dict:
        """Return the rank-independent resume point."""
        return {"step_id": self.committed}

    def load_state_dict(self, state: dict) -> None:
        """Rewind speculative reads before creating a fresh iterator."""
        step = state["step_id"]
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("Invalid DSA step cursor")
        self.committed = self.issued = step
