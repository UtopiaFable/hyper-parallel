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
"""Whole-trunk DSA query ownership for a flattened packed batch."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from hyper_parallel.distributed.context_parallel.dsa_pairing import paired_owners


def operator_weights(roles: tuple[str, ...], mode: str, *, replay: bool = False,
                     exclude_li: bool = False, early_backward: bool = False) -> tuple[float, ...]:
    """Count LI, SFA, KL and SFA backward calls per layer, including logical MTP roles."""
    if not roles or roles[0] != "full" or set(roles) - {"full", "shared"} or mode not in ("leader", "served"):
        raise ValueError("Invalid DSA roles or IndexShare supervision")
    leaders = roles.count("full") / len(roles)
    return (leaders * (1 + int(replay and not exclude_li)), 1 + int(replay),
            (leaders if mode == "leader" else 1.) * (1 + int(replay and not early_backward)), 1.)


@dataclass(frozen=True)
class DSAFoldPlan:
    """Each rank owns two equal chunks. Token coordinates are always document-local inside kernels."""

    ends: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if (not self.pairs or not self.ends or self.ends[-1] % (2 * len(self.pairs))
                or any(a >= b for a, b in zip((0, *self.ends), self.ends))
                or any(len(pair) != 2 for pair in self.pairs)
                or sorted(sum(self.pairs, ())) != list(range(2 * len(self.pairs)))):
            raise ValueError("Expected increasing global ends and an exact partition into 2N equal chunks")

    @classmethod
    def build(cls, ends: tuple[int, ...], size: int, *, topk: int = 2048, cost: dict | None = None,
              weights: tuple[float, ...] = (1., 1., 1., 1.)) -> DSAFoldPlan:
        """Pair light and heavy chunks only when the predicted peak decreases."""
        ends = tuple(ends)
        if size < 1 or not ends or ends[-1] < 2 * size or ends[-1] % (2 * size):
            raise ValueError("DSA folding needs a sequence divisible by twice the sequence group size")
        width = ends[-1] // (2 * size)
        pairs = tuple((2 * rank, 2 * size - 1 - 2 * rank) for rank in range(size))
        if cost is not None:
            owners = paired_owners(ends, size, topk, cost, weights, True)
            pairs = tuple(tuple(start // width for start, _ in pair) for pair in owners)
        return cls(ends, pairs)

    @property
    def width(self) -> int:
        """Length of one half-shard."""
        return self.ends[-1] // (2 * len(self.pairs))

    def shard(self, tensor: torch.Tensor, rank: int, tp: int = 1) -> torch.Tensor:
        """Slice aligned tokens before TP, retaining the CP-major order of token shards."""
        if (tensor.shape[:2] != (1, self.ends[-1]) or tp < 1 or len(self.pairs) % tp
                or not 0 <= rank < len(self.pairs) // tp):
            raise ValueError("Expected one full packed row and a matching CP x TP topology")
        chunks = tensor.split(self.width, dim=1)
        return torch.cat([chunks[i] for pair in self.pairs[rank * tp:(rank + 1) * tp] for i in pair], dim=1)

    def shard_batch(self, batch: dict, rank: int, tp: int = 1) -> dict:
        """Shard tokens, aligned targets and original positions together after global label shifting."""
        result = dict(batch)
        if "position_ids" not in result:
            ids = result["input_ids"]
            result["position_ids"] = torch.cat([
                torch.arange(end - start, device=ids.device)
                for start, end in zip((0, *self.ends), self.ends)
            ]).unsqueeze(0)
        for key in ("input_ids", "position_ids", "labels", "shift_labels", "loss_mask", "inputs_embeds",
                    "token_valid_mask", "stream_loss_mask"):
            if result.get(key) is not None:
                result[key] = self.shard(result[key], rank, tp)
        result.update(dsa_fold_plan=self, actual_seq_len=self.ends)
        return result

    def loss_weights(self, mask: torch.Tensor, rank: int, tp: int = 1, *, per_token: bool = True) -> torch.Tensor:
        """Preserve global token mean or the original fixed-fold rank means under reassignment."""
        local = self.shard(mask.float(), rank, tp)
        size = len(self.pairs) // tp
        if per_token:
            return local * size / mask.float().sum().clamp_min(1)
        fixed = DSAFoldPlan.build(self.ends, len(self.pairs))
        denominators = torch.stack([fixed.shard(mask.float(), i, tp).sum() for i in range(size)]).clamp_min(1)
        owners = {chunk: i // tp for i, pair in enumerate(fixed.pairs) for chunk in pair}
        return torch.cat([
            part / denominators[owners[chunk]] for part, chunk in zip(
                local.split(self.width, 1), sum(self.pairs[rank * tp:(rank + 1) * tp], ()))
        ], 1)

    @lru_cache(maxsize=256)
    def prefixes(self, rank: int) -> tuple[tuple, tuple, tuple]:
        """Map each active document prefix to slices of the rank-major gathered bank."""
        width = self.width
        positions = {chunk: i * width for i, chunk in enumerate(sum(self.pairs, ()))}
        queries, keys, ranges = [], [], []
        q_total = k_total = 0
        for chunk in self.pairs[rank]:
            start, stop = chunk * width, (chunk + 1) * width
            for left, right in zip((0, *self.ends), self.ends):
                begin, end = max(start, left), min(stop, right)
                if begin >= end:
                    continue
                q_total += end - begin
                k_total += end - left
                queries.append(q_total)
                keys.append(k_total)
                while left < end:
                    index, offset = divmod(left, width)
                    count = min(width - offset, end - left)
                    source = positions[index] + offset
                    if ranges and ranges[-1][1] == source:
                        ranges[-1] = (ranges[-1][0], source + count)
                    else:
                        ranges.append((source, source + count))
                    left += count
        return tuple(queries), tuple(keys), tuple(ranges)
