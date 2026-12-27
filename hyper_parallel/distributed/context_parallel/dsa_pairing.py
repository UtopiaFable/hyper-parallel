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
"""Packed DSA operator cost and owner matching, adapted from MindFormers dsa_pairing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
OPERATORS = ('indexer', 'sfa', 'indexer_loss', 'sfa_grad')
# Public keys state the coefficient units; internal features are runtime counts.
COEFFICIENT_FEATURES = {
    'fixed_ms': 'call',
    'per_query_token_ms': 'query',
    'per_dense_pair_ms': 'dense_pairs',
    'per_sparse_pair_ms': 'sparse_pairs',
    'per_active_key_token_ms': 'active_k',
    'per_logical_key_token_ms': 'logical_k',
    'per_physical_key_token_ms': 'physical_k',
    'per_selected_query_ms': 'selected_queries',
    'per_selected_query_log_k_ms': 'selected_queries_log_k',
    'per_max_core_pair_ms': 'max_core_pairs',
}

@dataclass(frozen=True)
class PairingCost:
    """Hashable cost specification, detached from the caller's mutable YAML."""
    core_count: int = 1
    operators: tuple = ()


def parse_pairing_cost(value: dict | PairingCost) -> PairingCost:
    """Validate explicit per-operator feature coefficients, without a format selector."""
    if isinstance(value, PairingCost):
        if (not isinstance(value.operators, tuple) or len(value.operators) != len(OPERATORS)
                or isinstance(value.core_count, bool) or not isinstance(value.core_count, int)
                or value.core_count < 1):
            raise ValueError('PairingCost requires four operators and a positive core_count.')
        for terms in value.operators:
            if (not isinstance(terms, tuple)
                    or any(not isinstance(term, tuple) or len(term) != 2 for term in terms)):
                raise ValueError('PairingCost operator terms must be immutable feature/coefficient pairs.')
            names = [name for name, _ in terms]
            if (any(name not in COEFFICIENT_FEATURES.values() for name in names)
                    or len(set(names)) != len(names)
                    or any(isinstance(x, bool) or not isinstance(x, Real)
                           or not math.isfinite(x) or x < 0 for _, x in terms)):
                raise ValueError('PairingCost contains invalid features or coefficients.')
        if not any(x for terms in value.operators for _, x in terms):
            raise ValueError('At least one operator cost must be positive.')
        return value
    if not isinstance(value, dict):
        raise ValueError('dsa_dynamic_pairing_cost must be an operator coefficient mapping.')
    if set(value) - {'core_count', 'operators'}:
        raise ValueError('Unknown operator pairing cost field.')
    cores = value.get('core_count', 1)
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise ValueError('core_count must be a positive integer.')
    operators = value.get('operators')
    if not isinstance(operators, dict) or set(operators) != set(OPERATORS):
        raise ValueError(f'operators must contain exactly {OPERATORS}.')
    frozen = []
    for name in OPERATORS:
        terms = operators[name]
        if not isinstance(terms, dict) or set(terms) - set(COEFFICIENT_FEATURES):
            raise ValueError(f'Unknown cost feature for {name}.')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
               for x in terms.values()):
            raise ValueError('Operator coefficients must be finite and nonnegative.')
        if terms.get('per_max_core_pair_ms') and 'core_count' not in value:
            raise ValueError('per_max_core_pair_ms requires the calibrated core_count.')
        frozen.append(tuple(sorted((COEFFICIENT_FEATURES[name], float(coefficient))
                                   for name, coefficient in terms.items() if coefficient)))
    if not any(coefficient for terms in frozen for _, coefficient in terms):
        raise ValueError('At least one operator cost must be positive.')
    return PairingCost(core_count=cores, operators=tuple(frozen))


def _sparse_prefix(position, topk):
    capped = min(position, topk)
    return capped * (capped + 1) // 2 + topk * max(position - topk, 0)


def _block_features(ends, start, stop, topk, cost, compact_kv=False, documents=None):
    """Compute exact document-local work and an optional SFA core-load proxy."""
    cost = parse_pairing_cost(cost)
    dense = sparse = active = 0
    fragments = []
    if documents is None:
        documents = tuple((left, right) for left, right in zip((0,) + ends[:-1], ends) if left < right)
    for left, right in documents:
        low, high = max(start, left), min(stop, right)
        if low >= high:
            continue
        begin, end = low - left, high - left
        dense += (end * (end + 1) - begin * (begin + 1)) // 2
        sparse += _sparse_prefix(end, topk) - _sparse_prefix(begin, topk)
        active += end
        fragments.append((left, low, high))
    query = stop - start
    physical_k = active if compact_kv else stop
    features = {'call':1.0, 'query':query,
                    'dense_pairs':dense, 'sparse_pairs':sparse,
                    'active_k':active, 'logical_k':stop, 'physical_k':physical_k,
                    'selected_queries':sparse / topk,
                    'selected_queries_log_k':sparse / topk * math.log1p(physical_k / topk)}
    if any(name == 'max_core_pairs' and coefficient for terms in cost.operators for name, coefficient in terms):
        width = (query + cost.core_count - 1) // cost.core_count
        maximum = 0
        for core in range(min(query, cost.core_count)):
            lo, hi = start + core * width, min(stop, start + (core + 1) * width)
            if lo >= hi:
                continue
            work = 0
            for left, low, high in fragments:
                a, b = max(lo, low), min(hi, high)
                if a < b:
                    work += _sparse_prefix(b - left, topk) - _sparse_prefix(a - left, topk)
            maximum = max(maximum, work)
        features['max_core_pairs'] = maximum
    return features, (dense, sparse, active)


def _chunk_costs(ends, world, topk, cost, weights=(1.0, 1.0, 1.0, 1.0), compact_kv=False):
    """Return additive scores for all natural chunks, for either model structure."""
    cost = parse_pairing_cost(cost)
    ends = tuple(ends)
    if (isinstance(world, bool) or not isinstance(world, int) or world < 1 or not ends
            or any(isinstance(x, bool) or not isinstance(x, int) for x in ends)
            or ends[-1] <= 0 or ends[-1] % (2 * world)
            or any(a > b for a, b in zip((0,) + ends[:-1], ends))):
        raise ValueError('Pairing needs monotonic integer document ends and T divisible by 2*shards.')
    if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
        raise ValueError('Pairing topk must be a positive integer.')
    if len(weights) != 4 or any(not math.isfinite(x) or x < 0 for x in weights) or not any(weights):
        raise ValueError('Operator weights must contain four finite nonnegative values.')
    width = ends[-1] // (2 * world)
    documents = tuple((left, right) for left, right in zip((0,) + ends[:-1], ends) if left < right)
    scores = []
    for chunk in range(2 * world):
        start, stop = chunk * width, (chunk + 1) * width
        features, _ = _block_features(ends, start, stop, topk, cost, compact_kv, documents)
        score = sum(weight * sum(features[name] * coefficient for name, coefficient in terms)
                    for weight, terms in zip(weights, cost.operators))
        if not math.isfinite(score):
            raise ValueError('Pairing cost overflowed; check coefficient units.')
        scores.append(score)
    return tuple(scores)


def paired_owners(ends: tuple, world: int, topk: int, cost: dict, weights: tuple, compact_kv: bool) -> tuple:
    """Choose model-level pairing; the HP contract remains two natural chunk IDs."""
    return _paired_owners(tuple(ends), world, topk, parse_pairing_cost(cost), tuple(weights), compact_kv)


@lru_cache(maxsize=128)
def _paired_owners(ends, world, topk, cost, weights, compact_kv):
    """Pair light/heavy chunks and retain fixed folding unless the peak falls."""
    scores = _chunk_costs(ends, world, topk, cost, weights, compact_kv)
    width = ends[-1] // (2 * world)
    chunks = tuple((index * width, (index + 1) * width) for index in range(2 * world))
    original_ids = tuple((2 * rank, 2 * world - 1 - 2 * rank) for rank in range(world))
    original = tuple(tuple(chunks[index] for index in pair) for pair in original_ids)
    order = sorted(range(2 * world), key=lambda index: (scores[index], index))
    pairs = [tuple(sorted((order[index], order[-1-index]))) for index in range(world)]
    if max(scores[a] + scores[b] for a, b in pairs) >= max(scores[a] + scores[b] for a, b in original_ids):
        return original
    # Degree-two owner matching preserves at least one original chunk per rank
    # without restricting the optimal pairs.
    owner = {chunk: rank for rank, pair in enumerate(original) for chunk in pair}
    candidates = [tuple(sorted({owner[chunks[index]] for index in pair})) for pair in pairs]
    assigned = {}

    def place(pair_id, visited):
        for rank in candidates[pair_id]:
            if rank in visited:
                continue
            visited.add(rank)
            if rank not in assigned or place(assigned[rank], visited):
                assigned[rank] = pair_id
                return True
        return False

    for pair_id in range(world):
        if not place(pair_id, set()):
            raise ValueError('Cannot assign paired chunks to their owners.')
    result = []
    for rank, old in enumerate(original):
        intervals = tuple(chunks[index] for index in pairs[assigned[rank]])
        result.append(old if set(intervals) == set(old) else intervals)
    return tuple(result)
