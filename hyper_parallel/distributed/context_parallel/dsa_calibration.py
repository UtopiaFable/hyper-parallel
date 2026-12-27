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
"""Fit nonnegative per-call DSA costs from synchronized Torch operator measurements."""

from __future__ import annotations

from itertools import combinations
from statistics import median
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from hyper_parallel.distributed.context_parallel.dsa_pairing import (
    COEFFICIENT_FEATURES, OPERATORS, _block_features, parse_pairing_cost,
)


def measure_operators(calls: dict[str, Callable], synchronize: Callable, *, repeats: int = 5,
                      warmup: int = 2) -> dict[str, float]:
    """Measure synchronized milliseconds. Supply fresh backward graphs or retain a fixed graph."""
    if set(calls) != set(OPERATORS) or repeats < 1 or warmup < 0:
        raise ValueError("Measure all four DSA operators with a positive repeat count")
    result = {}
    for name in OPERATORS:
        times = []
        for _ in range(warmup + repeats):
            synchronize()
            start = perf_counter()
            calls[name]()
            synchronize()
            times.append((perf_counter() - start) * 1000)
        result[name] = median(times[warmup:])
    return result


def _nonnegative(matrix, y):
    # At most three columns. Enumerate the possible active sets of the NNLS solution.
    scaled = matrix / y[:, None]
    solution = np.zeros(matrix.shape[1])
    error = len(y)
    for count in range(1, matrix.shape[1] + 1):
        for cols in combinations(range(matrix.shape[1]), count):
            subset = scaled[:, cols]
            beta = np.linalg.lstsq(subset, np.ones(len(y)), rcond=None)[0]
            residual = float(np.square(subset @ beta - 1).sum())
            if residual < error and np.all(beta >= 0):
                solution.fill(0)
                solution[list(cols)] = beta
                error = residual
    return solution


def _fit(matrix, y, groups):
    norms = np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)
    normalized = matrix / norms
    holdout = np.zeros(len(y))
    for group in np.unique(groups):
        test = groups == group
        if np.linalg.matrix_rank(normalized[~test]) < normalized.shape[1]:
            return None
        holdout[test] = normalized[test] @ _nonnegative(normalized[~test], y[~test])
    return float(np.abs(holdout / y - 1).mean()), _nonnegative(normalized, y) / norms


def _validate_rows(rows, topk):
    if not rows or topk <= 0:
        raise ValueError("Expected timings and a positive Top-K")
    geometry = {(row["ends"][-1], row["stop"] - row["start"], row.get("backend")) for row in rows}
    if len(geometry) != 1:
        raise ValueError("Use one token count, chunk width and backend per calibration")
    for row in rows:
        if not 0 <= row["start"] < row["stop"] <= row["ends"][-1]:
            raise ValueError("Invalid chunk coordinates")
        if row.get("status") != "ok" or set(row["operator_times"]) != set(OPERATORS):
            raise ValueError("Expected four validated single-call timings for each row")
        if any(not value for key, value in row.items() if key.startswith("finite_")):
            raise ValueError("Non-finite operator output")


def fit_pairing_cost(rows: Sequence[dict], topk: int, *, core_count: int | None = None) -> tuple[dict, dict]:
    """Return an executable pairing configuration and relative leave-one-layout-out errors.

    Each row contains layout_id, global ends, start, stop, status='ok' and operator_times in ms.
    Use one sparse model geometry and one backend with compact KV throughout the scan.
    """
    _validate_rows(rows, topk)
    groups = np.asarray([row["layout_id"] for row in rows])
    if len(np.unique(groups)) < 4:
        raise ValueError("Use at least four independent document layouts")
    sparse = [("query", "selected_queries", "selected_queries_log_k"),
              ("call", "sparse_pairs", "physical_k"), ("query",)]
    choices = {
        "indexer": [("call", "dense_pairs"), ("call",)],
        "sfa": [("call", "max_core_pairs") if core_count else ("query", "selected_queries"), ("query",)],
        "indexer_loss": sparse, "sfa_grad": sparse,
    }
    keys = {feature: name for name, feature in COEFFICIENT_FEATURES.items()}
    costs = {"operators": {op: {} for op in OPERATORS}}
    if core_count is not None:
        costs["core_count"] = core_count
    costs["operators"]["sfa"][keys["max_core_pairs" if core_count else "query"]] = 1.
    spec = parse_pairing_cost(costs)
    features = [_block_features(tuple(row["ends"]), row["start"], row["stop"], topk, spec, True)[0]
                for row in rows]
    errors = {}
    for op, candidates in choices.items():
        errors[op], costs["operators"][op] = _fit_operator(rows, op, candidates, features, groups, keys)
    parse_pairing_cost(costs)
    return costs, errors


def _fit_operator(rows, op, candidates, features, groups, keys):
    times = np.asarray([row["operator_times"][op] for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError(f"Invalid {op} timings")
    fits = []
    for names in candidates:
        matrix = np.array([[item[name] for name in names] for item in features])
        fit = _fit(matrix, times, groups)
        if fit is not None:
            fits.append((fit[0], {keys[k]: float(v) for k, v in zip(names, fit[1])}))
    if not fits:
        raise ValueError(f"No identifiable {op} timing model")
    return min(fits, key=lambda item: item[0])
