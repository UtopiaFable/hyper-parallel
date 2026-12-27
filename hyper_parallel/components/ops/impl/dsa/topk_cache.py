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
"""Lifetime of a single group's detached Top-K indices."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch


class TopKCache:
    """Keep one device copy while a group runs and one CPU copy between forward and replay."""

    def __init__(self, tensor: torch.Tensor) -> None:
        """Take ownership of one detached selection."""
        self.device = tensor.device
        self.resident = tensor
        self.host = None

    def get(self) -> torch.Tensor:
        """Reload at first backward use, sharing the result within this invocation."""
        if self.resident is None:
            self.resident = self.host.to(self.device)
        return self.resident

    def evict(self) -> None:
        """Complete the host copy before releasing the device storage."""
        if self.host is None:
            self.host = self.resident.cpu()
        self.resident = None


_ACTIVE: ContextVar[TopKCache | None] = ContextVar("dsa_topk_cache", default=None)


@contextmanager
def share_topk(cache: TopKCache | None) -> Iterator[None]:
    """Pass the cache to the matching lower-level autograd call."""
    token = _ACTIVE.set(cache)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_cache(indices: torch.Tensor) -> TopKCache | None:
    """Avoid capturing IDs from an unrelated sparse call."""
    cache = _ACTIVE.get()
    return cache if cache is not None and cache.resident is indices else None
