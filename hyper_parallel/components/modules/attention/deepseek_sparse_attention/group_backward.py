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
"""Compute an Indexer group's VJP while its student activations are live."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale


_PENDING: ContextVar[list | None] = ContextVar("dsa_indexer_terms", default=None)


@contextmanager
def collect_indexer_terms(terms: list | None) -> Iterator[None]:
    """Scope the sink to this invocation without retaining a microbatch on the module."""
    token = _PENDING.set(terms)
    try:
        yield
    finally:
        _PENDING.reset(token)


def attach_indexer_loss(output: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    """Choose exactly one path to the student gradient."""
    terms = _PENDING.get()
    if terms is None:
        return aux_loss_auto_scale(output, loss)
    terms.append(loss)
    return output


class _ParameterVJP(torch.autograd.Function):
    """Let ordinary AccumulateGrad and FSDP consume the late-scaled parameter gradients."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, gradients: tuple, *parameters: torch.Tensor) -> torch.Tensor:
        del parameters
        ctx.save_for_backward(*gradients)
        return value

    @staticmethod
    def backward(ctx: Any, scale: torch.Tensor) -> tuple:
        return None, None, *(grad * scale for grad in ctx.saved_tensors)


def finish_indexer_group(output: torch.Tensor, terms: list, params: tuple) -> torch.Tensor:
    """Release student and teacher intermediates before entering the next group."""
    if not terms or not params:
        return output
    total = torch.stack(terms).sum()
    gradients = torch.autograd.grad(total, params)
    terms.clear()
    proxy = _ParameterVJP.apply(total.detach(), gradients, *params)
    return aux_loss_auto_scale(output, proxy)
