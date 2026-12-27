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
"""DSA-only sequence parallelism inside head-parallel MLA projections."""

from typing import Any

import torch
import torch.distributed._functional_collectives as funcol

from hyper_parallel.distributed.context_parallel.cp_context import CPContext


class _IndexerSlice(torch.autograd.Function):
    """Restore every local row of the replicated student's VJP on each TP rank."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, mesh: Any) -> torch.Tensor:
        ctx.group = mesh.get_group()
        return x.chunk(mesh.size(), 1)[mesh.get_local_rank()].contiguous()

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        result = funcol.all_gather_tensor(gradient.contiguous(), 1, ctx.group)
        return funcol.wait_tensor(result), None


class DSASequence:
    """Use row-major CP x TP for banks and only the TP subgroup for Q/output exchanges."""

    def __init__(self, mesh: Any, tp: Any, cp_size: int):
        self.tp = CPContext(tp)
        combined = mesh[("cp", "tp")].flatten("dsa_cp_tp") if cp_size > 1 else tp
        self.context = CPContext(combined)
        if self.context.size != cp_size * self.tp.size or self.context.rank % self.tp.size != self.tp.rank:
            raise ValueError("DSA requires a CP-major TP-minor sequence mesh")

    def exchange(self, module: torch.nn.Module, hidden: torch.Tensor, positions: tuple | None,
                 lengths: Any, kwargs: dict, dense: bool, cached_kv: tuple | None = None) -> Any:
        """Keep local MLA weights sharded and gather only the sequence-sharded banks."""
        from .cp_deepseek_sparse_attention import (  # pylint: disable=import-outside-toplevel
            _gather_key_banks, build_cp_sequence_metadata,
        )
        from .deepseek_sparse_attention import SparseAttentionInputs  # pylint: disable=import-outside-toplevel

        if hidden.size(1) % self.tp.size:
            raise ValueError("Local sequence length must be divisible by TP")
        if kwargs.get("cp_batch_plan") is not None:
            raise ValueError("CP-only worker plans do not describe the combined DSA sequence mesh")
        if dense and module.kv_b_proj.weight.requires_grad:
            raise ValueError("TP-sequence dense warm-up requires a frozen MLA backbone")
        metadata = build_cp_sequence_metadata(
            batch_size=hidden.shape[0], local_seq_len=hidden.shape[1] // self.tp.size, device=hidden.device,
            cp_size=self.context.size, cp_rank=self.context.rank, actual_seq_len=lengths, kwargs=kwargs,
        )
        if cached_kv is not None:
            return module.prepare_mtp_query(hidden, positions, metadata, dense, cached_kv)
        index, states = module.prepare_attention(hidden, positions, use_dense=dense)
        q, kv, qr, kr = states
        if q.shape[2] * self.tp.size != module.num_heads:
            raise ValueError("DSA sequence exchange requires head-sharded Q and KV up-projections")
        # The trunk receives partial gradients at the TP input boundary. Only
        # replicated Indexer parameters need the full projection gradient here.
        index = tuple(_IndexerSlice.apply(t, self.tp.mesh) for t in index)
        states = (self.tp.head_to_sequence(q), kv.chunk(self.tp.size, 1)[self.tp.rank].contiguous(),
                  self.tp.head_to_sequence(qr), kr.chunk(self.tp.size, 1)[self.tp.rank].contiguous())
        index, states = _gather_key_banks(self.context, module.cp_comm_overlap, index, states, metadata)
        return SparseAttentionInputs(index, states, metadata, dense)
