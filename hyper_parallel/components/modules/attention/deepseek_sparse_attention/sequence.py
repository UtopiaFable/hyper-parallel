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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.distributed._functional_collectives as funcol

from hyper_parallel.components.attention_layout import resolve_packed_sequence_lengths
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlan, PackedDocumentPlan, packed_document_plan
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.context_parallel.dsa_fold import DSAFoldPlan


def cumulative_length_tensors(query_ends: tuple[int, ...], key_ends: tuple[int, ...],
                              device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse immutable TND endpoints on their creating stream.

    Args:
        query_ends: Cumulative query endpoints without a leading zero.
        key_ends: Matching cumulative key endpoints without a leading zero.
        device: Consumer device; tensors are never copied back to CPU.
    """
    stream = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
    return _cumulative_length_tensors(query_ends, key_ends, device, stream)


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _cumulative_length_tensors(query_ends, key_ends, device, stream):
    """Keep lengths independent of activations and safe for checkpoint replay."""
    # The stream is part of the cache key so a hit cannot race another stream initializing these tensors.
    del stream
    return (torch.tensor(query_ends, device=device, dtype=torch.int32),
            torch.tensor(key_ends, device=device, dtype=torch.int32))


@dataclass(frozen=True)
class SparseAttentionSequenceMetadata:
    """Kernel endpoints and the consumed KV prefix for one invocation."""

    kv_prefix_length: int
    query_ends: torch.Tensor
    key_ends: torch.Tensor
    _: KW_ONLY = KW_ONLY
    host_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    @property
    def sequence_lengths(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cumulative int32 Q/K endpoints for the existing CANN kernels."""
        return self.query_ends, self.key_ends

    @classmethod
    def build(
        cls, *, batch_size: int, local_seq_len: int, device: torch.device,
        actual_seq_len: torch.Tensor | Sequence[int] | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> SparseAttentionSequenceMetadata:
        """Resolve local cumulative endpoints through the shared packed parser.

        Args:
            batch_size: Number of batch-major rows.
            local_seq_len: Token count per row.
            device: Kernel metadata device.
            actual_seq_len: Cumulative packed endpoints without leading zero.
            kwargs: Supported packed aliases, including packed_seq_params.
        """
        total = batch_size * local_seq_len
        packed = dict(kwargs or {})
        if actual_seq_len is not None:
            packed["actual_seq_len"] = actual_seq_len
        queries, keys = resolve_packed_sequence_lengths(packed, total, total)
        if queries is None:
            queries = keys = [(row + 1) * local_seq_len for row in range(batch_size)]
        if len(queries) != len(keys):
            raise ValueError("Sparse attention requires the same number of packed Q and KV documents")
        return cls(
            local_seq_len,
            *cumulative_length_tensors(tuple(queries), tuple(keys), device),
            host_lengths=(tuple(queries), tuple(keys)),
        )


@dataclass(frozen=True)
class SparseAttentionInputs:
    """Invocation-local operands and the resolved dense/sparse training stage."""

    index_states: tuple[torch.Tensor | None, ...]
    attention_states: tuple[torch.Tensor, ...]
    metadata: SparseAttentionSequenceMetadata
    use_dense: bool
    query_residual: torch.Tensor | None = None
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    selected: torch.Tensor | None = None


@dataclass(frozen=True)
class CPSparseAttentionSequenceMetadata(SparseAttentionSequenceMetadata):
    """CP kernel segments and optional ranges into the flattened global key bank."""

    key_ranges: tuple[tuple[int, int], ...] = ()
    _: KW_ONLY = KW_ONLY
    document_plan: PackedDocumentPlan | None = None
    aligned_documents: bool = True
    batch_plan: CPBatchPlan | None = None


def build_cp_sequence_metadata(
    *, batch_size: int, local_seq_len: int, device: torch.device, cp_size: int, cp_rank: int,
    actual_seq_len: torch.Tensor | Sequence[int] | None = None, kwargs: Mapping[str, Any] | None = None,
) -> CPSparseAttentionSequenceMetadata:
    """Project each rank's non-empty query fragments and causal KV prefixes.

    Args:
        batch_size: Number of batch-major rows.
        local_seq_len: Equal contiguous token count per row and CP rank.
        device: Kernel metadata device.
        cp_size: Context-parallel degree.
        cp_rank: Rank within the borrowed CP group.
        actual_seq_len: Global cumulative packed endpoints without leading zero.
        kwargs: Supported packed aliases, including packed_seq_params.

    Returns:
        This rank's cumulative Q/K endpoints and the consumed key-bank ranges.
    """
    global_length = local_seq_len * cp_size
    total = batch_size * global_length
    packed = dict(kwargs or {})
    if actual_seq_len is not None:
        packed["actual_seq_len"] = actual_seq_len
    queries, keys = resolve_packed_sequence_lengths(packed, total, total)
    fold = packed.get("dsa_fold_plan")
    if fold is not None:
        return _fold_metadata(fold, cp_size, batch_size, total, queries, keys, cp_rank, device)
    if queries is None:
        queries = keys = [(row + 1) * global_length for row in range(batch_size)]
    if len(queries) != len(keys):
        raise ValueError("Sparse attention requires the same number of packed Q and KV documents")
    if cp_size > 1 and queries != keys:
        raise ValueError("Sparse attention CP requires matching packed Q and KV document boundaries")
    plan = packed_document_plan(tuple(queries), tuple(keys), batch_size, local_seq_len, cp_size, cp_rank)
    return CPSparseAttentionSequenceMetadata(
        plan.key_ends[-1] if plan.key_ranges else (cp_rank + 1) * local_seq_len,
        *cumulative_length_tensors(plan.query_ends, plan.key_ends, device),
        key_ranges=plan.key_ranges, document_plan=plan, host_lengths=(plan.query_ends, plan.key_ends),
        aligned_documents=queries == keys,
    )


def _fold_metadata(fold, cp_size, batch_size, total, queries, keys, cp_rank, device):
    if (not isinstance(fold, DSAFoldPlan) or len(fold.pairs) != cp_size or batch_size != 1
            or fold.ends[-1] != total or (queries is not None and (
                tuple(queries) != fold.ends or tuple(keys) != fold.ends))):
        raise ValueError("DSA fold plan disagrees with global packed boundaries or CP topology")
    q_ends, k_ends, ranges = fold.prefixes(cp_rank)
    return CPSparseAttentionSequenceMetadata(
        k_ends[-1], *cumulative_length_tensors(q_ends, k_ends, device),
        key_ranges=ranges, host_lengths=(q_ends, k_ends), aligned_documents=False,
    )


def _pack_key_prefixes(tensor: torch.Tensor, ranges: tuple) -> torch.Tensor:
    """Pack active prefixes without copying the common single-range case."""
    flat = tensor.flatten(0, 1)
    parts = [flat[begin:end] for begin, end in ranges]
    return (parts[0] if len(parts) == 1 else torch.cat(parts)).unsqueeze(0)


def _gather_key_banks(
    context: CPContext, overlap: bool,
    index_states: tuple[torch.Tensor, ...], attention_states: tuple[torch.Tensor, ...],
    metadata: CPSparseAttentionSequenceMetadata,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Gather each layer's KV and only a Full layer's Indexer key bank.

    Shared layers consume their leader's already-gathered Indexer states and
    local-query Top-K. Their own main-attention KV must still be exchanged.
    Every rank follows the same construction-time role and collective order.
    """
    query, latent_kv, query_rope, key_rope = attention_states
    tensors = (index_states[1], latent_kv, key_rope) if index_states else (latent_kv, key_rope)
    if overlap:
        pending = tuple(context.launch_gather_sequence(tensor, dim=1) for tensor in tensors)
        gathered = tuple(receipt.wait()[0] for receipt in pending)
    else:
        gathered = tuple(context.gather_sequence(tensor, dim=1)[0] for tensor in tensors)
    indexer_bank_count = 1 if index_states else 0
    if metadata.key_ranges:
        # Repeated prefixes remain in autograd so their key gradients accumulate
        # before the existing gather adjoint reduces them to the source shards.
        gathered = (
            _pack_key_prefixes(tensor, metadata.key_ranges)
            for tensor in gathered
        )
    else:
        gathered = (
            tensor[:, :metadata.kv_prefix_length].contiguous() for tensor in gathered
        )
    if indexer_bank_count:
        index_key, latent_kv, key_rope = gathered
        ready_index_states = (index_states[0], index_key, index_states[2])
    else:
        latent_kv, key_rope = gathered
        ready_index_states = ()
    return ready_index_states, (query, latent_kv, query_rope, key_rope)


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

    def __init__(self, mesh: Any, tp: Any, cp_size: int) -> None:
        """Borrow groups from the training mesh once at binding."""
        self.tp = CPContext(tp)
        combined = mesh[("cp", "tp")].flatten("dsa_cp_tp") if cp_size > 1 else tp
        self.context = CPContext(combined)
        if self.context.size != cp_size * self.tp.size or self.context.rank % self.tp.size != self.tp.rank:
            raise ValueError("DSA requires a CP-major TP-minor sequence mesh")

    def exchange(self, module: torch.nn.Module, hidden: torch.Tensor, positions: tuple | None,
                 lengths: Any, kwargs: dict, dense: bool, cached_kv: tuple | None = None) -> Any:
        """Keep local MLA weights sharded and gather only the sequence-sharded banks."""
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
