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
"""Multi-token prediction using an independent logical DSA sharing layout."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn
from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32DecoderLayer

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.models.deepseek_v32.adapter.decoder import DSADecoderLayer


def shifted_documents(tokens: torch.Tensor, ends: tuple[int, ...], depth: int, fill: int) -> torch.Tensor:
    """Shift on original document boundaries before any CP or TP slicing."""
    if (tokens.ndim != 2 or tokens.size(0) != 1 or not ends or ends[-1] != tokens.size(1)
            or any(a >= b for a, b in zip((0, *ends), ends)) or depth < 0):
        raise ValueError("MTP needs a full flattened row with increasing document endpoints")
    result = torch.full_like(tokens, fill)
    for start, end in zip((0, *ends), ends):
        if start + depth < end:
            result[:, start:end - depth] = tokens[:, start + depth:end]
    return result


class _MTPDepth(nn.Module):
    """Use one set of norm and projection parameters per physical depth."""

    def __init__(self, cfg, depth, options, tied):
        super().__init__()
        if tied is None:
            self.enorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.hnorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.eh_proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            source = DeepseekV32DecoderLayer(cfg, depth)
            source.self_attn = DeepseekSparseAttention(module=source.self_attn, **options)
        else:
            self.enorm, self.hnorm, self.eh_proj, self.norm = tied.enorm, tied.hnorm, tied.eh_proj, tied.norm
            # Distinct logical roles must not mutate the physical leader on replay.
            source = copy.copy(tied.layer)
            source._modules = source._modules.copy()
            attn = copy.copy(tied.layer.self_attn)
            attn._modules = attn._modules.copy()
            attn.layer_idx = depth
            attn._configure_indexer()
            if attn._index_share_leader not in (None, depth):
                attn.indexer = None
            source.self_attn = attn
        self.layer = DSADecoderLayer(source)

    def forward(self, state, embedded, **kwargs):
        """Carry only intra-group state between successive depths."""
        previous = state[0] if isinstance(state, tuple) else state
        merged = self.eh_proj(torch.cat((self.enorm(embedded), self.hnorm(previous)), dim=-1))
        layer_input = (merged, *state[1:]) if isinstance(state, tuple) else merged
        state = self.layer(layer_input, **kwargs)
        return state, self.norm(state[0] if isinstance(state, tuple) else state)


class DSAMultiTokenPrediction(nn.Module):
    """Run DSA prediction depths with optional shared parameters and differentiable MLA KV."""

    def __init__(self, config: Any, **attention_options: Any) -> None:
        """Allocate logical depths and tie their trainable modules when requested."""
        super().__init__()
        cfg = copy.copy(config)
        count = getattr(cfg, "mtp_num_layers", 0)
        if not isinstance(count, int) or count < 1 or not getattr(cfg, "mtp_enable_dsa", True):
            raise ValueError("MTP DSA requires a positive depth count and enabled DSA")
        cfg.num_hidden_layers = count
        cfg.mlp_layer_types = [config.mlp_layer_types[-1]] * count
        roles = getattr(cfg, "mtp_dsa_indexer_types", None)
        cfg.dsa_indexer_types = ["full"] * count if roles is None else roles
        tied = getattr(cfg, "mtp_share_parameters", True)
        self.share_kv = getattr(cfg, "mtp_share_kv_cache", False)
        if self.share_kv and (not tied or "shared" not in cfg.dsa_indexer_types):
            raise ValueError("MTP KV sharing requires tied parameters and at least one Shared depth")
        self.depths = nn.ModuleList()
        for depth in range(count):
            source = self.depths[0] if depth and tied else None
            self.depths.append(_MTPDepth(cfg, depth, attention_options, source))

    def forward(self, hidden: torch.Tensor, future_ids: tuple[torch.Tensor, ...],
                embedding: nn.Module, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Predict from aligned future tokens and the original query positions.

        Args:
            hidden: Local backbone activations before the last RMSNorm.
            future_ids: One document-shifted local token tensor per depth.
            embedding: Shared token embedding.
            **kwargs: Attention arguments, including the global packed boundaries and RoPE tables.
        """
        if len(future_ids) != len(self.depths) or any(x.shape != hidden.shape[:2] for x in future_ids):
            raise ValueError("MTP needs one aligned local input per depth")
        state = hidden
        outputs = []
        for layer, ids in zip(self.depths, future_ids):
            state, value = layer(state, embedding(ids), mtp_share_kv=self.share_kv, **kwargs)
            outputs.append(value)
        return tuple(outputs)

    def loss(self, outputs: tuple, targets: tuple, head: nn.Module, *, coefficient: float) -> torch.Tensor:
        """Average per-depth token means, ignoring document tails and all-masked depths."""
        if len(outputs) != len(self.depths) or len(outputs) != len(targets):
            raise ValueError("MTP targets must cover every prediction depth")
        terms = []
        for hidden, labels in zip(outputs, targets):
            logits = head(hidden).flatten(0, 1).float()
            loss = nn.functional.cross_entropy(logits, labels.flatten(), reduction="sum", ignore_index=-100)
            terms.append(loss / (labels != -100).sum().clamp_min(1))
        return torch.stack(terms).mean() * coefficient


def prepare_mtp_tokens(input_ids: torch.Tensor, shift_labels: torch.Tensor, ends: tuple[int, ...],
                       depths: int) -> tuple[tuple, tuple]:
    """Prepare lookahead inputs and already shifted targets before any reordering across ranks."""
    if depths < 1 or shift_labels.shape != input_ids.shape:
        raise ValueError("Expected aligned inputs, shifted labels and positive MTP depth")
    futures = tuple(shifted_documents(input_ids, ends, i, 0) for i in range(1, depths + 1))
    targets = tuple(shifted_documents(shift_labels, ends, i, -100) for i in range(1, depths + 1))
    return futures, targets


def forward_with_mtp(model: nn.Module, input_ids: torch.Tensor, shift_labels: torch.Tensor, *,
                     actual_seq_len: tuple[int, ...], position_ids: torch.Tensor | None = None,
                     coefficient: float = 0.1, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a complete packed V3.2 training forward with a registered model.mtp module.

    This convenience entry consumes one global row. For distributed token sharding use
    prepare_mtp_tokens before slicing and pass local inputs to DSAMultiTokenPrediction.
    """
    backbone = model.model
    futures, targets = prepare_mtp_tokens(input_ids, shift_labels, actual_seq_len, len(model.mtp.depths))
    hidden = backbone.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = torch.cat([torch.arange(end - start, device=input_ids.device)
                                  for start, end in zip((0, *actual_seq_len), actual_seq_len)])[None]
    positions = backbone.rotary_emb(hidden, position_ids=position_ids)
    options = {"position_embeddings": positions, "actual_seq_len": actual_seq_len, "position_ids": position_ids,
               **kwargs}
    for layer in backbone.layers:
        hidden = layer(hidden, **options)
    logits = model.lm_head(backbone.norm(hidden))
    main = nn.functional.cross_entropy(logits.flatten(0, 1).float(), shift_labels.flatten(), reduction="sum")
    main = main / (shift_labels != -100).sum().clamp_min(1)
    outputs = model.mtp(hidden, futures, backbone.embed_tokens, **options)
    return main, model.mtp.loss(outputs, targets, model.lm_head, coefficient=coefficient)
