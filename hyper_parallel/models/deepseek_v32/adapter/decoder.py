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
"""Decoder adapter carrying IndexShare state explicitly inside a group."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    DeepseekSparseAttentionModule, _indexer_roles,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.group_backward import (
    collect_indexer_terms, finish_indexer_group,
)
from hyper_parallel.core.activation_memory.recompute_state import get_recompute_state
from hyper_parallel.core.activation_memory.api import checkpoint


class DSADecoderLayer(nn.Module):
    """Keep HF parameter names and restrict the lifetime of each selection to its group."""

    def __init__(self, module: nn.Module) -> None:
        """Adopt the existing modules without changing parameter names."""
        super().__init__()
        for name, child in module.named_children():
            self.add_module(name, child)
        self.training = module.training
        config = self.self_attn.config
        self.layer_idx = self.self_attn.layer_idx
        roles = _indexer_roles(config, config.num_hidden_layers)
        self.shared = bool(roles and roles[self.layer_idx] == "shared")
        self.early_backward = bool(getattr(config, "dsa_layerwise_indexer_backward", False))
        self.recompute_mlp = bool(getattr(config, "dsa_recompute_mlp", False))
        self.publish = bool(roles and roles[self.layer_idx + 1:self.layer_idx + 2] == ("shared",))

    def forward(
        self, hidden_states: torch.Tensor | tuple,
        attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
        past_key_values: Any = None, use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None, **kwargs: Any,
    ) -> torch.Tensor | tuple:
        """Pass state through the ordinary decoder loop without a module-global cache."""
        if past_key_values is not None or use_cache:
            raise ValueError("DSA training requires use_cache=False")
        if self.shared != isinstance(hidden_states, tuple):
            raise ValueError(f"Missing or unexpected IndexShare state at layer {self.layer_idx}")
        hidden, previous = hidden_states[:2] if self.shared else (hidden_states, None)
        early = all((self.training, self.early_backward, torch.is_grad_enabled()))
        terms, params = None, ()
        if early:
            if get_recompute_state() is not None:
                raise ValueError("Checkpoint the MLP or SFA separately when using early Indexer backward")
            if self.shared:
                terms, params = hidden_states[2:]
            else:
                terms = []
                params = tuple(p for p in self.self_attn.indexer.parameters() if p.requires_grad)
        with collect_indexer_terms(terms):
            result = self.self_attn(
                hidden_states=self.input_layernorm(hidden), attention_mask=attention_mask,
                position_ids=position_ids, position_embeddings=position_embeddings,
                index_state=previous, **kwargs,
            )
        hidden = hidden + result[0]
        if early and not self.publish:
            hidden = finish_indexer_group(hidden, terms, params)
        hidden = hidden + self._feed_forward(hidden)
        if self.publish:
            return (hidden, result[2], terms, params) if early else (hidden, result[2])
        return hidden

    def _feed_forward(self, hidden):
        if self.training and self.recompute_mlp:
            return checkpoint(self._normalized_mlp, hidden, use_reentrant=False)
        return self._normalized_mlp(hidden)

    def _normalized_mlp(self, hidden):
        return self.mlp(self.post_attention_layernorm(hidden))


def finalize_dsa_decoder(model: nn.Module) -> None:
    """Upgrade HF layer interfaces after attention replacement, without nested replacement rules."""
    decoder = getattr(model, "model", model)
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, nn.ModuleList) or not layers:
        return
    config = decoder.config
    roles = _indexer_roles(config, len(layers))
    enabled = (roles and "shared" in roles) or any(getattr(config, flag, False) for flag in (
        "dsa_layerwise_indexer_backward", "dsa_recompute_mlp", "dsa_freeze_backbone",
    ))
    if not enabled:
        return
    if not all(isinstance(layer.self_attn, DeepseekSparseAttentionModule) for layer in layers):
        raise ValueError("Replace every V3.2 self_attn with DeepseekSparseAttention before enabling DSA training")
    for index, layer in enumerate(layers):
        if not isinstance(layer, DSADecoderLayer):
            layers[index] = DSADecoderLayer(layer)
    config.use_cache = False
    if getattr(config, "dsa_freeze_backbone", False):
        _freeze_backbone(model, layers)


def _freeze_backbone(model, layers):
    if any(not layer.self_attn.use_dense_attention() or layer.self_attn.freeze_dsa
           or not layer.self_attn.dsa_loss_coeff for layer in layers):
        raise ValueError("Frozen warm-up requires dense attention and a trainable Indexer with nonzero KL")
    model.requires_grad_(False)
    for layer in layers:
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.requires_grad_(True)


def prepare_dsa_model(model: nn.Module, *, freeze_backbone: bool = False, **options: Any) -> nn.Module:
    """Convert a loaded HF V3.2 model before optimizer creation or parallel wrapping.

    Args:
        model: Unwrapped HF causal LM with decoder layers in model.layers.
        freeze_backbone: Restrict training to active Indexers for dense warm-up.
        **options: DeepseekSparseAttention family options.
    """
    decoder = model.model
    layers = nn.ModuleList()
    for index, source in enumerate(decoder.layers):
        layer = DSADecoderLayer(source)
        layer.self_attn = DeepseekSparseAttention(
            module=source.self_attn, module_fqn=f"model.layers.{index}.self_attn", **options,
        )
        layers.append(layer)
    decoder.layers = layers
    model.config.use_cache = False
    if freeze_backbone or getattr(model.config, "dsa_freeze_backbone", False):
        _freeze_backbone(model, layers)
    return model
