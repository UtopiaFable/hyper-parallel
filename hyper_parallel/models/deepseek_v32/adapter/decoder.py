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

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    IndexShareState, _indexer_roles,
)
from hyper_parallel.models.replacement import module_replacement


class DSADecoderLayer(nn.Module):
    """Keep HF parameter names and restrict the lifetime of each selection to its group."""

    def __init__(self, module: nn.Module):
        super().__init__()
        for name, child in module.named_children():
            self.add_module(name, child)
        self.training = module.training
        config = self.self_attn.config
        self.layer_idx = self.self_attn.layer_idx
        roles = _indexer_roles(config, config.num_hidden_layers)
        self.shared = bool(roles and roles[self.layer_idx] == "shared")
        self.publish = bool(roles and roles[self.layer_idx + 1:self.layer_idx + 2] == ("shared",))

    def forward(
        self, hidden_states: torch.Tensor | tuple[torch.Tensor, IndexShareState],
        attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
        past_key_values: Any = None, use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None, **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, IndexShareState]:
        """Pass state through the ordinary decoder loop without a module-global cache."""
        if past_key_values is not None or use_cache:
            raise ValueError("DSA training requires use_cache=False")
        if self.shared != isinstance(hidden_states, tuple):
            raise ValueError(f"Missing or unexpected IndexShare state at layer {self.layer_idx}")
        hidden, previous = hidden_states if self.shared else (hidden_states, None)
        result = self.self_attn(
            hidden_states=self.input_layernorm(hidden), attention_mask=attention_mask,
            position_ids=position_ids, position_embeddings=position_embeddings,
            index_state=previous, **kwargs,
        )
        hidden = hidden + result[0]
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return (hidden, result[2]) if self.publish else hidden


@module_replacement
def replace_dsa_decoder(*, module: nn.Module, module_fqn: str, context: Any) -> nn.Module:
    """Adapt the decoder alongside the DeepseekSparseAttention module replacement."""
    del module_fqn, context
    return DSADecoderLayer(module)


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
        if freeze_backbone and (not layer.self_attn.use_dense_attention() or layer.self_attn.freeze_dsa
                                or not layer.self_attn.dsa_loss_coeff):
            raise ValueError("Frozen warm-up requires dense attention and a trainable Indexer with nonzero KL")
        layers.append(layer)
    decoder.layers = layers
    model.config.use_cache = False
    if freeze_backbone:
        model.requires_grad_(False)
        for layer in layers:
            if layer.self_attn.indexer is not None:
                layer.self_attn.indexer.requires_grad_(True)
    return model
