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
"""Eager V3.2 pipeline stages with stage-local IndexShare groups."""

from types import MethodType
from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast

from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    _indexer_roles,
)
from hyper_parallel.models.pipeline import PipelineAdapterSpec, PipelinePartition


def _decoder_stage(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                   inputs_embeds=None, use_cache=False, pipeline_inputs=(), **kwargs):
    if use_cache or past_key_values is not None:
        raise ValueError("V3.2 pipeline training does not accept an inference cache")
    if self.embed_tokens is None:
        if len(pipeline_inputs) != 1:
            raise ValueError("Expected exactly one hidden tensor from the previous DSA stage")
        hidden = pipeline_inputs[0]
    else:
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    if position_ids is None:
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    embeddings = self.rotary_emb(hidden, position_ids=position_ids)
    for layer in self.layers.values():
        hidden = layer(hidden, attention_mask=attention_mask, position_ids=position_ids,
                       position_embeddings=embeddings, **kwargs)
    if self.norm is None:
        return (hidden,)
    return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden))


def _nonterminal(self, input_ids=None, **kwargs: Any):
    kwargs.pop("labels", None)
    return self.model(input_ids=input_ids, **kwargs)


def install_stage(model: nn.Module, partition: PipelinePartition) -> None:
    """Reject cuts through a shared group before releasing non-local endpoints."""
    if partition.mpipe:
        raise ValueError("V3.2 supports ordinary and interleaved pipeline schedules without MPipe replicas")
    roles = _indexer_roles(model.config, len(model.model.layers))
    if roles and any(boundary < len(roles) and roles[boundary] != "full"
                     for boundary in (partition.start, partition.stop)):
        raise ValueError("Each V3.2 pipeline chunk must start at an IndexShare Full layer")
    decoder = model.model
    decoder.forward = MethodType(_decoder_stage, decoder)
    if not partition.is_first:
        decoder.embed_tokens = None
    if not partition.is_last:
        decoder.norm = model.lm_head = None
        model.forward = MethodType(_nonterminal, model)


def get_pipeline_spec() -> PipelineAdapterSpec:
    """Keep global layer indices across physical and interleaved stages."""
    return PipelineAdapterSpec("model.layers", install_stage)
