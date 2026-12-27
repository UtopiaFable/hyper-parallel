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
"""V3.2 decoder tests with real native DSA kernels."""

import unittest

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.models.deepseek_v32.adapter.decoder import DSADecoderLayer
from tests.ut.components.modules.test_dsa_indexer_share import config


def decoder(config_obj, index):
    """Build a small dense FFN with native MLA attention."""
    source = nn.Module()
    source.self_attn = DeepseekSparseAttention(config=config_obj, layer_idx=index)
    source.mlp = nn.Linear(16, 16)
    source.input_layernorm = nn.LayerNorm(16)
    source.post_attention_layernorm = nn.LayerNorm(16)
    return DSADecoderLayer(source)


class TestDecoder(unittest.TestCase):
    """Exercise the actual per-layer return contract."""

    def test_short_group_and_resume(self) -> None:
        """Only live intra-group edges carry state, including after restoration."""
        cfg = config(num_hidden_layers=3, dsa_indexer_types=None, dsa_indexer_topk_freq=2,
                     dsa_indexer_share_loss="served", dsa_indexer_hadamard=True)
        model = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
        x = torch.randn(1, 6, 16)
        output = model(x)
        output.square().mean().backward()
        self.assertIsNone(model[1].self_attn.indexer)
        for i in (0, 2):
            self.assertGreater(model[i].self_attn.indexer.wq_b.weight.grad.norm().item(), 0)
        restored = nn.Sequential(*(decoder(cfg, i) for i in range(3)))
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(x), output)
