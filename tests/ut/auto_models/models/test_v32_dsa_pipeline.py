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
"""V3.2 stage boundaries with actual HF decoder forwards."""

import copy
from types import SimpleNamespace
import unittest

import torch
from transformers import DeepseekV32Config, DeepseekV32ForCausalLM

from hyper_parallel.models.deepseek_v32.adapter.decoder import prepare_dsa_model
from hyper_parallel.models.pipeline import PipelineConfig, partition_model


def tiny_model(frequency: int = 2) -> DeepseekV32ForCausalLM:
    """Construct a four-layer dense crop without downloading a checkpoint."""
    cfg = DeepseekV32Config(
        hidden_size=32, intermediate_size=48, num_attention_heads=2, num_key_value_heads=2,
        q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4,
        v_head_dim=4, index_n_heads=2, index_head_dim=8, index_topk=4, num_hidden_layers=4,
        vocab_size=64, mlp_layer_types=["dense"] * 4, use_cache=False,
    )
    cfg.dsa_indexer_topk_freq = frequency
    cfg.dsa_loss_coeff = 0.2
    cfg._attn_implementation = "eager"
    return prepare_dsa_model(DeepseekV32ForCausalLM(cfg))


class TestPipeline(unittest.TestCase):
    """Verify endpoint pruning, group cuts and full checkpoint names."""

    def test_stages(self) -> None:
        """Separate stages and unsplit model must produce the same logits and gradients."""
        model = tiny_model()
        first, last = copy.deepcopy(model), copy.deepcopy(model)
        for rank, stage in enumerate((first, last)):
            partition_model(stage, SimpleNamespace(pp_rank=rank, pp_size=2))
        ids = torch.randint(0, 64, (1, 8))
        batch = dict(input_ids=ids, labels=ids, actual_seq_len=[4, 8], use_cache=False)
        expected = model(**batch)
        result = last(**batch, pipeline_inputs=first(**batch))
        torch.testing.assert_close(result.logits, expected.logits)
        expected.loss.backward()
        result.loss.backward()
        reference = dict(model.named_parameters())
        for stage in (first, last):
            for name, param in stage.named_parameters():
                torch.testing.assert_close(param.grad, reference[name].grad)

    def test_split_cannot_bisect_group(self) -> None:
        """Invalid virtual stages must fail before endpoints are pruned."""
        with self.assertRaisesRegex(ValueError, "IndexShare"):
            partition_model(tiny_model(), SimpleNamespace(pp_rank=0, pp_size=2),
                            PipelineConfig(schedule="interleaved_1f1b"))

    def test_interleaved_chunks(self) -> None:
        """Each round-robin partition retains its global layer index."""
        model = tiny_model(1)
        tokens = torch.randint(0, 64, (1, 8))
        values = ()
        for index in range(4):
            stage = copy.deepcopy(model)
            partition_model(stage, SimpleNamespace(pp_rank=index % 2, pp_size=2),
                            PipelineConfig(schedule="interleaved_1f1b"), index // 2)
            self.assertEqual(list(stage.model.layers), [str(index)])
            values = stage(input_ids=tokens, pipeline_inputs=values)
        torch.testing.assert_close(values.logits, model(input_ids=tokens).logits)
