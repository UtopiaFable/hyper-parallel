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

from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.models.deepseek_v32.adapter.decoder import DSADecoderLayer, prepare_dsa_model
from hyper_parallel.models.module_build import (
    build_module_context, prepare_model_components, resolve_effective_model_spec,
)
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.models.deepseek_v32.adapter.mtp import (
    DSAMultiTokenPrediction, forward_with_mtp, shifted_documents,
)
from hyper_parallel.models.pipeline import PipelineConfig, partition_model


def tiny_model(frequency: int = 2) -> DeepseekV32ForCausalLM:
    """Construct a four-layer dense crop without downloading a checkpoint."""
    cfg = DeepseekV32Config.from_dict({
        "hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 2, "num_key_value_heads": 2,
        "q_lora_rank": 8, "kv_lora_rank": 8, "qk_rope_head_dim": 4, "qk_nope_head_dim": 4,
        "v_head_dim": 4, "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4, "num_hidden_layers": 4,
        "vocab_size": 64, "mlp_layer_types": ["dense"] * 4, "use_cache": False,
    })
    cfg.dsa_indexer_topk_freq = frequency
    cfg.dsa_loss_coeff = 0.2
    cfg._attn_implementation = "eager"
    return prepare_dsa_model(DeepseekV32ForCausalLM(cfg))


class TestPipeline(unittest.TestCase):
    """Verify endpoint pruning, group cuts and full checkpoint names."""

    def test_recipe_leaf_replacement(self) -> None:
        """The generic builder upgrades the decoder without a conflicting parent rule."""
        config = tiny_model().config
        model = DeepseekV32ForCausalLM(config)
        request = ModuleReplacementRequest(("*.self_attn",), DeepseekSparseAttention)
        setup = SimpleNamespace(module_replacement_requests=(request,))
        context = build_module_context(setup, model_spec=resolve_effective_model_spec(config), config=config)
        model, mapping = prepare_model_components(model, context)
        self.assertTrue(mapping)
        self.assertIsInstance(model.model.layers[0], DSADecoderLayer)
        self.assertIsNone(model.model.layers[1].self_attn.indexer)
        ids = torch.randint(0, 64, (1, 8))
        loss = model(input_ids=ids, labels=ids, actual_seq_len=[4, 8]).loss
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_mtp_kv_gradient_and_boundaries(self) -> None:
        """A later MTP depth differentiates through the preceding depth's normalized bank."""
        model = tiny_model()
        cfg = model.config
        cfg.mtp_num_layers = 3
        cfg.mtp_dsa_indexer_types = ["full", "shared", "full"]
        cfg.mtp_share_parameters = True
        cfg.mtp_share_kv_cache = True
        mtp = DSAMultiTokenPrediction(cfg)
        ids = torch.arange(8)[None]
        ends = (3, 8)
        futures = tuple(shifted_documents(ids, ends, i, 0) for i in (1, 2, 3))
        labels = tuple(shifted_documents(ids, ends, i, -100) for i in (2, 3, 4))
        self.assertEqual(futures[0].tolist(), [[1, 2, 0, 4, 5, 6, 7, 0]])
        values = []
        attn = mtp.depths[0].layer.self_attn
        handle = attn.kv_a_layernorm.register_forward_hook(lambda _, args, value: values.append(value))
        try:
            out = mtp(model.model.embed_tokens(ids), futures, model.model.embed_tokens, actual_seq_len=ends)
        finally:
            handle.remove()
        self.assertEqual(len(values), 2)
        self.assertIsNone(mtp.depths[1].layer.self_attn.indexer)
        self.assertIs(mtp.depths[2].layer.self_attn.indexer, attn.indexer)
        loss = mtp.loss(out, labels, model.lm_head, coefficient=0.2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(attn.linear_qkv.weight.grad.norm().item(), 0)
        model.mtp = mtp
        model.zero_grad()
        main, draft = forward_with_mtp(model, ids, shifted_documents(ids, ends, 1, -100), actual_seq_len=ends)
        (main + draft).backward()
        self.assertGreater(attn.indexer.wq_b.weight.grad.norm().item(), 0)
        self.assertGreater(model.model.embed_tokens.weight.grad.norm().item(), 0)

    def test_stages(self) -> None:
        """Separate stages and unsplit model must produce the same logits and gradients."""
        model = tiny_model()
        first, last = copy.deepcopy(model), copy.deepcopy(model)
        for rank, stage in enumerate((first, last)):
            partition_model(stage, SimpleNamespace(pp_rank=rank, pp_size=2))
        ids = torch.randint(0, 64, (1, 8))
        batch = {"input_ids": ids, "labels": ids, "actual_seq_len": [4, 8], "use_cache": False}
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
