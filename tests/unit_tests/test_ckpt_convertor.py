# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for the OpenPI checkpoint convertors."""

import numpy as np

from rlinf.utils.ckpt_convertor.openpi.jax_to_openpi import _unwrap_value_leaves


def test_jax_value_wrappers_are_unwrapped():
    kernel = np.zeros((4, 2), dtype=np.float32)
    bias = np.ones(2, dtype=np.float32)
    tree = {
        "PaliGemma": {
            "img": {"pos_embedding": {"value": kernel}},
            "llm": {"layers": {"Dense_0": {"kernel": {"value": kernel}}}},
        },
        "action_in_proj": {"kernel": {"value": kernel}, "bias": {"value": bias}},
    }

    unwrapped = _unwrap_value_leaves(tree)

    assert unwrapped["PaliGemma"]["img"]["pos_embedding"] is kernel
    assert unwrapped["PaliGemma"]["llm"]["layers"]["Dense_0"]["kernel"] is kernel
    assert unwrapped["action_in_proj"]["kernel"] is kernel
    assert unwrapped["action_in_proj"]["bias"] is bias


def test_export_envscaler_hf_reloads_trained_weights(tmp_path, monkeypatch):
    import sys

    import pytest
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    from examples.agent.envscaler.export_hf import main

    base = tmp_path / "base"
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=4,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
        )
    )
    model.save_pretrained(base)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"A": 0, "B": 1, "C": 2, "D": 3}))
    )
    tokenizer.save_pretrained(base)
    with torch.no_grad():
        model.lm_head.weight.fill_(0.125)
    weights = tmp_path / "full_weights.pt"
    torch.save(model.state_dict(), weights)
    output = tmp_path / "export"
    output.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_hf.py",
            "--base-model",
            str(base),
            "--weights",
            str(weights),
            "--output-dir",
            str(output),
            "--dtype",
            "float32",
        ],
    )
    main()
    exported = AutoModelForCausalLM.from_pretrained(output)
    assert AutoTokenizer.from_pretrained(output).get_vocab() == tokenizer.get_vocab()
    torch.testing.assert_close(exported.state_dict(), model.state_dict())
    torch.testing.assert_close(exported.lm_head.weight, model.lm_head.weight)
    with pytest.raises(SystemExit, match="2"):
        main()
