"""v013 profile: grammar v7 equals v6, mask cache, vision flash scope restores hooks."""

import unittest
import os
from pathlib import Path

import pytest
from types import SimpleNamespace

import torch

from api_pipeline import action_constraints as ac
from api_pipeline.vllm_worker import qwen_vision_flash_scope

V6_TEXT = r'text ::= "\"" json_character+ "\""'
V6_TAIL = r'request_tail ::= json_character* "\""'


def tokenizer():
    from transformers import AutoTokenizer

    model = Path(os.environ["COVIEW_MODEL_PATH"]).expanduser().resolve()
    return AutoTokenizer.from_pretrained(str(model), local_files_only=True)


def v6_spec(v7):
    lines = []
    for line in v7["grammar"].splitlines():
        if line.startswith("json_run ::="):
            continue
        if line.startswith("text ::="):
            line = V6_TEXT
        if line.startswith("request_tail ::="):
            line = V6_TAIL
        lines.append(line)
    return dict(v7, version=ac._V6, grammar="\n".join(lines))


class GrammarV7Tests(unittest.TestCase):
    def test_versions(self):
        self.assertIn(ac._V6, ac.REPLAY_VERSIONS)
        self.assertEqual(ac.planner_constraint(("UAV2",))["version"], ac.VERSION)

    @pytest.mark.integration(model=True, packages=("transformers", "xgrammar"))
    def test_v7_masks_equal_v6(self):
        tok = tokenizer()
        v7 = ac.planner_constraint(("UAV2", "UAV3"))
        v6 = v6_spec(v7)
        samples = [
            '{"local_observation":"A white H, tab\\t and a quote \\" here.","local_evidence":',
            '{"local_observation":"x\\u00e9y plain text","local_evidence":',
        ]
        for sample in samples:
            ids = tok.encode(sample)
            left = ac._sequence_token_mask(tok, 152064, ids, v6)
            right = ac._sequence_token_mask(tok, 152064, ids, v7)
            self.assertTrue(torch.equal(left, right), sample)

    @pytest.mark.integration(model=True, packages=("transformers", "xgrammar"))
    def test_mask_cache_reuses_result(self):
        tok = tokenizer()
        spec = ac.planner_constraint(("UAV2",))
        ids = tok.encode('{"local_observation":"plain"')
        first = ac.sequence_token_mask(tok, 152064, ids, spec)
        self.assertTrue(torch.equal(ac.sequence_token_mask(tok, 152064, ids, spec), first))
        self.assertEqual(ac.precompute_sequence_masks(tok, 152064, [(ids, spec)]), 0)


@pytest.mark.integration(packages=("flash_attn",))
class VisionFlashScopeTests(unittest.TestCase):
    def test_routes_to_fallback_and_restores_even_on_error(self):
        original = lambda *args, **kwargs: "original"
        module = SimpleNamespace(get_vit_attn_backend=original)
        with qwen_vision_flash_scope(module, "TORCH_SDPA"):
            self.assertEqual(module.get_vit_attn_backend(head_size=80), "TORCH_SDPA")
        self.assertIs(module.get_vit_attn_backend, original)
        with self.assertRaises(KeyError):
            with qwen_vision_flash_scope(module, "TORCH_SDPA"):
                raise KeyError("boom")
        self.assertIs(module.get_vit_attn_backend, original)


if __name__ == "__main__":
    unittest.main()
