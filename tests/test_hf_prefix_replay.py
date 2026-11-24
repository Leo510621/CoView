"""Tiny CPU forward/graph checks. No generation, backward or optimizer calls."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


if torch is not None:

    class ShapeSensitiveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.25))
            self.calls = []

        def prepare_inputs_for_generation(
            self, input_ids, attention_mask, cache_position, use_cache, logits_to_keep, **kwargs
        ):
            if not torch.equal(cache_position, torch.arange(input_ids.shape[-1])):
                raise AssertionError("cache positions do not cover this exact prefix")
            return dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        def forward(
            self,
            input_ids,
            attention_mask,
            use_cache=False,
            logits_to_keep=0,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            length = input_ids.shape[-1]
            self.calls.append(
                {
                    "length": length,
                    "ids": input_ids.tolist()[0],
                    "mask_length": attention_mask.shape[-1],
                    "use_cache": use_cache,
                    "logits_to_keep": logits_to_keep,
                    "images": image_grid_thw.shape[0] if image_grid_thw is not None else None,
                    "pixels_storage": pixel_values.untyped_storage().data_ptr()
                    if pixel_values is not None
                    else None,
                }
            )
            positions = torch.arange(1, length + 1).float().reshape(1, length, 1)
            logits = positions * self.scale * torch.arange(4).float().reshape(1, 1, 4)
            if logits_to_keep:
                logits = logits[:, -logits_to_keep:]
            return SimpleNamespace(logits=logits)


@unittest.skipIf(
    torch is None, "requires the project's Torch runtime; local Mac check does not load a GPU stack"
)
class HFPrefixReplayTests(unittest.TestCase):
    def inputs(self):
        ids = torch.tensor([[1, 1, 2, 1, 3]])
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.tensor([[0.1, 0.2, 0.3]]),
        }

    def test_exact_prefix_lengths_targets_and_source_pixels_are_preserved(self):
        from collab_vlm.research_plan.inference import exact_prefix_response_logprobs

        model, inputs = ShapeSensitiveModel(), self.inputs()
        with torch.no_grad():
            actual = exact_prefix_response_logprobs(model, inputs, 2, 3)
        expected = torch.stack(
            [
                torch.log_softmax(torch.arange(4).float() * 0.25 * length, 0)[label]
                for length, label in ((2, 2), (3, 1), (4, 3))
            ]
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual([row["ids"] for row in model.calls], [[1, 1], [1, 1, 2], [1, 1, 2, 1]])
        self.assertTrue(
            all(
                row["mask_length"] == row["length"]
                and not row["use_cache"]
                and row["logits_to_keep"] == 1
                and row["images"] == 1
                for row in model.calls
            )
        )
        self.assertEqual(
            {row["pixels_storage"] for row in model.calls},
            {inputs["pixel_values"].untyped_storage().data_ptr()},
        )

    def test_differentiable_prefixes_checkpoint_only_shared_inputs_without_backward(self):
        from collab_vlm.research_plan.inference import exact_prefix_response_logprobs
        from torch.utils.checkpoint import checkpoint

        model, inputs, saved_shapes = ShapeSensitiveModel(), self.inputs(), []

        def packed(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor

        with (
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(packed, lambda value: value),
            patch("torch.utils.checkpoint.checkpoint", wraps=checkpoint) as observed,
        ):
            actual = exact_prefix_response_logprobs(model, inputs, 2, 3)
        self.assertTrue(actual.requires_grad)
        self.assertEqual(observed.call_count, 3)
        self.assertTrue(
            all(call.kwargs["use_reentrant"] is False for call in observed.call_args_list)
        )
        self.assertTrue(
            all(shape == (0,) or shape in {(1, 2), (1, 3), (1, 4)} for shape in saved_shapes)
        )
        self.assertIsNone(model.scale.grad)

    def test_hf_stage_replay_keeps_blind_planner_and_two_image_answer_separate(self):
        from api_pipeline.qwen_runtime import stage_response_logprobs

        model = ShapeSensitiveModel()
        planner = self.inputs()
        response = [2, 1, 3, 0, 1, 3]
        # Two independent contexts: the answer context is the two-crop prompt
        # (the masked tool span) plus the sampled answer. It does NOT contain
        # the planner prompt, the contract, or the planner full local image.
        ids = torch.tensor([response[3:]])
        answer = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "image_grid_thw": torch.tensor([[1, 1, 1], [1, 1, 1]]),
            "pixel_values": torch.tensor([[0.7, 0.8, 0.9], [0.4, 0.5, 0.6]]),
        }
        item = SimpleNamespace(
            prompt_ids=[1, 1],
            response_ids=response,
            mask=[1, 1, 1, 0, 1, 1],
            planner_inputs=planner,
            inputs=answer,
            extra={
                "contract_tokens": 3,
                "tool_tokens": 1,
                "answer_tokens": 2,
                "generation": {"contract": {"backend": "transformers"}},
            },
        )
        with torch.no_grad():
            actual = stage_response_logprobs(model, item, "cpu")
        # Planner forwards grow over its own prefix; the answer forwards start
        # at the independent two-crop context, not at prompt+contract+tool.
        self.assertEqual([row["length"] for row in model.calls], [2, 3, 4, 1, 2])
        self.assertEqual([row["images"] for row in model.calls], [1, 1, 1, 2, 2])
        self.assertEqual(actual.shape, (6,))
        self.assertEqual(float(actual[3]), 0)
        self.assertEqual(
            item.extra["probability_replay_forward"], "exact_sampled_prefix_no_kv_cache"
        )
        model.calls.clear()
        item.extra["generation"]["contract"]["backend"] = "vllm"
        with torch.no_grad():
            stage_response_logprobs(model, item, "cpu")
        # vLLM full-stage reference: planner over its own 5 tokens, then the
        # answer over its independent 3-token context (not 8 = prompt+all).
        self.assertEqual([row["length"] for row in model.calls], [5, 3])
        self.assertEqual(item.extra["probability_replay_forward"], "full_stage_pytorch_reference")

    def test_nonunit_sampling_uses_the_same_declared_warper_order(self):
        from collab_vlm.research_plan.inference import exact_prefix_response_logprobs

        inputs = self.inputs()
        inputs["input_ids"] = torch.tensor([[1, 1, 3, 2, 3]])
        with torch.no_grad():
            actual = exact_prefix_response_logprobs(
                ShapeSensitiveModel(),
                inputs,
                2,
                3,
                sampling={"temperature": 2.0, "top_k": 2, "top_p": 1.0},
            )
        expected = []
        for length, label in ((2, 3), (3, 2), (4, 3)):
            logits = torch.arange(4).float() * 0.25 * length / 2
            logits[:2] = -float("inf")
            expected.append(torch.log_softmax(logits, 0)[label])
        self.assertTrue(torch.equal(actual, torch.stack(expected)))

    def test_cached_or_misaligned_replay_is_rejected(self):
        from collab_vlm.research_plan.inference import exact_prefix_response_logprobs

        model = ShapeSensitiveModel()
        with self.assertRaisesRegex(RuntimeError, "preexisting cache"):
            exact_prefix_response_logprobs(
                model, {**self.inputs(), "past_key_values": object()}, 2, 3
            )
        with self.assertRaisesRegex(RuntimeError, "original stage"):
            exact_prefix_response_logprobs(model, self.inputs(), 2, 4)
        self.assertFalse(model.calls)


if __name__ == "__main__":
    unittest.main()
