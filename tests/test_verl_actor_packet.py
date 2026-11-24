"""CPU-only tests of CoView's independent stage carrier and replay adapter.

The pure packet checks run without the training stack. Tensor replay checks use
tiny CPU logits and mock only the grammar support; they do not certify GPU
numerical agreement, xgrammar compatibility, or actual optimizer updates.
"""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coview_verl.actor import validate_trajectory_packet, CoViewReplayMixin

try:
    import torch
except ImportError:
    torch = None


def packet(*, local_only=False, request_only=False):
    def encoded(ids, images, marker):
        return {
            "input_ids": [ids],
            "attention_mask": [[1] * len(ids)],
            "image_grid_thw": [[1, 4, 4]] * images,
            "pixel_values": [[marker]] * images,
        }

    sampling = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "constraint": {"stage": "test_only_grammar_support"},
    }
    value = {
        "episode_id": "cpu-fixture",
        "prompt_ids": [1, 2],
        "response_ids": [3, 4, 5, 6, 7, 8, 9],
        "mask": [1, 1, 0, 0, 0, 1, 1],
        "old_logprobs": [-0.2, -0.3, 0.0, 0.0, 0.0, -0.4, -0.5],
        "planner_inputs": encoded([1, 2, 3, 4], 1, 11),
        "inputs": encoded([5, 6, 7, 8, 9], 1 if local_only else 2, 22),
        "extra": {
            "contract_tokens": 2,
            "tool_tokens": 3,
            "answer_tokens": 2,
            "planner_image_count": 1,
            "planner_input_layout": "equal_tile_sheet_only",
            "local_crop_count": 7,
            "local_image_count": 1,
            "local_image_layout": "single_spatial_composite_unselected_pixels_black",
            "answer_image_count": 1 if local_only else 2,
            "no_collaboration": local_only,
            "generation": {
                name: {"backend": "vllm", "sampling": deepcopy(sampling)}
                for name in ("contract", "answer")
            },
        },
    }
    if request_only:
        value["response_ids"], value["mask"], value["old_logprobs"] = [3, 4], [1, 1], [-0.2, -0.3]
        value["extra"].update(tool_tokens=0, answer_tokens=0)
        value["inputs"] = value["planner_inputs"]
    return {"coview_trajectory": value}


class PacketValidationTests(unittest.TestCase):
    def test_two_independent_contexts_and_merged_images(self):
        item = validate_trajectory_packet(packet())
        self.assertEqual(item.planner_inputs["input_ids"], [[1, 2, 3, 4]])
        self.assertEqual(item.inputs["input_ids"], [[5, 6, 7, 8, 9]])
        self.assertEqual(len(item.inputs["image_grid_thw"]), 2)
        self.assertEqual(item.extra["local_crop_count"], 7)

    def test_none_and_invalid_contract(self):
        self.assertEqual(
            validate_trajectory_packet(packet(local_only=True)).extra["answer_image_count"], 1
        )
        self.assertEqual(
            validate_trajectory_packet(packet(request_only=True)).extra["answer_tokens"], 0
        )

    def test_tool_gradient_mask_and_probability_cannot_be_actions(self):
        for field, changed in (("mask", [1] * 7), ("old_logprobs", [-0.2] * 7)):
            value = packet()
            value["coview_trajectory"][field] = changed
            with self.assertRaises(ValueError):
                validate_trajectory_packet(value)

    def test_history_leak_and_image_mismatch_rejected(self):
        value = packet()
        value["coview_trajectory"]["inputs"]["input_ids"] = [[1, 2, 3, 4, 5, 6, 7, 8, 9]]
        with self.assertRaisesRegex(ValueError, "answer token context"):
            validate_trajectory_packet(value)
        value = packet()
        value["coview_trajectory"]["inputs"]["image_grid_thw"] *= 4
        with self.assertRaisesRegex(ValueError, "image count"):
            validate_trajectory_packet(value)


@unittest.skipIf(torch is None, "PyTorch is not installed on this CPU host")
class TensorReplayTests(unittest.TestCase):
    def run_forward(self, *, entropy=True, wrong_mask=False):
        value = packet()
        item = value["coview_trajectory"]
        for field in ("inputs", "planner_inputs"):
            item[field] = {
                key: torch.tensor(
                    values, dtype=torch.float32 if key == "pixel_values" else torch.long
                )
                for key, values in item[field].items()
            }
        calls = []

        class TinyModel:
            weight = torch.tensor(0.3, requires_grad=True)

            def __call__(self, **inputs):
                ids = inputs["input_ids"]
                calls.append(
                    {
                        "ids": ids.tolist(),
                        "images": len(inputs["image_grid_thw"]),
                        "pixels": inputs["pixel_values"].tolist(),
                    }
                )
                logits = self.weight * torch.arange(16, dtype=torch.float32)
                return SimpleNamespace(logits=logits.expand(1, ids.shape[-1], 16))

        model = TinyModel()
        actor = CoViewReplayMixin()
        actor.actor_module = model
        mask = item["mask"] + [0, 0]
        if wrong_mask:
            mask[2] = 1
        micro = {
            "responses": torch.tensor([item["response_ids"] + [0, 0]]),
            "response_mask": torch.tensor([mask]),
            "multi_modal_inputs": [value],
        }

        def known_support(rows, labels, actual_model, sampling):
            self.assertIn("constraint", sampling)
            support = torch.arange(rows.shape[-1])[None, :] != 0
            return rows.masked_fill(~support, float("-inf"))

        with patch(
            "api_pipeline.action_constraints.apply_replay_constraint", side_effect=known_support
        ):
            result = actor._forward_micro_batch(micro, 1.0, calculate_entropy=entropy)
        return result, calls, model, micro

    def test_real_cpu_entropy_and_action_gradients(self):
        (entropy, lp), calls, model, micro = self.run_forward()
        self.assertEqual([call["ids"] for call in calls], [[[1, 2, 3, 4]], [[5, 6, 7, 8, 9]]])
        self.assertEqual([call["images"] for call in calls], [1, 2])
        self.assertEqual(tuple(lp.shape), (1, 9))
        self.assertTrue(torch.equal(lp[0, 2:5], torch.zeros(3)))
        self.assertTrue(torch.equal(entropy[0, 2:5], torch.zeros(3)))
        self.assertGreater(float(entropy[0, 0].detach()), 0.0)
        expected_lp = torch.log_softmax(0.3 * torch.arange(1, 16), -1)
        expected_entropy = -(expected_lp.exp() * expected_lp).sum()
        torch.testing.assert_close(entropy[0, 0], expected_entropy)
        lp.retain_grad()
        (lp * micro["response_mask"]).sum().backward()
        self.assertTrue(torch.equal(lp.grad[0, 2:5], torch.zeros(3)))
        self.assertTrue(torch.isfinite(model.weight.grad))
        self.assertNotEqual(float(model.weight.grad), 0.0)

    def test_entropy_disabled_uses_same_two_forwards(self):
        (entropy, _), calls, _, _ = self.run_forward(entropy=False)
        self.assertIsNone(entropy)
        self.assertEqual(len(calls), 2)

    def test_actor_rejects_changed_loss_mask(self):
        with self.assertRaisesRegex(ValueError, "response mask"):
            self.run_forward(wrong_mask=True)


if __name__ == "__main__":
    unittest.main()
