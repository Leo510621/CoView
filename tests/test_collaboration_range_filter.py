"""Discard small within-question collaboration contrasts before policy credit."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch

from coview_verl.advantages import make_advantage_bridge, stage_advantage_receipt


def packet(channels, tasks):
    n = len(tasks)
    uids = np.array([f"q{i // 4}" for i in range(n)])
    mask = torch.tensor([[1, 0, 1, 0]] * n)
    tokens = torch.zeros((n, 4))
    tokens[:, 2] = torch.tensor(tasks) + 0.5 * torch.tensor(channels)
    span = SimpleNamespace(extra={"contract_tokens": 1, "tool_tokens": 1, "answer_tokens": 1})
    return SimpleNamespace(
        batch={"response_mask": mask, "token_level_rewards": tokens},
        non_tensor_batch={
            "uid": uids,
            "coview_trajectory_id": [f"row{i}" for i in range(n)],
            "multi_modal_inputs": [{"coview_trajectory": span} for _ in range(n)],
            "coview_task_channel": tasks,
            "coview_reward": [{"partner_matches": None} for _ in range(n)],
            "coview_collaboration_channel": channels,
            "coview_collaboration_status": [
                "known_zero_gate" if x == 0 else "measured_signed_linear" for x in channels
            ],
        },
        meta_info={},
    )


def official_mean(data, *args, **kwargs):
    raw = data.batch["token_level_rewards"].sum(-1)
    groups = data.non_tensor_batch["uid"]
    values = raw.clone()
    for uid in set(groups):
        mask = torch.tensor(groups == uid)
        values[mask] -= raw[mask].mean()
    data.batch["advantages"] = data.batch["returns"] = values[:, None] * data.batch["response_mask"]
    return data


def run(data, estimator="grpo", threshold=0.0125):
    make_advantage_bridge(official_mean)(
        data,
        estimator,
        num_repeat=4,
        norm_adv_by_std_in_grpo=False,
        config={"coview_collaboration_range_floor": threshold},
    )
    return data


class CollaborationFilterTest(unittest.TestCase):
    def test_ignore_small_collab_only_keep_task_and_action_masks(self):
        data = packet(
            [0.008, 0, 0.001, 0, 0.0125, 0, 0, 0], [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        )
        original_rewards = data.batch["token_level_rewards"].clone()
        run(data)
        actual = stage_advantage_receipt(
            data.batch["advantages"],
            data.batch["response_mask"],
            data.non_tensor_batch["multi_modal_inputs"],
        )
        self.assertEqual(actual["planner_advantages"][:4], [0.5, 0.5, -0.5, -0.5])
        self.assertEqual(actual["answer_advantages"], [0.5, 0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0])
        self.assertGreater(actual["planner_advantages"][4], 0)
        self.assertEqual(actual["context_padding_advantage"], 0)
        torch.testing.assert_close(data.batch["token_level_rewards"], original_rewards)
        summary = data.meta_info["coview_advantage_diagnostic"]["collaboration_range_filter"]
        self.assertEqual(
            summary,
            {
                "threshold": 0.0125,
                "groups": [
                    {"uid": "q0", "range": 0.008, "filtered": True},
                    {"uid": "q1", "range": 0.0125, "filtered": False},
                ],
            },
        )
        self.assertFalse(data.meta_info["coview_skip_optimizer_update"])

    def test_only_weak_collab_without_task_variation_skips_batch_zero_disables(self):
        for name in ("grpo", "coview_gdpo"):
            data = packet([-0.005, 0, 0, 0], [1.0] * 4)
            run(data, name)
            self.assertTrue(data.meta_info["coview_skip_optimizer_update"])
            self.assertEqual(torch.count_nonzero(data.batch["advantages"]).item(), 0)
            run(data, name, 0)
            self.assertLess(data.batch["advantages"][0, 0].item(), 0)
            self.assertFalse(data.meta_info["coview_skip_optimizer_update"])

    def test_weak_group_cannot_change_gdpo_scale_of_a_different_question(self):
        tasks = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        c = [0.006, 0, 0, 0, -0.35, 0, 0.1, 0]
        data = run(packet(c, tasks), "coview_gdpo")
        zero = run(packet([0.0, 0, 0, 0] + c[4:], tasks), "coview_gdpo")
        torch.testing.assert_close(data.batch["advantages"], zero.batch["advantages"])
        torch.testing.assert_close(data.batch["advantages"][:4, 0], data.batch["advantages"][:4, 2])
        self.assertFalse(
            torch.allclose(data.batch["advantages"][4:, 0], data.batch["advantages"][4:, 2])
        )
        self.assertEqual(data.non_tensor_batch["coview_collaboration_channel"], c)

    def test_missing_channel_cannot_be_converted_to_a_weak_group(self):
        for name in ("grpo", "coview_gdpo"):
            data = packet([0.001, 0, 0, 0], [1.0] * 4)
            data.non_tensor_batch["coview_collaboration_channel"][0] = None
            with self.assertRaisesRegex(ValueError, "finite|unmeasured"):
                run(data, name)

    def test_invalid_threshold_fails_before_actor_update(self):
        for floor in (-0.001, float("nan"), True):
            with self.assertRaisesRegex(ValueError, "floor"):
                run(packet([0.001, 0, 0, 0], [1.0] * 4), threshold=floor)
