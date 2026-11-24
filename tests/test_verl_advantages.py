"""CPU equivalence tests against the existing CoView reward/advantage helpers."""

import math
from types import SimpleNamespace
import unittest

from api_pipeline.live_training import gdpo_group_components, gdpo_batch_advantages
from coview_verl.advantages import (
    channels_from_reward,
    trajectory_advantages,
    compute_coview_gdpo_advantage,
    make_advantage_bridge,
    ZeroVarianceBatch,
    record_advantage_decision,
)

try:
    import torch
except ImportError:
    torch = None


def reward(correct=True, n=1, j=0.02, *, none=False, format_penalty=0.0, area=0.125):
    bonus = 0.0 if none or not (correct and n) else 2 * j
    return {
        "answer_reward": float(correct),
        "format_penalty": format_penalty,
        "communication_penalty": 0 if none else 0.05 * area,
        "needs_collaboration": n,
        "answer_correct": correct,
        "Jswap": j,
        "no_collaboration": none,
        "contrast_metric": "signed_linear",
        "collaboration_reward": bonus,
    }


class TrajectoryAdvantageTests(unittest.TestCase):
    def sample(self):
        rewards = [
            reward(j=0.12),
            reward(j=-0.00003),
            reward(correct=False, j=None),
            reward(none=True, j=None),
            reward(n=0, j=None),
            reward(n=0, correct=False, j=None),
            reward(n=0, correct=False, j=None, format_penalty=0.1),
            reward(n=0, j=None, area=0.5),
        ]
        channels = [channels_from_reward(r) for r in rewards]
        groups = ["q1"] * 4 + ["q2"] * 4
        return rewards, channels, groups

    def test_matches_existing_live_training_helpers(self):
        rewards, channels, groups = self.sample()
        expected_groups = []
        for begin in (0, 4):
            trajectories = []
            for i in range(begin, begin + 4):
                task, _, _ = channels[i]
                r = rewards[i]
                trajectories.append(
                    SimpleNamespace(
                        episode_id=groups[i],
                        reward=task + r["collaboration_reward"],
                        extra={"reward": r},
                    )
                )
            expected_groups.append(gdpo_group_components(trajectories, collaboration_weight=2))
        expected, original = gdpo_batch_advantages(expected_groups)
        got, diagnostic = trajectory_advantages(
            [c[0] for c in channels], [c[1] for c in channels], groups
        )
        self.assertEqual(got, expected)
        self.assertEqual(
            diagnostic["collaboration_advantage_delta"], original["collaboration_advantage_delta"]
        )
        self.assertTrue(diagnostic["usable_signal"])

    def test_uneven_stage_rows_do_not_change_normalization(self):
        _, channels, groups = self.sample()
        tasks, collaborations = [c[0] for c in channels], [c[1] for c in channels]
        expected, _ = trajectory_advantages(tasks, collaborations, groups)
        # Invalid trajectories can have contract only; others have two turns.
        indices = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 6, 7, 7]
        got, diagnostic = trajectory_advantages(
            [tasks[i] for i in indices],
            [collaborations[i] for i in indices],
            [groups[i] for i in indices],
            trajectory_ids=indices,
            expected_group_size=4,
        )
        self.assertEqual(got, [expected[i] for i in indices])
        self.assertEqual(diagnostic["unique_trajectory_count"], 8)
        with self.assertRaisesRegex(ValueError, "stages"):
            trajectory_advantages([1, 2, 0], [0, 0, 0], ["q"] * 3, trajectory_ids=["a", "a", "b"])

    def test_small_negative_signal_is_floor_bounded(self):
        _, d = trajectory_advantages([1, 1, 1, 1], [-1e-8, 0, 0, 0], ["q"] * 4)
        self.assertTrue(d["groups"][0]["collaboration_statistics"]["floor_active"])
        for actual, expected in zip(
            d["groups"][0]["collaboration_normalized"], [-0.000075, 0.000025, 0.000025, 0.000025]
        ):
            self.assertAlmostEqual(actual, expected, places=15)

    def test_constant_channels_skip_without_artificial_signal(self):
        got, d = trajectory_advantages([0.99375] * 4, [0] * 4, ["q"] * 4)
        self.assertEqual(got, [0] * 4)
        self.assertFalse(d["usable_signal"])

    def test_missing_gate_none_and_incomplete_groups(self):
        self.assertEqual(
            channels_from_reward(reward(none=True, j=None))[1:], (0.0, "not_applicable_no_remote")
        )
        self.assertEqual(
            channels_from_reward(reward(correct=False, j=None))[1:], (0.0, "known_zero_gate")
        )
        with self.assertRaisesRegex(ValueError, "active J"):
            channels_from_reward(reward(j=0) | {"Jswap": None})
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            channels_from_reward(reward(), training_eligible=False)
        with self.assertRaisesRegex(ValueError, "complete"):
            trajectory_advantages([1, 0, 1], [0, 0, 0], ["q1", "q1", "q2"])
        with self.assertRaises(ValueError):
            trajectory_advantages([1, 0], [math.nan, 0], ["q", "q"])

    def test_bridge_delegates_other_official_estimators_unchanged(self):
        received = []
        sentinel = object()

        def official(*args, **kwargs):
            received.append((args, kwargs))
            return sentinel

        self.assertIs(make_advantage_bridge(official)("data", "grpo", num_repeat=4), sentinel)
        self.assertEqual(received[0][0], ("data", "grpo"))
        self.assertEqual(received[0][1]["num_repeat"], 4)

    def test_zero_signal_decision_is_explicit_skip_without_resampling(self):
        data = SimpleNamespace(meta_info={})
        record_advantage_decision(
            data, zero_variance=True, row_count=8, group_ids=["q1"] * 4 + ["q2"] * 4
        )
        self.assertTrue(data.meta_info["coview_skip_optimizer_update"])
        diagnostic = data.meta_info["coview_advantage_diagnostic"]
        self.assertEqual(diagnostic["reason"], "zero_combined_advantage_variance")
        self.assertEqual(diagnostic["trajectory_count"], 8)
        self.assertEqual(diagnostic["question_group_ids"], ["q1", "q2"])
        self.assertFalse(diagnostic["resampling_allowed"])
        self.assertFalse(diagnostic["optimizer_update_allowed"])
        # A later usable batch must clear any stale skip flag.
        record_advantage_decision(data, zero_variance=False, row_count=8, group_ids=["q3"] * 8)
        self.assertFalse(data.meta_info["coview_skip_optimizer_update"])
        self.assertTrue(data.meta_info["coview_advantage_diagnostic"]["optimizer_update_allowed"])

    def test_zero_signal_strict_mode_remains_available_and_logged(self):
        data = SimpleNamespace(meta_info={})
        with self.assertRaisesRegex(ZeroVarianceBatch, "no optimizer update"):
            record_advantage_decision(
                data,
                zero_variance=True,
                row_count=4,
                group_ids=["q"] * 4,
                zero_variance_policy="raise",
            )
        self.assertTrue(data.meta_info["coview_skip_optimizer_update"])
        with self.assertRaisesRegex(ValueError, "coview_zero_variance"):
            record_advantage_decision(
                data,
                zero_variance=False,
                row_count=4,
                group_ids=["q"] * 4,
                zero_variance_policy="resample",
            )


@unittest.skipUnless(torch is not None, "PyTorch not installed in this CPU interpreter")
class TorchAdapterTests(unittest.TestCase):
    def test_token_lengths_and_context_masks_do_not_reweight_credit(self):
        t, c, g = [1, 0, 1, 0], [0.1, 0, -0.1, 0], ["q"] * 4
        expected, _ = trajectory_advantages(t, c, g)
        mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1]])
        a, returns = compute_coview_gdpo_advantage(
            torch.zeros((4, 4)), mask, index=g, task_channel=t, collaboration_channel=c
        )
        self.assertTrue(torch.equal(a, torch.tensor(expected).unsqueeze(-1) * mask))
        self.assertTrue(torch.equal(returns, a))

    def test_precomputed_mapping_not_renormalized(self):
        a, _ = compute_coview_gdpo_advantage(
            torch.zeros((3, 2)),
            torch.tensor([[1, 0], [1, 1], [1, 0]]),
            trajectory_ids=["t1", "t1", "t2"],
            precomputed_advantages={"t1": 0.2, "t2": -0.7},
        )
        self.assertTrue(torch.equal(a, torch.tensor([[0.2, 0], [0.2, 0.2], [-0.7, 0]])))
        with self.assertRaisesRegex(ValueError, "missing"):
            compute_coview_gdpo_advantage(
                torch.zeros((1, 1)),
                torch.ones((1, 1)),
                trajectory_ids=["t2"],
                precomputed_advantages={"t1": 0.2},
            )

    def test_framework_metadata_bridge_rejects_missing_measurements(self):
        data = SimpleNamespace(
            batch={"token_level_rewards": torch.zeros((2, 1)), "response_mask": torch.ones((2, 1))},
            non_tensor_batch={
                "uid": ["q", "q"],
                "coview_task_channel": [1, 0],
                "coview_collaboration_channel": [0, 0],
                "coview_trajectory_id": ["a", "b"],
                "coview_collaboration_status": ["known_zero_gate", "not_applicable_no_remote"],
            },
        )
        bridge = make_advantage_bridge(lambda *a, **k: self.fail("wrong delegation"))
        result = bridge(data, "coview_gdpo", num_repeat=2)
        self.assertAlmostEqual(float(result.batch["advantages"][0, 0]), 1 / math.sqrt(2), places=6)
        data.non_tensor_batch["coview_collaboration_status"][0] = "unmeasured"
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            bridge(data, "coview_gdpo", num_repeat=2)

    def test_zero_signal_batch_returns_zero_and_marks_optimizer_skip(self):
        data = SimpleNamespace(
            batch={"token_level_rewards": torch.zeros((2, 1)), "response_mask": torch.ones((2, 1))},
            non_tensor_batch={
                "uid": ["q", "q"],
                "coview_task_channel": [1, 1],
                "coview_collaboration_channel": [0, 0],
                "coview_trajectory_id": ["a", "b"],
                "coview_collaboration_status": ["known_zero_gate", "known_zero_gate"],
            },
        )
        bridge = make_advantage_bridge(lambda *a, **k: self.fail("wrong delegation"))
        result = bridge(
            data, "coview_gdpo", num_repeat=2, config={"coview_zero_variance": "skip_update"}
        )
        self.assertTrue(torch.equal(result.batch["advantages"], torch.zeros((2, 1))))
        self.assertTrue(result.meta_info["coview_skip_optimizer_update"])
        self.assertFalse(result.meta_info["coview_advantage_diagnostic"]["resampling_allowed"])
        del data.batch["advantages"], data.batch["returns"]
        with self.assertRaisesRegex(ZeroVarianceBatch, "no optimizer update"):
            bridge(data, "coview_gdpo", num_repeat=2, config={"coview_zero_variance": "raise"})
        self.assertNotIn("advantages", data.batch)


if __name__ == "__main__":
    unittest.main()
