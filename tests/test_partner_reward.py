"""Reward routing regressions for labeled and unlabeled TRAIN episodes."""

from types import SimpleNamespace
import unittest

from api_pipeline.multi_rollout import _build_reward
from api_pipeline.live_training import gdpo_group_components
from coview_verl.advantages import channels_from_reward
from collab_vlm.research_plan import collaboration_labels
from collab_vlm.research_plan.protocol import RewardWeights


def labeled_episode(annotations, ids=("UAV1", "UAV2")):
    return SimpleNamespace(
        episode_id="example",
        annotations=annotations,
        collaborators=[SimpleNamespace(id=id_) for id_ in ids],
    )


def reward_for(
    partner,
    original,
    control,
    *,
    official="UAV2",
    answer="C",
    measured=True,
    needs=True,
    metric="signed_linear",
    violation_count=0,
    beta=0.5,
):
    controls = control if isinstance(control, tuple) else (control,) * 3
    probabilities = (
        {
            name: {"C": score, "D": 1 - score}
            for name, score in (
                ("original", original),
                ("local", controls[0]),
                ("same", controls[1]),
                ("cross", controls[2]),
            )
        }
        if measured
        else {}
    )
    return _build_reward(
        accuracy_only=False,
        selected=answer,
        target="C",
        probabilities=probabilities,
        parsed={
            "no_collaboration": partner == "NONE",
            "budget": "0" if partner == "NONE" else "1/4",
            "collaborator": partner,
        },
        official_partner=official,
        valid_controls=measured,
        violation_count=violation_count,
        weights=RewardWeights(collaboration=beta),
        needs_collaboration=needs,
        retrieval={"remote_cells": 0 if partner == "NONE" else 64},
        limits=SimpleNamespace(contrast_metric=metric),
        answer_reading={"strict_format_valid": True},
        status="computed" if measured else "unmeasured_answer_prefix_or_label_score",
    )


class PartnerRewardTests(unittest.TestCase):
    def test_unmeasured_wrong_partner_cannot_gain_planner_credit(self):
        import torch
        from coview_verl.advantages import _route_stage_advantages

        for answer in ("D", None):
            for pick, official, expected_match in (
                ("UAV1", "UAV2", False),
                ("UAV2", "UAV2", True),
                ("UAV1", None, None),
                ("NONE", "UAV2", None),
            ):
                with self.subTest(answer=answer, pick=pick, official=official):
                    reward = reward_for(
                        pick,
                        0.3,
                        0.7,
                        official=official,
                        answer=answer,
                        measured=pick == "NONE",
                    )
                    self.assertIs(reward.get("partner_matches"), expected_match)
                    self.assertEqual(reward["collaboration_reward"], 0)
                    self.assertIsNone(reward["Jswap"])
                    # A negative group mean can raise a zero-C row above task-only credit.
                    full = torch.tensor([[-0.10, -0.10]])
                    task = torch.tensor([[-0.125, -0.125]])
                    stages = _route_stage_advantages(full, task, [(1, 0, 1)], [reward], [False])
                    expected_plan = task[0, 0] if expected_match is False else full[0, 0]
                    self.assertEqual(stages[0, 0], expected_plan)
                    self.assertEqual(stages[0, 1], task[0, 1])

    def test_require_explicit_unambiguous_label(self):
        unique = collaboration_labels.unique_official_partner
        self.assertEqual(unique(labeled_episode({"official_partner": "UAV2"})), "UAV2")
        source_labels = [{"id": "UAV1", "is_official": False}, {"id": "UAV2", "is_official": True}]
        self.assertEqual(
            unique(
                labeled_episode({"official_partner": "UAV2", "candidate_labels": source_labels})
            ),
            "UAV2",
        )
        self.assertIsNone(unique(labeled_episode({}, ("UAV1",))))
        self.assertIsNone(unique(labeled_episode({"official_partner": ["UAV1", "UAV2"]})))
        self.assertIsNone(unique(labeled_episode({"official_partner": "UAV3"})))
        self.assertIsNone(
            unique(labeled_episode({"official_partner": "UAV1", "candidate_labels": source_labels}))
        )
        self.assertIsNone(
            unique(
                labeled_episode(
                    {
                        "official_partner": "UAV2",
                        "candidate_labels": [
                            {**entry, "is_official": True} for entry in source_labels
                        ],
                    }
                )
            )
        )

    def test_positive_credit_only_for_matching_or_unlabeled_rows(self):
        for metric in ("signed_linear", "signed_linear_mean", "linear"):
            for partner, official, expected, matches in (
                ("UAV1", "UAV2", 0, False),
                ("UAV2", "UAV2", 0.3, True),
                ("UAV1", None, 0.3, None),
            ):
                with self.subTest(metric=metric, partner=partner, official=official):
                    r = reward_for(
                        partner, 0.8, 0.2, official=official, metric=metric, violation_count=1
                    )
                    self.assertEqual(r["partner_matches"], matches)
                    self.assertAlmostEqual(r["Jswap"], 0.6)
                    self.assertAlmostEqual(r["answer_reward"], 1)
                    self.assertAlmostEqual(r["format_penalty"], 0.1)
                    self.assertAlmostEqual(r["communication_penalty"], 0.0125)
                    self.assertAlmostEqual(r["collaboration_reward"], expected)
                    self.assertAlmostEqual(r["reward"], 0.8875 + expected)
                    if metric.startswith("signed"):
                        self.assertAlmostEqual(channels_from_reward(r)[1], expected / 0.5)

    def test_negative_evidence_retains_its_penalty_and_missing_stays_missing(self):
        r = reward_for("UAV1", 0.2, 0.8)
        self.assertAlmostEqual(r["Jswap"], -0.6)
        self.assertAlmostEqual(channels_from_reward(r)[1], -0.6)
        self.assertAlmostEqual(r["reward"], 0.9875 - 0.3)
        self.assertIsNone(reward_for("UAV1", 0.8, 0.2, measured=False))
        wrong = reward_for("UAV1", 0.8, 0.2, measured=False, answer="D")
        self.assertIsNone(wrong["Jswap"])
        self.assertEqual(wrong["collaboration_reward"], 0)
        none = reward_for("NONE", 0.8, 0.2)
        self.assertIsNone(none["Jswap"])
        self.assertEqual(none["reward"], 1)
        no_need = reward_for("UAV1", 0.8, 0.2, needs=False)
        self.assertAlmostEqual(no_need["Jswap"], 0.6)
        self.assertEqual(no_need["collaboration_reward"], 0)

    def test_binding_max_vs_mean_and_zero_weight(self):
        # Opposite signs under the two metrics make use of the wrong control visible.
        for metric, expected_j in (
            ("signed_linear", -0.3),
            ("signed_linear_max", -0.3),
            ("signed_linear_mean", 0.2),
            ("signed_linear_min", 0.5),
        ):
            for beta in (0.0, 0.5):
                for partner in ("UAV1", "UAV2"):
                    with self.subTest(metric=metric, beta=beta, partner=partner):
                        r = reward_for(partner, 0.6, (0.9, 0.2, 0.1), beta=beta, metric=metric)
                        expected_c = min(0.0, expected_j) if partner == "UAV1" else expected_j
                        self.assertAlmostEqual(r["Jswap"], expected_j)
                        contrast = r["collaboration_contrast"]
                        self.assertAlmostEqual(contrast["linear_difference"], expected_j)
                        if metric == "signed_linear_mean":
                            self.assertIsNone(contrast["binding_condition"])
                        self.assertAlmostEqual(channels_from_reward(r)[1], expected_c)
                        self.assertAlmostEqual(r["collaboration_reward"], beta * expected_c)
                        self.assertAlmostEqual(r["total"], 0.9875 + beta * expected_c)

    def test_rollout_group_and_reward_manager_receive_identical_channel(self):
        rewards = [
            reward_for("UAV1", 0.8, 0.2),
            reward_for("UAV2", 0.8, 0.2),
            reward_for("UAV1", 0.2, 0.8),
            reward_for("UAV1", 0.8, 0.2, answer="D"),
        ]
        group = [
            SimpleNamespace(episode_id="example", reward=r["reward"], extra={"reward": r})
            for r in rewards
        ]
        channels = gdpo_group_components(group)["collaboration_channel"]
        for actual, recorded, r in zip(channels, [0, 0.6, -0.6, 0], rewards):
            self.assertAlmostEqual(actual, recorded)
            self.assertEqual(actual, channels_from_reward(r)[1])
