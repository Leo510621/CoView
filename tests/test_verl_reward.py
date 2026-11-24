"""Measured-reward transport tests; no model, network, API or GPU calls."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from coview_verl.advantages import channels_from_reward
from coview_verl.reward import validate_reward_rows, validate_evaluation_rows, build_reward_result

try:
    import torch
except ImportError:
    torch = None


def measured_reward(*, correct=True, n=True, j=0.12, none=False, fmt=0.0):
    task = float(correct) - fmt - (0 if none else 0.00625)
    collaboration = 0.0 if none or not (n and correct) else j
    return {
        "reward": task + 2 * collaboration,
        "total": task + 2 * collaboration,
        "answer_reward": float(correct),
        "format_penalty": fmt,
        "communication_penalty": 0 if none else 0.00625,
        "collaboration_reward": 2 * collaboration,
        "answer_correct": correct,
        "needs_collaboration": n,
        "no_collaboration": none,
        "Jswap": j,
        "contrast_metric": "signed_linear",
        "weights": {"collaboration": 2},
        "reward_defined": True,
    }


def metadata():
    rewards = [
        measured_reward(),
        measured_reward(j=-0.08),
        measured_reward(none=True, j=None),
        measured_reward(correct=False, j=None, fmt=0.1),
    ]
    channels = [channels_from_reward(row) for row in rewards]
    return {
        "coview_reward": rewards,
        "coview_trajectory_id": ["a", "b", "c", "d"],
        "coview_task_channel": [r[0] for r in channels],
        "coview_collaboration_channel": [r[1] for r in channels],
        "coview_collaboration_status": [r[2] for r in channels],
        "coview_contract_valid": [True, True, True, False],
        "coview_answer_valid": [True, True, True, None],
    }


def evaluation_metadata():
    states = [
        (True, True, "B", "B", True),
        (True, True, "A", "B", False),
        (False, False, None, "B", False),
        (True, False, None, "B", False),
    ]
    return {
        "coview_trajectory_id": ["a", "b", "c", "d"],
        "coview_training_eligible": [False] * 4,
        # accuracy_only currently retains a legacy invalid-contract penalty
        # in one raw record; the validation metric must NOT use that penalty.
        "coview_reward": [
            {"reward": None, "Jswap": None},
            {"reward": None, "Jswap": None},
            {"reward": -0.1, "Jswap": None},
            {"reward": None, "Jswap": None},
        ],
        "coview_evaluation": [
            {
                "execution_mode": "accuracy_only_evaluation",
                "operational_status": "complete",
                "contract_valid": cv,
                "answer_valid": av,
                "selected_answer": selected,
                "target_answer": target,
                "answer_correct": correct,
            }
            for cv, av, selected, target, correct in states
        ],
    }


class RewardMetadataTests(unittest.TestCase):
    def test_preserves_positive_negative_none_and_format_rewards(self):
        m = metadata()
        before = deepcopy(m)
        values, info = validate_reward_rows(m, 4)
        self.assertEqual(values, [r["reward"] for r in m["coview_reward"]])
        self.assertEqual(info["coview_collaboration_channel"], [0.12, -0.08, 0, 0])
        self.assertEqual(info["coview_Jswap_record"], ["0.12", "-0.08", "null", "null"])
        self.assertEqual(info["contract_valid"], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(info["coview_answer_valid_record"], ["true", "true", "true", "null"])
        self.assertEqual(before, m)

    def test_missing_active_j_rejects_whole_batch(self):
        m = metadata()
        m["coview_reward"][1]["Jswap"] = None
        with self.assertRaisesRegex(ValueError, "active J"):
            validate_reward_rows(m, 4)
        m = metadata()
        m["coview_reward"][1] = None
        with self.assertRaisesRegex(ValueError, "no measured"):
            validate_reward_rows(m, 4)

    def test_ineligible_and_missing_status_cannot_be_zero_imputed(self):
        m = metadata()
        m["coview_training_eligible"] = [True, False, True, True]
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            validate_reward_rows(m, 4)
        m = metadata()
        m["coview_collaboration_status"][2] = "missing"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_reward_rows(m, 4)

    def test_raw_arithmetic_and_gate_checked_independently(self):
        m = metadata()
        m["coview_reward"][0]["reward"] += 0.1
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            validate_reward_rows(m, 4)
        m = metadata()
        r = m["coview_reward"][0]
        r["collaboration_reward"] += 0.1
        r["reward"] += 0.1
        r["total"] += 0.1
        with self.assertRaisesRegex(ValueError, "weighted"):
            validate_reward_rows(m, 4)

    def test_missing_rows_and_duplicate_logical_ids_rejected(self):
        m = metadata()
        m["coview_trajectory_id"][1] = "a"
        with self.assertRaisesRegex(ValueError, "one row"):
            validate_reward_rows(m, 4)
        m = metadata()
        del m["coview_task_channel"]
        with self.assertRaisesRegex(ValueError, "lacks"):
            validate_reward_rows(m, 4)


class EvaluationMetadataTests(unittest.TestCase):
    def test_accuracy_keeps_model_invalid_denominator_without_training_reward(self):
        data = evaluation_metadata()
        before = deepcopy(data)
        scores, extras = validate_evaluation_rows(data, 4)
        self.assertEqual(scores, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(extras["contract_valid"], [1.0, 1.0, 0.0, 1.0])
        self.assertEqual(extras["coview_Jswap_record"], ["null"] * 4)
        self.assertEqual(extras["coview_metric_kind"], ["accuracy_only_not_training_reward"] * 4)
        self.assertNotIn("coview_collaboration_channel", extras)
        self.assertNotIn("coview_task_channel", extras)
        self.assertNotIn("collaboration_reward", extras)
        self.assertEqual(data, before)

    def test_operational_failure_is_incomplete_not_zero(self):
        data = evaluation_metadata()
        data["coview_evaluation"][1]["operational_status"] = "api_timeout"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_evaluation_rows(data, 4)

    def test_accuracy_is_cross_checked_against_actual_answer(self):
        data = evaluation_metadata()
        data["coview_evaluation"][1]["answer_correct"] = True
        with self.assertRaisesRegex(ValueError, "recorded accuracy"):
            validate_evaluation_rows(data, 4)

    def test_training_and_validation_modes_cannot_be_inferred_from_none_reward(self):
        with self.assertRaisesRegex(ValueError, "lacks"):
            validate_reward_rows(evaluation_metadata(), 4)
        data = evaluation_metadata()
        data["coview_training_eligible"][0] = True
        with self.assertRaisesRegex(ValueError, "training eligible"):
            validate_evaluation_rows(data, 4)


@unittest.skipUnless(torch is not None, "PyTorch not installed in this CPU interpreter")
class RewardTensorTests(unittest.TestCase):
    def data(self):
        return SimpleNamespace(
            batch={
                "responses": torch.zeros((4, 5), dtype=torch.long),
                "response_mask": torch.tensor(
                    [[1, 0, 0, 1, 0], [1, 1, 0, 0, 0], [1, 0, 1, 0, 1], [1, 0, 0, 0, 0]]
                ),
                "rm_scores": torch.full((4, 5), 999.0),
            },
            non_tensor_batch=metadata(),
        )

    def test_last_active_action_not_last_context_or_mask_count(self):
        d = self.data()
        result = build_reward_result(d, return_dict=True)
        expected = torch.zeros((4, 5))
        for i, location in enumerate((3, 1, 4, 0)):
            expected[i, location] = d.non_tensor_batch["coview_reward"][i]["reward"]
        self.assertTrue(torch.equal(result["reward_tensor"], expected))
        self.assertTrue(torch.equal(build_reward_result(d), expected))
        self.assertTrue(torch.equal(d.batch["rm_scores"], torch.full((4, 5), 999.0)))

    def test_zero_action_mask_rejected(self):
        d = self.data()
        d.batch["response_mask"][0].zero_()
        with self.assertRaisesRegex(ValueError, "contain actions"):
            build_reward_result(d)

    def test_validation_tensor_contains_accuracy_and_cannot_leak_into_training(self):
        d = self.data()
        d.non_tensor_batch = evaluation_metadata()
        d.meta_info = {"coview_execution_mode": "accuracy_only_evaluation", "validate": True}
        result = build_reward_result(d, return_dict=True)
        self.assertEqual(result["reward_tensor"].sum(-1).tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertNotIn("coview_task_channel", result["reward_extra_info"])
        d.meta_info = {"validate": True}
        with self.assertRaisesRegex(ValueError, "explicit coview_execution_mode"):
            build_reward_result(d)


if __name__ == "__main__":
    unittest.main()
