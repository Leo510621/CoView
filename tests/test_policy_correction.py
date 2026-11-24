"""Pure arithmetic checks: no model, API, backward or optimizer construction."""

import math
import unittest

from api_pipeline.policy_correction import trajectory_importance


class PolicyCorrectionTests(unittest.TestCase):
    def test_identity(self):
        row = trajectory_importance([-0.2, 0, -0.7], [-0.2, 0, -0.7], [1, 0, 1])
        self.assertEqual(row["importance_weight"], 1.0)
        self.assertEqual(row["action_tokens"], 2)

    def test_joint_ratio_excludes_tool(self):
        row = trajectory_importance([-0.2, 0, -0.7], [-0.4, 0, -0.8], [1, 0, 1])
        self.assertAlmostEqual(row["log_importance_weight"], 0.3)
        self.assertAlmostEqual(row["importance_weight"], math.exp(0.3))
        self.assertFalse(row["engine_probability_equality_claimed"])

    def test_unavailable_or_context_probabilities_rejected(self):
        for args in (
            ([], [], []),
            ([-1], [-1], [0]),
            ([-1, -1], [-1, 0], [1, 0]),
            ([-1], [float("nan")], [1]),
        ):
            with self.assertRaises(ValueError):
                trajectory_importance(*args)

    def test_overflow_is_not_clipped_or_silently_accepted(self):
        with self.assertRaises(ValueError):
            trajectory_importance([-1], [-1000], [1])


if __name__ == "__main__":
    unittest.main()
