"""CPU tests for the few-shot leakage sentinel (UAV1 pick rate on collaboration questions)."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coview_verl.sentinel import collaborator_sentinel


def question(identity, needs, partner=None, menu=("UAV1", "UAV2")):
    annotations = {"needs_collaboration": needs}
    if partner is not None:
        annotations["official_partner"] = partner
    return {
        "episode_id": identity,
        "annotations": annotations,
        "collaborators": [{"id": view} for view in menu],
    }


def rollout(identity, collaborator=None, valid=True):
    extra = {"contract_valid": valid}
    if valid:
        extra["contract"] = {"collaborator": collaborator or "NONE"}
    return {"episode_id": identity, "extra": extra}


class CollaboratorSentinelTests(unittest.TestCase):
    def test_rates_count_only_collaboration_questions(self):
        manifest = [
            question("a", True, "UAV1"),
            question("b", True, "UAV2"),
            question("c", True, "UAV3", menu=("UAV1", "UAV2", "UAV3")),
            question("d", True, "UAV2", menu=("UAV2", "UAV3")),
            question("local", False, menu=()),
        ]
        rows = [
            rollout("a", "UAV1"),
            rollout("b", "UAV1"),
            rollout("c", "UAV1"),
            rollout("d", valid=False),
            rollout("local", "UAV1"),
        ]
        result = collaborator_sentinel(manifest, rows)["metrics"]
        self.assertEqual(result["collaboration_questions"], 4)
        self.assertEqual((result["picked_a_collaborator"], result["invalid_contract"]), (3, 1))
        self.assertEqual(result["example_collaborator_rate"], 1.0)  # 3 of 3 named picks
        self.assertEqual(result["example_collaborator_label_base_rate"], 0.25)
        self.assertAlmostEqual(
            result["example_collaborator_menu_base_rate"], (0.5 + 0.5 + 1 / 3 + 0) / 4
        )
        self.assertEqual(result["example_collaborator_offered_rate"], 0.75)
        self.assertAlmostEqual(result["picked_official_partner_rate"], 1 / 3)
        self.assertEqual(result["example_collaborator_rate_over_label_base"], 4.0)

    def test_none_picks_and_empty_passes_stay_defined(self):
        manifest = [question("a", 1, "UAV2")]
        result = collaborator_sentinel(manifest, [rollout("a")])["metrics"]
        self.assertEqual((result["picked_none"], result["picked_a_collaborator"]), (1, 0))
        self.assertTrue(math.isnan(result["example_collaborator_rate"]))

    def test_rows_outside_the_manifest_are_refused(self):
        with self.assertRaisesRegex(ValueError, "outside the manifest"):
            collaborator_sentinel([question("a", True, "UAV1")], [rollout("z", "UAV1")])


if __name__ == "__main__":
    unittest.main()
