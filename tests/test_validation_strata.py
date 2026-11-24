"""Integration checks for each validation pass's split and appended curve."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pytest


def question(episode, needs, partner=None, menu=("UAV1", "UAV2")):
    return {
        "episode_id": episode,
        "annotations": {"needs_collaboration": needs, "official_partner": partner},
        "collaborators": [{"id": view} for view in menu],
    }


def outcome(episode, right, pick="NONE", valid=True):
    return {
        "episode_id": episode,
        "extra": {
            "answer_valid": True,
            "target": "A",
            "selected_answer": "A" if right else "B",
            "contract_valid": valid,
            "contract": {"collaborator": pick},
        },
    }


MANIFEST = [
    question("l1", False),
    question("l2", 0),
    question("c1", True, "UAV2"),
    question("c2", 1, "UAV3", ("UAV1", "UAV2", "UAV3", "UAV4")),
    question("c3", True, "UAV1"),
    question("c4", True, "UAV2"),
]
ROWS = [
    outcome("l1", True),
    outcome("l2", False),
    outcome("c1", True, "UAV2"),
    outcome("c2", False, "UAV1"),
    outcome("c3", True, "NONE"),
    outcome("c4", False, "UAV2", valid=False),
]


@pytest.mark.integration(verl=True, packages=("ray", "omegaconf"))
class ValidationStrataTests(unittest.TestCase):
    def setUp(self):
        from omegaconf import OmegaConf
        from coview_verl.main import CoViewTrainer

        self.trainer_class = CoViewTrainer
        self.root = Path(tempfile.mkdtemp())
        self.trainer = object.__new__(CoViewTrainer)
        self.trainer.config = OmegaConf.create(
            {
                "data": {"val_files": ["val.jsonl"]},
                "actor_rollout_ref": {"coview": {"output_root": str(self.root)}},
            }
        )
        self.trainer.val_dataset = MANIFEST

    def validate(self, step):
        def upstream(trainer):
            attempt = self.root / "rollouts" / f"validation-{step}"
            attempt.mkdir(parents=True)
            (attempt / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
            return {}

        self.trainer.global_steps = step
        with (
            mock.patch.object(self.trainer_class.__mro__[1], "_validate", upstream),
            mock.patch("coview_verl.data.read_canonical_manifest", lambda path: MANIFEST),
        ):
            self.trainer._validate()

    def test_pass_split_and_collaborator_picks(self):
        self.validate(40)
        strata = json.loads((self.root / "validation-stratified-pass.json").read_text())
        logged = json.loads((self.root / "validation-metrics.json").read_text())
        self.assertEqual((strata["correct"], strata["cases"]), (logged["correct"], 6))
        self.assertEqual(strata["local"], {"n": 2, "correct": 1, "accuracy": 0.5})
        collab = strata["collaboration"]
        self.assertEqual((collab["n"], collab["correct"]), (4, 2))
        self.assertEqual(
            (collab["picked_a_collaborator"], collab["picked_none"], collab["invalid_contract"]),
            (2, 1, 1),
        )
        self.assertEqual(
            (collab["picked_official_partner"], collab["picked_official_partner_rate_given_pick"]),
            (1, 0.5),
        )
        self.assertAlmostEqual(
            collab["partner_chance_uniform_menu_given_pick"], (1 / 2 + 1 / 4) / 2
        )
        sentinel = logged["collaborator_sentinel"]["metrics"]
        for key in (
            "example_collaborator_rate",
            "example_collaborator_label_base_rate",
            "example_collaborator_menu_base_rate",
        ):
            self.assertAlmostEqual(collab[key], sentinel[key])
        self.assertEqual(collab["picked_a_collaborator"], sentinel["picked_a_collaborator"])

    def test_every_pass_appends_one_curve_line(self):
        self.validate(40)
        self.validate(80)
        curve = [
            json.loads(line)
            for line in (self.root / "validation-curve.jsonl").read_text().splitlines()
        ]
        self.assertEqual([entry["global_step"] for entry in curve], [40, 80])
        self.assertEqual(
            json.loads((self.root / "validation-stratified-pass.json").read_text())["global_step"],
            80,
        )


if __name__ == "__main__":
    unittest.main()
