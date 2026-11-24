"""CPU checks that every run reaches the fused anchor with the trainer's IS config.

Regression (2026-11-11): after the anchor modes were removed, config.py still
emitted old_log_prob_anchor='official' and the trainer only installed the per-row
IS correction for non-official anchors, so the worker would have refused the
first update after a full rollout.
"""

import json

import pytest
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coview_verl.config import build_options


SOURCE = Path(__file__).resolve().parents[1]
METHOD = SOURCE / "tests" / "fixtures" / "method.json"


def built_options():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        return build_options(
            json.loads(METHOD.read_text()), root / "data", root / "run", deadline_unix=2000000000
        )


def emitted_correction(options):
    prefix = "algorithm.rollout_correction."
    return {key[len(prefix) :]: value for key, value in options.items() if key.startswith(prefix)}


class EmittedConfigTests(unittest.TestCase):
    def test_coview_options_no_longer_name_an_anchor_mode(self):
        self.assertNotIn("old_log_prob_anchor", built_options()["actor_rollout_ref.coview"])


@pytest.mark.integration(verl=True, packages=("ray", "omegaconf"))
class TrainerCorrectionTests(unittest.TestCase):
    def config(self, coview_extra=None, correction=None):
        from omegaconf import OmegaConf

        options = built_options()
        coview = {
            k: v
            for k, v in options["actor_rollout_ref.coview"].items()
            if k in ("output_root", "test_manifest")
        }
        coview.update(coview_extra or {})
        return OmegaConf.create(
            {
                "trainer": {"max_actor_ckpt_to_keep": 1, "remove_previous_ckpt_in_save": True},
                "actor_rollout_ref": {"coview": coview},
                "algorithm": {
                    "rollout_correction": emitted_correction(options)
                    if correction is None
                    else correction
                },
            }
        )

    def trainer(self, config):
        from coview_verl.main import CoViewTrainer
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        def upstream_init(self, *args, **kwargs):
            self.config, self.val_reward_fn = config, object()

        with patch.object(RayPPOTrainer, "__init__", upstream_init):
            return CoViewTrainer()

    def test_builder_correction_is_installed_for_the_worker_without_any_anchor_key(self):
        config = self.config()
        trainer = self.trainer(config)
        installed = trainer.config.actor_rollout_ref.coview.rollout_correction
        self.assertEqual(dict(installed), emitted_correction(built_options()))
        self.assertEqual(installed.rollout_is, "sequence")

    def test_removed_anchor_modes_are_refused(self):
        for mode in ("official", "verify"):
            with self.assertRaisesRegex(ValueError, "was removed"):
                self.trainer(self.config({"old_log_prob_anchor": mode}))
        self.trainer(self.config({"old_log_prob_anchor": "fused"}))

    def test_batch_level_or_bypass_corrections_are_refused(self):
        base = emitted_correction(built_options())
        for change in (
            {"bypass_mode": True},
            {"rollout_is": None},
            {"rollout_rs": "token"},
            {"rollout_token_veto_threshold": 1e-4},
            {"rollout_is_batch_normalize": True},
        ):
            with self.assertRaisesRegex(ValueError, "per-row IS correction"):
                self.trainer(self.config(correction={**base, **change}))


if __name__ == "__main__":
    unittest.main()
