"""CPU tests: each training step must read exactly its own schedule visits."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np


@pytest.mark.integration(verl=True, packages=("ray", "omegaconf"))
class TrainCursorTests(unittest.TestCase):
    def trainer(self, step):
        from omegaconf import OmegaConf
        from coview_verl.main import CoViewTrainer

        trainer = object.__new__(CoViewTrainer)
        self.root = Path(tempfile.mkdtemp())
        trainer.config = OmegaConf.create(
            {
                "data": {"train_batch_size": 2},
                "actor_rollout_ref": {"coview": {"output_root": str(self.root)}},
            }
        )
        trainer.global_steps = step
        return trainer

    def batch(self, visits, split="train"):
        rows = [{"split": split, "visit_index": v, "episode_id": f"q{v}"} for v in visits]
        return SimpleNamespace(non_tensor_batch={"extra_info": np.array(rows, dtype=object)})

    def test_step_reads_the_next_contiguous_visits_and_records_them(self):
        self.trainer(3)._check_train_cursor(self.batch([4, 5]))
        event = json.loads((self.root / "trainer-events.jsonl").read_text())
        self.assertEqual(
            (event["event"], event["global_step"], event["first_visit"], event["last_visit"]),
            ("train_batch_cursor", 3, 4, 5),
        )

    def test_a_replayed_or_skipped_batch_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "expected 4..5"):
            self.trainer(3)._check_train_cursor(self.batch([2, 3]))

    def test_validation_batches_are_not_schedule_visits(self):
        self.trainer(3)._check_train_cursor(self.batch([0, 1], split="val"))
        self.assertFalse((self.root / "trainer-events.jsonl").exists())

    def test_training_and_validation_check_disk_before_generation(self):
        from unittest.mock import patch

        trainer = self.trainer(3)
        trainer.config.actor_rollout_ref.coview.deadline_unix = 4_000_000_000
        with patch("coview_verl.storage.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            for split in ("train", "val"):
                with self.subTest(split=split), self.assertRaisesRegex(OSError, "free space"):
                    trainer._get_gen_batch(self.batch([4, 5], split=split))
        event = json.loads((self.root / "disk-space-stop.json").read_text())
        self.assertEqual((event["operation"], event["global_step"]), ("rollout", 3))
        self.assertFalse((self.root / "trainer-events.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
