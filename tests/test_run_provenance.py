"""CPU tests: launch snapshots, the resume protocol guard and receipt-based resume."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coview_verl.provenance import sha256_json, write_launch_snapshot

try:
    import omegaconf
except ImportError:
    omegaconf = None


class LaunchSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        bundle = self.root / "bundle"
        bundle.mkdir()
        self.schedule = ["q1", "q2", "q2", "q1"]
        (bundle / "train-schedule.json").write_text(json.dumps(self.schedule))
        (bundle / "schedule-report.json").write_text(
            json.dumps({"seed": 20261101, "valid": True, "passes_by_level": {"0": 2}})
        )
        for name in ("train.jsonl", "val.jsonl"):
            (bundle / name).write_text(name + "\n")
        self.run = self.root / "run"
        self.run.mkdir()
        self.method = {
            "seed": 7,
            "training": {"train_schedule": self.schedule},
            "selector_api": {"temperature": 0.0},
        }
        (self.run / "method-config.json").write_text(json.dumps(self.method))
        self.yaml = self.run / "verl-config.yaml"
        self.yaml.write_text("resolved: true\n")
        self.config = {
            "data": {
                "coview_train_schedule": str(bundle / "train-schedule.json"),
                "train_batch_size": 2,
                "train_files": [str(bundle / "train.jsonl")],
                "val_files": [str(bundle / "val.jsonl")],
                "seed": 7,
                "shuffle": False,
            },
            "trainer": {
                "total_training_steps": 2,
                "resume_mode": "disable",
                "resume_from_path": None,
                "test_freq": 40,
            },
            "actor_rollout_ref": {
                "coview": {
                    "output_root": str(self.run),
                    "config_path": str(self.run / "method-config.json"),
                },
                "actor": {"optim": {"lr": 1e-6, "total_training_steps": 2}},
                "rollout": {"n": 8, "temperature": 1.0, "val_kwargs": {"do_sample": False}},
            },
        }

    def launch(self, config):
        return write_launch_snapshot(config, self.yaml, source=self.root)

    def test_wheel_layout_refuses_unrelated_source_identity_before_writing(self):
        from unittest.mock import patch

        installed = self.root / "venv/lib/python3.11/site-packages/coview_verl/provenance.py"
        with patch("coview_verl.provenance.__file__", str(installed)):
            with self.assertRaisesRegex(RuntimeError, "editable"):
                write_launch_snapshot(self.config, self.yaml)
        self.assertFalse((self.run / "provenance").exists())

    def test_snapshot_records_seeds_schedule_hash_and_copies(self):
        manifest = self.launch(self.config)
        folder = Path(manifest["snapshot"])
        self.assertTrue((folder / "verl-config.yaml").is_file())
        self.assertEqual(json.loads((folder / "method-config.json").read_text()), self.method)
        self.assertEqual(manifest["schedule"]["visits_sha256"], sha256_json(self.schedule))
        self.assertEqual((manifest["schedule"]["visits"], manifest["schedule"]["steps"]), (4, 2))
        self.assertEqual(manifest["seeds"]["schedule_builder_seed"], 20261101)
        self.assertEqual(
            (manifest["seeds"]["method_seed"], manifest["seeds"]["data_shuffle"]), (7, False)
        )
        self.assertEqual(len((self.run / "provenance.jsonl").read_text().splitlines()), 1)

    def test_resume_may_change_only_stage_fields(self):
        self.launch(self.config)
        resumed = deepcopy(self.config)
        resumed["trainer"].update(resume_mode="resume_path", resume_from_path="x/global_step_1")
        resumed["actor_rollout_ref"]["coview"]["driver_pid"] = 123
        self.launch(resumed)
        self.assertEqual(len((self.run / "provenance.jsonl").read_text().splitlines()), 2)
        changed = deepcopy(self.config)
        changed["actor_rollout_ref"]["actor"]["optim"]["lr"] = 2e-6
        with self.assertRaisesRegex(ValueError, "training_protocol"):
            self.launch(changed)

    def test_resume_may_change_the_declared_runtime_knob_only(self):
        self.config["actor_rollout_ref"]["rollout"]["engine_kwargs"] = {
            "vllm": {"generation_config": "vllm"}
        }
        self.launch(self.config)
        resumed = deepcopy(self.config)
        resumed["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"][
            "mm_processor_cache_gb"
        ] = 0
        manifest = self.launch(resumed)
        self.assertEqual(
            manifest["runtime"],
            {"actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb": 0},
        )
        changed = deepcopy(resumed)
        changed["actor_rollout_ref"]["rollout"]["enable_prefix_caching"] = False
        with self.assertRaisesRegex(ValueError, "training_protocol"):
            self.launch(changed)

    def test_changed_schedule_is_refused(self):
        self.launch(self.config)
        other = ["q2", "q1", "q1", "q2"]
        Path(self.config["data"]["coview_train_schedule"]).write_text(json.dumps(other))
        self.method["training"]["train_schedule"] = other
        (self.run / "method-config.json").write_text(json.dumps(self.method))
        with self.assertRaisesRegex(ValueError, "method_config|schedule"):
            self.launch(self.config)

    def test_method_and_bundle_schedules_must_agree(self):
        self.method["training"]["train_schedule"] = ["q1", "q1", "q2", "q2"]
        (self.run / "method-config.json").write_text(json.dumps(self.method))
        with self.assertRaisesRegex(ValueError, "differs from the data bundle"):
            self.launch(self.config)


@unittest.skipIf(omegaconf is None, "needs omegaconf")
class ResumeStageTests(unittest.TestCase):
    def test_latest_complete_checkpoint_by_receipt(self):
        from omegaconf import OmegaConf
        from coview_verl.resume import resume_stage

        root = Path(tempfile.mkdtemp()).resolve()
        OmegaConf.save(
            OmegaConf.create(
                {
                    "trainer": {
                        "total_training_steps": 5,
                        "resume_mode": "disable",
                        "resume_from_path": None,
                    },
                    "actor_rollout_ref": {"coview": {"output_root": str(root)}},
                }
            ),
            root / "verl-config.yaml",
        )
        events = []
        for step in (1, 2, 3):
            folder = root / "checkpoints" / f"global_step_{step}"
            for name in (
                "data.pt",
                "actor/model_world_size_1_rank_0.pt",
                "actor/optim_world_size_1_rank_0.pt",
                "actor/extra_state_world_size_1_rank_0.pt",
            ):
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(b"x")
            if step < 3:  # step 3's save was interrupted: files exist, no receipt
                events.append(
                    {
                        "event": "official_checkpoint_complete",
                        "global_step": step,
                        "checkpoint": str(folder),
                    }
                )
        (root / "trainer-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        stage = resume_stage(root)
        self.assertEqual((stage["global_step"], stage["next_step"]), (2, 3))
        config = OmegaConf.load(stage["config"])
        self.assertEqual(config.trainer.resume_mode, "resume_path")
        self.assertEqual(
            config.trainer.resume_from_path, str(root / "checkpoints" / "global_step_2")
        )


if __name__ == "__main__":
    unittest.main()
