"""Filesystem-only lifecycle checks; no torch, GPU, API or real checkpoints."""

import json
from pathlib import Path
import tempfile
import unittest

from coview_verl.checkpoint_retention import (
    REQUIRED_FILES,
    RETIRABLE_FILES,
    RETIREMENT_FILE,
    retain_complete_checkpoints,
)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve() / "current-run"
        self.checkpoints = self.root / "checkpoints"
        self.checkpoints.mkdir(parents=True)
        (self.root / "framework.jsonl").touch()
        (self.root / "trainer-events.jsonl").touch()

    def tearDown(self):
        self.temp.cleanup()

    def append(self, filename, row):
        with (self.root / filename).open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def checkpoint(self, step, *, complete=True, optimizer_steps=None):
        folder = self.checkpoints / f"global_step_{step}"
        for name in REQUIRED_FILES:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((str(step) + ":" + name).encode())
        (folder / "actor" / "lightweight-config.json").write_text('{"test": true}')
        if complete:
            self.append(
                "framework.jsonl",
                {
                    "event": "official_checkpoint_saved",
                    "path": str(folder / "actor"),
                    "optimizer_steps": step if optimizer_steps is None else optimizer_steps,
                    "adapter_export_exact": True,
                    "checkpoint_runtime": {
                        "clone_failures": [],
                        "contexts": [{"export_all_tensors_cpu": True}],
                    },
                },
            )
            self.append(
                "trainer-events.jsonl",
                {
                    "event": "official_checkpoint_complete",
                    "global_step": step,
                    "checkpoint": str(folder),
                    "files": list(REQUIRED_FILES) + ["actor/lightweight-config.json"],
                },
            )
        return folder

    def retain(self, current):
        return retain_complete_checkpoints(self.root, self.checkpoints, current)

    def gate(self):
        (self.root / "migration-gate.json").write_text(
            json.dumps(
                {
                    "decision": "pass",
                    "restore_and_generation": {"loaded_optimizer_steps": 1},
                    "updates": [
                        {
                            "optimizer_steps": step,
                            "checkpoint": {
                                "checkpoint": str(self.checkpoints / f"global_step_{step}")
                            },
                        }
                        for step in (1, 2)
                    ],
                }
            )
        )

    def assert_complete(self, folder):
        self.assertTrue(all((folder / name).is_file() for name in REQUIRED_FILES))

    def test_damaged_manifest_cannot_release_older_payloads(self):
        from coview_verl.checkpoint_integrity import seal_checkpoint

        oldest = self.checkpoint(0)
        self.checkpoint(1)
        newest = self.checkpoint(2)
        files, digest = seal_checkpoint(newest)
        self.append(
            "trainer-events.jsonl",
            {
                "event": "official_checkpoint_complete",
                "global_step": 2,
                "checkpoint": str(newest),
                "files": files,
                "sha256sums": digest,
            },
        )
        (newest / "SHA256SUMS").write_text("truncated")
        with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
            self.retain(newest)
        self.assert_complete(oldest)

    def test_rolling_two_across_new_helper_calls_preserves_gate_evidence(self):
        zero = self.checkpoint(0)
        self.retain(zero)
        one = self.checkpoint(1)
        self.retain(one)
        self.assert_complete(zero)
        two = self.checkpoint(2)
        result = self.retain(two)
        self.assertEqual(result["retired"], [str(zero)])
        self.assert_complete(one)
        self.assert_complete(two)
        for name in RETIRABLE_FILES:
            self.assertFalse((zero / name).exists())
        self.assertTrue((zero / "data.pt").exists())
        self.assertTrue((zero / "actor/extra_state_world_size_1_rank_0.pt").exists())
        self.assertTrue((zero / "actor/lightweight-config.json").exists())
        marker = json.loads((zero / RETIREMENT_FILE).read_text())
        self.assertEqual(marker["status"], "retired")
        self.assertFalse(marker["resumable"])
        self.assertEqual(len(marker["inventory"]), len(REQUIRED_FILES) + 1)
        self.gate()
        three = self.checkpoint(3)
        result = self.retain(three)
        self.assertEqual(result["retired"], [str(one)])
        self.assertEqual(set(result["kept_complete"]), {str(two), str(three)})
        four = self.checkpoint(4)
        result = self.retain(four)
        self.assertEqual(result["retired"], [str(two)])
        self.assert_complete(three)
        self.assert_complete(four)

    def test_new_incomplete_checkpoint_never_retires_previous_complete_pair(self):
        zero, one = self.checkpoint(0), self.checkpoint(1)
        two = self.checkpoint(2, complete=False)
        with self.assertRaisesRegex(ValueError, "receipts"):
            self.retain(two)
        self.assert_complete(zero)
        self.assert_complete(one)
        self.assertFalse((zero / RETIREMENT_FILE).exists())

    def test_empty_new_payload_or_failed_export_rejects_before_deletion(self):
        zero, one, two = (self.checkpoint(step) for step in range(3))
        target = two / "actor/optim_world_size_1_rank_0.pt"
        target.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.retain(two)
        target.write_bytes(b"optimizer")
        self.append(
            "framework.jsonl",
            {
                "event": "official_checkpoint_saved",
                "path": str(two / "actor"),
                "optimizer_steps": 2,
                "adapter_export_exact": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "validated"):
            self.retain(two)
        self.assert_complete(zero)
        self.assert_complete(one)

    def test_first_two_updates_cannot_retire_before_live_gate_pass(self):
        one, two, three = (self.checkpoint(step) for step in (1, 2, 3))
        with self.assertRaisesRegex(RuntimeError, "migration gate"):
            self.retain(three)
        self.assert_complete(one)
        self.assert_complete(two)
        self.assert_complete(three)
        self.assertFalse((one / RETIREMENT_FILE).exists())
        self.gate()
        self.assertEqual(self.retain(three)["retired"], [str(one)])

    def test_retirement_requires_a_gate_for_two_checkpoints_of_this_run(self):
        one, two, three = (self.checkpoint(step) for step in (1, 2, 3))
        foreign = self.root.parent / "another-run"
        gate_file = self.root / "migration-gate.json"
        for run, paths in (
            (foreign, [foreign / "checkpoints" / p.name for p in (one, two)]),
            (foreign, [one, two]),
            (self.root, [one, foreign / "checkpoints" / two.name]),
            (self.root, [one, one]),
            (self.root, [two, one]),
            (self.root, [one, three]),
            (self.root, [None, None]),
        ):
            with self.subTest(run=run, paths=paths):
                self.gate()
                gate = json.loads(gate_file.read_text())
                gate["run_roots"] = [str(run)]
                for row, path in zip(gate["updates"], paths):
                    row["checkpoint"] = {"checkpoint": str(path)} if path else {}
                gate_file.write_text(json.dumps(gate))
                with self.assertRaisesRegex(RuntimeError, "migration gate"):
                    self.retain(three)
                self.assert_complete(one)
                self.assertFalse((one / RETIREMENT_FILE).exists())
        self.gate()
        gate = json.loads(gate_file.read_text())
        gate["run_roots"] = [str(self.root)]
        gate_file.write_text(json.dumps(gate))
        self.assertEqual(self.retain(three)["retired"], [str(one)])

    def test_post_gate_skipped_step_with_optimizer_two_retires_normally(self):
        one, two = self.checkpoint(1), self.checkpoint(2)
        self.retain(two)
        self.gate()
        # Step 3 advances the fixed schedule but skips a zero-advantage update.
        three = self.checkpoint(3, optimizer_steps=2)
        gate_file = self.root / "migration-gate.json"
        gate = json.loads(gate_file.read_text())
        gate["updates"][1].update(global_step=2, checkpoint={"checkpoint": str(three)})
        gate_file.write_text(json.dumps(gate))
        with self.assertRaisesRegex(RuntimeError, "migration gate"):
            self.retain(three)
        self.assert_complete(one)
        self.gate()
        self.assertEqual(self.retain(three)["retired"], [str(one)])
        four = self.checkpoint(4, optimizer_steps=3)
        self.assertEqual(self.retain(four)["retired"], [str(two)])
        five = self.checkpoint(5, optimizer_steps=4)
        result = self.retain(five)
        self.assertEqual(result["retired"], [str(three)])
        self.assertEqual(set(result["kept_complete"]), {str(four), str(five)})
        self.assert_complete(four)
        self.assert_complete(five)
        retired = json.loads((three / RETIREMENT_FILE).read_text())
        self.assertEqual(retired["optimizer_steps"], 2)
        self.assertFalse(retired["gate_reviewed_before_retirement"])
        self.assertTrue((three / "data.pt").is_file())

    def test_foreign_parent_checkpoint_and_unlisted_failed_attempt_untouched(self):
        parent = self.root.parent / "run07/checkpoints/global_step_0"
        parent.mkdir(parents=True)
        source = parent / "model.pt"
        source.write_bytes(b"parent-runtime")
        self.append(
            "trainer-events.jsonl",
            {
                "event": "official_checkpoint_complete",
                "global_step": 0,
                "checkpoint": str(parent),
                "files": ["model.pt"],
            },
        )
        failed = self.checkpoint(999, complete=False)
        zero, one, two = (self.checkpoint(step) for step in range(3))
        self.retain(two)
        self.assertEqual(source.read_bytes(), b"parent-runtime")
        self.assert_complete(failed)
        self.assertFalse((failed / RETIREMENT_FILE).exists())
        with self.assertRaisesRegex(ValueError, "outside"):
            self.retain(parent)

    def test_symlink_new_payload_cannot_authorize_deletion(self):
        zero, one, two = (self.checkpoint(step) for step in range(3))
        source = self.root.parent / "do-not-delete.pt"
        source.write_bytes(b"foreign")
        target = two / "actor/model_world_size_1_rank_0.pt"
        target.unlink()
        target.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.retain(two)
        self.assert_complete(zero)
        self.assert_complete(one)
        self.assertEqual(source.read_bytes(), b"foreign")

    def test_interrupted_retirement_finishes_from_durable_plan(self):
        zero, one, two = (self.checkpoint(step) for step in range(3))
        self.retain(two)
        marker = json.loads((zero / RETIREMENT_FILE).read_text())
        marker["status"] = "retiring"
        (zero / RETIREMENT_FILE).write_text(json.dumps(marker))
        # Represent interruption after the first payload was removed.
        for name in RETIRABLE_FILES[1:]:
            (zero / name).write_bytes(b"remaining-old-payload")
        result = self.retain(two)
        self.assertEqual(result["retired"], [str(zero)])
        self.assertFalse(any((zero / name).exists() for name in RETIRABLE_FILES))
        self.assert_complete(one)
        self.assert_complete(two)


if __name__ == "__main__":
    unittest.main()
