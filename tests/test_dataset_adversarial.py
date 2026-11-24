"""Adversarial synthetic manifest checks; no model, API, pixels, or optimizer.

These cases exercise readiness/transaction boundaries only. They are not the
required real-dataset integration or a replacement for its semantic inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from api_pipeline.working_dataset import (
    DatasetIntegrationError,
    audit_working_dataset,
    integrate_dataset,
    record_blocker,
)


class DatasetAdversarialTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "immutable source"
        self.source.mkdir()
        self.working = self.root / "current dataset"
        self.expected = {"train": 2, "val": 1, "test": 1}
        self.rows = []
        for index, split in enumerate(("train", "train", "val", "test")):
            local = self.source / f"synthetic-local-{index}.jpg"
            remote = self.source / f"synthetic-remote-{index}.jpg"
            local.write_bytes(b"synthetic manifest-only local " + bytes([index]))
            remote.write_bytes(b"synthetic manifest-only remote " + bytes([index]))
            self.rows.append(
                {
                    "episode_id": f"synthetic-{index}",
                    "question": "Synthetic question?",
                    "local_image": str(local),
                    "collaborators": [
                        {"id": "remote", "description": "Synthetic coverage.", "image": str(remote)}
                    ],
                    "options": {"A": "First", "B": "Second"},
                    "answer": "A",
                    "source_group": f"synthetic-group-{index}",
                    "split": split,
                    "annotations": {"needs_collaboration": index % 2},
                }
            )
        self.manifest = self.source / "episodes.jsonl"
        self.save()

    def save(self):
        self.manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )

    def integrate(self):
        return integrate_dataset(self.source, self.working, expected_counts=self.expected)

    def test_automatic_discovery_rejects_manifest_outside_immutable_source(self):
        outside = self.root / "outside-episodes.jsonl"
        outside.write_text(self.manifest.read_text(), encoding="utf-8")
        self.manifest.unlink()
        self.manifest.symlink_to(outside)
        with self.assertRaisesRegex(DatasetIntegrationError, "source|symlink|manifest"):
            self.integrate()
        self.assertFalse((self.working / "integration-receipt.json").exists())

    def test_failed_reprepare_cannot_leave_old_receipt_ready(self):
        self.integrate()
        self.rows[0]["question"] = "Changed synthetic source question?"
        self.save()
        try:
            self.integrate()
        except DatasetIntegrationError as error:
            record_blocker(self.source, self.working, error)
        else:
            self.fail("changed source records unexpectedly reused")
        with self.assertRaisesRegex(DatasetIntegrationError, "block|stale|source|prepar"):
            audit_working_dataset(self.working, expected_counts=self.expected)

    def test_cleanup_error_cannot_publish_a_success_receipt(self):
        self.working.mkdir()
        blocker = self.working / "integration-blocked.json"
        blocker.write_text("{", encoding="utf-8")
        try:
            result = self.integrate()
        except (DatasetIntegrationError, ValueError):
            self.assertFalse(
                (self.working / "integration-receipt.json").exists(),
                "failed cleanup published a misleading PASS marker",
            )
        else:
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(
                blocker.exists(), "successful integration retained stale failure status"
            )

    def test_explicit_source_revalidation_can_restore_owned_blocked_working_copy(self):
        self.integrate()
        record_blocker(
            self.source,
            self.working,
            DatasetIntegrationError("synthetic later preparation failure"),
        )
        with self.assertRaisesRegex(DatasetIntegrationError, "blocked"):
            audit_working_dataset(self.working, expected_counts=self.expected)
        result = self.integrate()
        self.assertTrue(result["reused"])
        self.assertFalse((self.working / "integration-blocked.json").exists())
        self.assertEqual(
            audit_working_dataset(
                self.working, expected_counts=self.expected, expected_source=self.source
            )["status"],
            "PASS",
        )

    def test_audit_binds_the_requested_immutable_source(self):
        self.integrate()
        with self.assertRaisesRegex(DatasetIntegrationError, "different immutable source"):
            audit_working_dataset(
                self.working,
                expected_counts=self.expected,
                expected_source=self.root / "another source",
            )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DatasetAdversarialTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    destination = (
        Path(__file__).resolve().parents[1]
        / "runs/phase1-local-checks/dataset-adversarial-tests.json"
    )
    record = {
        "status": "PASS" if result.wasSuccessful() else "FAIL",
        "scope": "synthetic metadata transaction boundaries only",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "failure_tests": [case.id() for case, _ in result.failures],
        "model_calls": 0,
        "API_calls": 0,
        "optimizer_steps": 0,
        "real_dataset_integrated": False,
        "source_hashes_computed": False,
    }
    if destination.is_file():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous.get("status") == "FAIL":
            record["initial_execution"] = previous
        elif "initial_execution" in previous:
            record["initial_execution"] = previous["initial_execution"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(not result.wasSuccessful())
