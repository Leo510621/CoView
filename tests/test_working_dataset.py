"""Synthetic manifest-only tests; no model, API, optimizer, or real-data claims."""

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


class WorkingDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "immutable source"
        self.source.mkdir()
        self.working = self.root / "current dataset"
        self.expected = {"train": 2, "val": 1, "test": 1}
        self.rows = []
        for index, split in enumerate(("train", "train", "val", "test")):
            local, remote = f"local-{index}.jpg", f"remote-{index}.jpg"
            # Bytes are synthetic placeholders: this suite only checks metadata.
            (self.source / local).write_bytes(b"synthetic local bytes" + bytes([index]))
            (self.source / remote).write_bytes(b"synthetic remote bytes" + bytes([index]))
            self.rows.append(
                {
                    "episode_id": f"synthetic-{index}",
                    "question": "Which bay contains the forklift?",
                    "local_image": local,
                    "collaborators": [
                        {"id": "other", "description": "Another loading-bay view.", "image": remote}
                    ],
                    "options": {"A": "Bay one", "B": "Bay two"},
                    "answer": "A",
                    "source_group": f"synthetic-source-{index}",
                    "split": split,
                    "annotations": {"needs_collaboration": index % 2},
                }
            )
        self.save()

    def save(self):
        self.manifest = self.source / "episodes.jsonl"
        self.manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )

    def integrate(self, **kwargs):
        return integrate_dataset(self.source, self.working, expected_counts=self.expected, **kwargs)

    def test_reference_integration_preserves_source_and_text(self):
        original = self.manifest.read_text()
        receipt = self.integrate()
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["counts"], self.expected)
        self.assertEqual(self.manifest.read_text(), original)
        self.assertEqual(receipt["training_episodes_with_legal_metadata_donors"], 2)
        copied = [
            json.loads(line) for line in (self.working / "episodes.jsonl").read_text().splitlines()
        ]
        self.assertEqual(copied[0]["question"], self.rows[0]["question"])
        self.assertEqual(copied[0]["options"], self.rows[0]["options"])
        self.assertEqual(copied[0]["local_image"], str((self.source / "local-0.jpg").resolve()))
        self.assertTrue(self.integrate()["reused"])

    def test_copy_creates_independent_files_and_source_binding(self):
        self.integrate(image_mode="copy")
        mappings = json.loads((self.working / "image-mapping.json").read_text())
        for source, destination in mappings.items():
            self.assertNotEqual(Path(source).stat().st_ino, Path(destination).stat().st_ino)
            self.assertEqual(Path(destination).stat().st_nlink, 1)
            self.assertEqual(Path(source).read_bytes(), Path(destination).read_bytes())
        self.assertEqual(
            audit_working_dataset(self.working, expected_counts=self.expected)["counts"],
            self.expected,
        )

    def test_missing_labels_are_not_invented(self):
        self.rows[0]["annotations"] = {}
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "missing explicit"):
            self.integrate()
        self.assertFalse((self.working / "integration-receipt.json").exists())

    def test_group_and_physical_image_split_leaks_rejected(self):
        self.rows[2]["source_group"] = self.rows[0]["source_group"]
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "source group crosses splits"):
            self.integrate()
        self.rows[2]["source_group"] = "synthetic-source-2"
        self.rows[2]["local_image"] = self.rows[0]["local_image"]
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "physical image file crosses splits"):
            self.integrate()

    def test_validation_data_never_fulfils_training_donor_requirement(self):
        self.rows[1]["source_group"] = self.rows[0]["source_group"]
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "no training-only"):
            self.integrate()

    def test_count_and_local_remote_alias_checks(self):
        with self.assertRaisesRegex(DatasetIntegrationError, "split counts differ"):
            integrate_dataset(self.source, self.working)
        self.rows[0]["collaborators"][0]["image"] = self.rows[0]["local_image"]
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "local and remote"):
            self.integrate()

    def test_working_record_mutation_is_not_hidden_by_receipt(self):
        self.integrate()
        path = self.working / "episodes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["question"] = "A different question?"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(DatasetIntegrationError, "source/mapping receipt"):
            audit_working_dataset(self.working, expected_counts=self.expected)

    def test_unknown_schema_and_nested_working_fail_closed(self):
        self.rows[0]["necessity"] = 1
        self.save()
        with self.assertRaisesRegex(DatasetIntegrationError, "canonical schema"):
            self.integrate()
        with self.assertRaisesRegex(DatasetIntegrationError, "non-nested"):
            integrate_dataset(
                self.source, self.source / "current dataset", expected_counts=self.expected
            )

    def test_missing_source_creates_only_explicit_blocked_record(self):
        absent = self.root / "unavailable immutable source"
        result = record_blocker(absent, self.working, DatasetIntegrationError("source unavailable"))
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse((self.working / "episodes.jsonl").exists())
        self.assertFalse((self.working / "integration-receipt.json").exists())

    def test_success_replaces_an_owned_stale_blocker(self):
        record_blocker(
            self.source, self.working, DatasetIntegrationError("earlier synthetic blocker")
        )
        self.integrate()
        self.assertFalse((self.working / "integration-blocked.json").exists())
        self.assertTrue((self.working / "integration-receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
