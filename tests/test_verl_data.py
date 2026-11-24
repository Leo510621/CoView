"""CPU tests for frozen data scope and model-facing prompt privacy."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from coview_verl.data import (
    planner_payload,
    prepare_dataset_bundle,
    read_canonical_manifest,
    validate_schedule,
    _SnapshotRows,
)


class CoViewDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.rows = {
            split: [self.row(split, index) for index in range(count)]
            for split, count in {"train": 2, "val": 1, "test": 1}.items()
        }
        self.paths = {}
        for split, rows in self.rows.items():
            self.paths[split] = self.root / (split + ".jsonl")
            self.paths[split].write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.schedule = [row["episode_id"] for row in self.rows["train"]] * 2

    def row(self, split, index):
        prefix = split + "-" + str(index)
        local = self.root / (prefix + "-local.png")
        remote = self.root / (prefix + "-remote.png")
        Image.new("RGB", (64, 64), (20 + index, 40, 80)).save(local)
        Image.new("RGB", (64, 64), (80, 40 + index, 20)).save(remote)
        return {
            "episode_id": prefix,
            "question": "Which object has a rounded top?",
            "local_image": str(local),
            "collaborators": [
                {
                    "id": "UAV3",
                    "description": "Public view: a road beside a loading platform.",
                    "image": str(remote),
                }
            ],
            "options": {"A": "PRIVATE_OPTION_SENTINEL", "B": "Another answer"},
            "answer": "B",
            "source_group": prefix + "-group",
            "split": split,
            "annotations": {
                "local_view_id": "UAV2",
                "needs_collaboration": 1,
                "private_note": "PRIVATE_ANNOTATION_SENTINEL",
            },
        }

    def prepare(self, **kwargs):
        return prepare_dataset_bundle(
            self.paths,
            self.schedule,
            self.root / "prepared",
            expected_counts={"train": 2, "val": 1, "test": 1},
            expected_train_visits=4,
            **kwargs,
        )

    def test_schedule_retains_repeats_but_rejects_heldout_or_missing_train(self):
        self.assertEqual(
            validate_schedule(self.rows["train"], self.schedule, expected_visits=4), self.schedule
        )
        for malformed in (
            [self.schedule[0]] * 4,
            [self.schedule[0], self.schedule[1], "val-0", "train-0"],
        ):
            with self.assertRaises(ValueError):
                validate_schedule(self.rows["train"], malformed, expected_visits=4)
        with self.assertRaises(ValueError):
            validate_schedule(self.rows["train"], self.schedule, expected_visits=5)

    def test_snapshot_covers_originals_and_keeps_evaluation_order(self):
        result = self.prepare()
        self.assertEqual(result["counts"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(result["scheduled_train_visits"], 4)
        for split in self.paths:
            self.assertEqual(read_canonical_manifest(result["manifests"][split]), self.rows[split])
        self.assertEqual(self.prepare(), result)
        self.assertEqual(json.loads(Path(result["train_schedule"]).read_text()), self.schedule)

    def test_composer_uses_audited_split_counts_and_visits(self):
        from coview_verl.config import build_options

        result = self.prepare()
        options = build_options(
            Path(__file__).parent / "fixtures/method.json",
            self.root / "prepared",
            self.root / "run",
        )
        self.assertEqual(options["data.coview_expected_counts"], result["counts"])
        self.assertEqual(
            options["data.coview_expected_train_visits"], result["scheduled_train_visits"]
        )

    def test_cross_split_source_groups_are_rejected_before_publication(self):
        altered = copy.deepcopy(self.rows["val"])
        altered[0]["source_group"] = self.rows["train"][0]["source_group"]
        self.paths["val"].write_text(json.dumps(altered[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "source group crosses splits"):
            self.prepare()
        self.assertFalse((self.root / "prepared").exists())

    def test_physical_image_reuse_across_splits_is_rejected(self):
        altered = copy.deepcopy(self.rows["val"])
        altered[0]["local_image"] = self.rows["train"][0]["local_image"]
        self.paths["val"].write_text(json.dumps(altered[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "physical image file crosses splits"):
            self.prepare()

    def test_declared_manifest_split_cannot_override_record(self):
        altered = copy.deepcopy(self.rows["val"])
        altered[0]["split"] = "test"
        self.paths["val"].write_text(json.dumps(altered[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "record split conflicts"):
            self.prepare()

    def test_actual_planner_has_one_tile_sheet_public_descriptions_no_private_fields(self):
        row = self.rows["train"][0]
        original = copy.deepcopy(row)
        messages, sheet, preview = planner_payload(row)
        self.assertEqual(row, original)
        images = [
            part["image"]
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
            if part.get("type") == "image"
        ]
        self.assertEqual(len(images), 1)
        self.assertTrue(np.array_equal(np.asarray(images[0]), np.asarray(sheet)))
        self.assertEqual(preview["candidate_count"], 16)
        user_text = "\n".join(
            part["text"] for part in messages[1]["content"] if part.get("type") == "text"
        )
        payload = json.loads(user_text.split("CURRENT_EPISODE_DATA_JSON:\n", 1)[1])
        self.assertEqual(set(payload), {"question", "local_view_id", "collaborators"})
        self.assertEqual(payload["local_view_id"], "UAV2")
        self.assertEqual(
            payload["collaborators"],
            [{"id": "UAV3", "description": row["collaborators"][0]["description"]}],
        )
        self.assertNotIn("PRIVATE_OPTION_SENTINEL", user_text)
        self.assertNotIn("PRIVATE_ANNOTATION_SENTINEL", user_text)
        self.assertNotIn("needs_collaboration", user_text)
        self.assertNotIn(row["collaborators"][0]["image"], user_text)

    def test_indexing_returns_fresh_rows_for_official_mutating_preprocessor(self):
        rows = _SnapshotRows([{"_coview_source": self.rows["train"][0]}])
        first = rows[0]
        first.pop("_coview_source")
        self.assertIn("_coview_source", rows[0])

    def test_native_non_grid_image_uses_the_rollout_canonical_transform(self):
        from collab_vlm.research_plan.evidence import load_image
        from collab_vlm.research_plan import multi_local
        from collab_vlm.research_plan.protocol import Episode
        from collab_vlm.research_plan.view_identity import identity_record

        row = copy.deepcopy(self.rows["train"][0])
        # Neither dimension divides 16. EXIF orientation additionally catches
        # opening/converting pixels without the existing loader's correction.
        yy, xx = np.mgrid[:47, :73]
        native = np.stack((xx * 3, yy * 5, (xx + yy) * 2), axis=-1).astype(np.uint8)
        path = self.root / "native-oriented.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.fromarray(native).save(path, exif=exif)
        row["local_image"] = str(path)
        episode = Episode.from_dict(row)
        canonical = Image.fromarray(load_image(episode.local_image))
        self.assertEqual(canonical.size, (1920, 1088))
        menu = multi_local.candidate_menu()
        expected_sheet, expected_preview = multi_local.candidate_contact_sheet(canonical, menu)
        expected_messages = multi_local.planner_messages(
            episode,
            canonical,
            menu,
            candidate_sheet=expected_sheet,
            local_view_id=identity_record(episode)["local_view_id"],
        )
        with patch(
            "collab_vlm.research_plan.evidence.load_image", wraps=load_image
        ) as shared_loader:
            messages, sheet, preview = planner_payload(row)
        shared_loader.assert_called_once_with(str(path))
        np.testing.assert_array_equal(np.asarray(sheet), np.asarray(expected_sheet))
        self.assertEqual(preview, expected_preview)
        self.assertTrue(all(tile["clean_crop_size"] == [480, 272] for tile in preview["tiles"]))
        self.assertEqual(messages[0], expected_messages[0])
        self.assertEqual(messages[1]["content"][1], expected_messages[1]["content"][1])
        images = [
            part
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image"
        ]
        self.assertEqual(len(images), 1)
        self.assertIs(images[0]["image"], sheet)

    def test_planner_identity_uses_shared_resolver_without_silent_defaults(self):
        row = copy.deepcopy(self.rows["train"][0])
        row["annotations"]["local_view"] = row["annotations"].pop("local_view_id")
        messages, _, _ = planner_payload(row)
        text = messages[1]["content"][1]["text"]
        payload = json.loads(text.split("CURRENT_EPISODE_DATA_JSON:\n", 1)[1])
        self.assertEqual(payload["local_view_id"], "UAV2")
        row["annotations"]["local_view_id"] = "UAV1"
        with self.assertRaisesRegex(ValueError, "disagree"):
            planner_payload(row)
        row["annotations"].pop("local_view")
        row["annotations"]["local_view_id"] = "UAV3"
        with self.assertRaisesRegex(ValueError, "collides"):
            planner_payload(row)


if __name__ == "__main__":
    unittest.main()
