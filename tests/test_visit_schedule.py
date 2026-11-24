"""CPU tests for the full-set level schedule: exact passes, warm-up, seeded mix."""

from collections import Counter
import json
import os

import pytest
from pathlib import Path
import unittest

from coview_verl.data import read_canonical_manifest
from coview_verl.schedule import (
    EXPECTED_LEVEL_COUNTS,
    build_schedule,
    main,
    question_level,
    schedule_report,
)


PASSES = {0: 2, 1: 3, 2: 2, 3: 4}
COUNTS = {0: 6, 1: 4, 2: 4, 3: 1}


def fixture_rows():
    rows = []
    for level, count in COUNTS.items():
        for index in range(count):
            rows.append(
                {
                    "episode_id": f"L{level}-{index}",
                    "collaborators": [{"id": f"UAV{v}"} for v in range(max(1, level))],
                    "annotations": {"needs_collaboration": level > 0},
                }
            )
    return rows


def manifest_row(split, level, index):
    identity = f"{split}-{level}-{index}"
    return {
        "episode_id": identity,
        "question": "Which roof is blue?",
        "local_image": "images/local view.png",
        "collaborators": [
            {"id": f"UAV{v + 2}", "description": "Side view", "image": f"images/side-{v}.png"}
            for v in range(max(1, level))
        ],
        "options": {"A": "Library", "B": "School"},
        "answer": "B",
        "source_group": identity,
        "split": split,
        "annotations": {"needs_collaboration": bool(level), "note": "蓝色"},
    }


def test_schedule_cli_publishes_relocatable_jsonl(tmp_path):
    train_rows = [
        manifest_row("train", level, i)
        for level, count in EXPECTED_LEVEL_COUNTS.items()
        for i in range(count)
    ]
    train, val = tmp_path / "episodes.json", tmp_path / "validation.jsonl"
    train.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    val.write_text(json.dumps(manifest_row("val", 1, 0)) + "\n", encoding="utf-8")
    output = tmp_path / "published"
    main(["--train", str(train), "--val", str(val), "--output", str(output)])

    for original, published in [(train, output / "train.jsonl"), (val, output / "val.jsonl")]:
        assert read_canonical_manifest(published) == read_canonical_manifest(original)
    assert json.loads((output / "train-schedule.json").read_text()) == build_schedule(train_rows)


@pytest.mark.parametrize(("train_split", "val_split"), [("test", "val"), ("train", "train")])
def test_schedule_cli_refuses_a_misassigned_split_before_publication(
    tmp_path, train_split, val_split
):
    train, val = tmp_path / "train.json", tmp_path / "val.json"
    train.write_text(json.dumps([manifest_row(train_split, 0, 0)]))
    val.write_text(json.dumps([manifest_row(val_split, 1, 0)]))
    output = tmp_path / "published"
    with pytest.raises(ValueError, match="record split conflicts"):
        main(["--train", str(train), "--val", str(val), "--output", str(output)])
    assert not output.exists()


def test_publication_requires_explicit_train_split_but_legacy_reads_still_work(tmp_path):
    train = tmp_path / "train.json"
    row = manifest_row("train", 0, 0)
    del row["split"]
    train.write_text(json.dumps([row]))
    assert read_canonical_manifest(train)[0]["split"] == "train"

    val = tmp_path / "val.json"
    val.write_text(json.dumps([manifest_row("val", 1, 0)]))
    output = tmp_path / "published"
    with pytest.raises(ValueError, match="record split conflicts"):
        main(["--train", str(train), "--val", str(val), "--output", str(output)])
    assert not output.exists()


class VisitScheduleTests(unittest.TestCase):
    def build(self, **kwargs):
        options = dict(passes=PASSES, per_step=4, warmup_steps=2, seed=7)
        options.update(kwargs)
        return build_schedule(fixture_rows(), **options)

    def report(self, schedule):
        return schedule_report(
            fixture_rows(),
            schedule,
            passes=PASSES,
            per_step=4,
            warmup_steps=2,
            expected_level_counts=COUNTS,
        )

    def test_level_comes_from_necessity_then_candidate_views(self):
        levels = Counter(question_level(row) for row in fixture_rows())
        self.assertEqual(levels, Counter(COUNTS))
        row = {"episode_id": "x", "collaborators": [], "annotations": {"needs_collaboration": True}}
        with self.assertRaises(ValueError):
            question_level(row)

    def test_every_question_gets_its_passes_and_warmup_is_local(self):
        schedule = self.build()
        report = self.report(schedule)
        self.assertTrue(report["valid"], report)
        visits = Counter(schedule)
        for row in fixture_rows():
            self.assertEqual(visits[row["episode_id"]], PASSES[question_level(row)])
        self.assertTrue(all(identity.startswith("L0-") for identity in schedule[:8]))
        self.assertEqual(report["steps_with_repeated_question"], [])

    def test_mixed_portion_is_reproducible_and_seed_dependent(self):
        self.assertEqual(self.build(), self.build())
        self.assertNotEqual(self.build()[8:], self.build(seed=8)[8:])
        shuffled = list(reversed(fixture_rows()))
        self.assertEqual(
            build_schedule(shuffled, passes=PASSES, per_step=4, warmup_steps=2, seed=7),
            self.build(),
        )

    def test_report_rejects_a_wrong_count_or_a_collaboration_warmup(self):
        schedule = self.build()
        self.assertFalse(self.report(schedule[:-1])["valid"])
        swapped = list(schedule)
        later = next(i for i in range(8, len(swapped)) if not swapped[i].startswith("L0-"))
        swapped[0], swapped[later] = swapped[later], swapped[0]
        self.assertFalse(self.report(swapped)["warmup_all_level_0"])

    def test_warmup_longer_than_local_visits_is_refused(self):
        with self.assertRaises(ValueError):
            self.build(warmup_steps=4)

    @pytest.mark.integration(bundle=True)
    def test_published_full_bundle_matches_the_declared_protocol(self):
        bundle = Path(os.environ["COVIEW_DATA_BUNDLE"]).expanduser().resolve()
        rows = read_canonical_manifest(bundle / "train.jsonl")
        schedule = json.loads((bundle / "train-schedule.json").read_text())
        report = schedule_report(rows, schedule)
        self.assertTrue(report["valid"], report)
        self.assertEqual(
            (report["unique_questions"], report["total_visits"], report["steps"]), (1408, 4320, 270)
        )
        self.assertEqual(report["visits_by_level"], {"0": 1440, "1": 1272, "2": 1512, "3": 96})
        self.assertEqual(report["warmup_visits"], 800)
        self.assertEqual(min(report["first_step_by_level"][level] for level in "123"), 51)
        self.assertEqual(build_schedule(rows), schedule)


if __name__ == "__main__":
    unittest.main()
