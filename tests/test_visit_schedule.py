"""CPU tests for the full-set level schedule: exact passes, warm-up, seeded mix."""

from collections import Counter
import json
import os

import pytest
from pathlib import Path
import unittest

from coview_verl.schedule import build_schedule, question_level, schedule_report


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
        from coview_verl.data import read_canonical_manifest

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
