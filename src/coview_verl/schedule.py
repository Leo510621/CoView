"""Full-set TRAIN visit schedule: a local-only warm-up, then one seeded shuffle.

Level is read from the source annotations only: 0 for needs_collaboration=false,
otherwise the number of collaborator views (1, 2 or 3). Every question is
visited a whole number of passes fixed per level. The first warm-up steps hold
local questions only; every remaining visit of every level is shuffled together.
No step lists the same question twice, which is what the official
RandomSampler guarantees within an epoch of unique prompts.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from coview_verl.data import read_canonical_manifest, write_manifest_snapshot


# Level 3 (12 questions) is capped at 8 passes, UniMax-style: the smallest
# whole-step cap at or above level 2's 6 passes (24 would be 4x any other pool).
LEVEL_PASSES = {0: 2, 1: 3, 2: 6, 3: 8}
EXPECTED_LEVEL_COUNTS = {0: 720, 1: 424, 2: 252, 3: 12}
QUESTIONS_PER_STEP = 16
WARMUP_STEPS = 50
SEED = 20261101


def question_level(row):
    annotations = row["annotations"]
    if not annotations["needs_collaboration"]:
        return 0
    level = len(row["collaborators"])
    if level not in (1, 2, 3):
        raise ValueError("collaboration question without 1-3 candidate views: " + row["episode_id"])
    return level


def _repair_step_duplicates(visits, per_step, rng):
    """Swap repeated IDs out of a step; the visit multiset is unchanged."""
    visits = list(visits)
    if len(visits) % per_step:
        raise ValueError("visit count must fill whole steps")
    steps = len(visits) // per_step

    def members(step):
        return visits[step * per_step : (step + 1) * per_step]

    for step in range(steps):
        seen = set()
        for index in range(step * per_step, (step + 1) * per_step):
            identity = visits[index]
            if identity not in seen:
                seen.add(identity)
                continue
            # Search other steps from a seeded start so the fix is reproducible.
            start = rng.randrange(steps)
            for offset in range(steps):
                other = (start + offset) % steps
                if other == step:
                    continue
                if identity in members(other):
                    continue
                current = set(members(step))
                swap = next(
                    (
                        j
                        for j in range(other * per_step, (other + 1) * per_step)
                        if visits[j] not in current
                    ),
                    None,
                )
                if swap is not None:
                    visits[index], visits[swap] = visits[swap], visits[index]
                    seen.add(visits[index])
                    break
            else:
                raise ValueError("cannot place every step without a repeated question")
    return visits


def build_schedule(
    rows, *, passes=LEVEL_PASSES, per_step=QUESTIONS_PER_STEP, warmup_steps=WARMUP_STEPS, seed=SEED
):
    """Return the ordered visit list; independent of manifest row order."""
    by_level = {level: [] for level in passes}
    for row in rows:
        by_level[question_level(row)].append(row["episode_id"])
    rng = random.Random(seed)
    level_visits = {}
    for level in sorted(passes):
        ids = sorted(by_level[level])
        # One fresh permutation per pass: no question repeats before all have run.
        level_visits[level] = [
            identity for _ in range(passes[level]) for identity in rng.sample(ids, len(ids))
        ]
    warmup = warmup_steps * per_step
    if warmup > len(level_visits[0]):
        raise ValueError("the local warm-up needs more visits than level 0 provides")
    head = _repair_step_duplicates(level_visits[0][:warmup], per_step, rng)
    mixed = level_visits[0][warmup:] + [
        identity for level in sorted(passes) if level for identity in level_visits[level]
    ]
    rng.shuffle(mixed)
    return head + _repair_step_duplicates(mixed, per_step, rng)


def schedule_report(
    rows,
    schedule,
    *,
    passes=LEVEL_PASSES,
    per_step=QUESTIONS_PER_STEP,
    warmup_steps=WARMUP_STEPS,
    expected_level_counts=EXPECTED_LEVEL_COUNTS,
):
    """Check every declared property and return the measured evidence."""
    level = {row["episode_id"]: question_level(row) for row in rows}
    questions = Counter(level.values())
    visits = Counter(schedule)
    wrong = sorted(identity for identity in level if visits[identity] != passes[level[identity]])
    unknown = sorted(set(visits) - set(level))
    warmup = warmup_steps * per_step
    steps = [schedule[i : i + per_step] for i in range(0, len(schedule), per_step)]
    repeated_steps = [index + 1 for index, step in enumerate(steps) if len(set(step)) != len(step)]
    mixed_levels = [level[identity] for identity in schedule[warmup:]]
    first_step = {}
    for index, identity in enumerate(schedule):
        first_step.setdefault(level[identity], index // per_step + 1)
    report = {
        "unique_questions": len(level),
        "questions_by_level": {str(k): questions[k] for k in sorted(questions)},
        "expected_questions_by_level": {
            str(k): v for k, v in sorted(expected_level_counts.items())
        },
        "passes_by_level": {str(k): v for k, v in sorted(passes.items())},
        "visits_by_level": {
            str(k): sum(1 for i in schedule if level.get(i) == k) for k in sorted(passes)
        },
        "total_visits": len(schedule),
        "steps": len(schedule) / per_step,
        "questions_with_wrong_visit_count": len(wrong),
        "unknown_schedule_ids": len(unknown),
        "warmup_visits": warmup,
        "warmup_all_level_0": all(level[i] == 0 for i in schedule[:warmup]),
        "warmup_unique_questions": len(set(schedule[:warmup])),
        "mixed_visits": len(schedule) - warmup,
        "mixed_visits_by_level": {str(k): v for k, v in sorted(Counter(mixed_levels).items())},
        "steps_with_repeated_question": repeated_steps,
        "first_step_by_level": {str(k): v for k, v in sorted(first_step.items())},
    }
    report["valid"] = (
        questions == Counter(expected_level_counts)
        and not wrong
        and not unknown
        and len(schedule) % per_step == 0
        and report["warmup_all_level_0"]
        and not repeated_steps
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="full source TRAIN manifest")
    parser.add_argument("--val", required=True, help="source VAL manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("move the previous bundle aside first: " + str(output))
    rows = read_canonical_manifest(args.train, expected_split="train")
    val_rows = read_canonical_manifest(args.val, expected_split="val")
    val_ids = {row["episode_id"] for row in val_rows}
    if val_ids & {row["episode_id"] for row in rows}:
        raise ValueError("TRAIN and VAL share an episode ID")
    schedule = build_schedule(rows, seed=args.seed)
    report = schedule_report(rows, schedule)
    if not report["valid"]:
        raise ValueError("schedule failed validation: " + json.dumps(report))
    output.mkdir(parents=True)
    write_manifest_snapshot(output / "train.jsonl", rows)
    write_manifest_snapshot(output / "val.jsonl", val_rows)
    (output / "train-schedule.json").write_text(
        json.dumps(schedule, ensure_ascii=False, indent=2) + "\n"
    )
    report.update(
        seed=args.seed,
        source_train=str(Path(args.train).resolve()),
        source_val=str(Path(args.val).resolve()),
        rule="steps 1-%d local only; remaining visits one seeded shuffle; no repeated "
        "question within a step" % WARMUP_STEPS,
    )
    (output / "schedule-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
