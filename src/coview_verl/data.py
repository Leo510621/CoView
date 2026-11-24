"""Canonical CoView manifests and the official verl dataset boundary.

The model-facing prompt is the existing CoView planner prompt with its single
labelled local image. Gold answers, necessity labels and full canonical records
travel only as private trajectory metadata. No dataset filtering or label
inference is performed here.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path

from collab_vlm.research_plan.protocol import Episode


EXPECTED_COUNTS = {"train": 1200, "val": 150, "test": 150}
EXPECTED_TRAIN_VISITS = 1948


def read_canonical_manifest(path, *, expected_split=None):
    """Read and validate every row, retaining the source's actual labels."""
    path = Path(path).expanduser().resolve(strict=True)
    if path.suffix == ".jsonl":
        raw = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("CoView manifests must be canonical JSONL or JSON arrays")
    if not isinstance(raw, list) or not raw:
        raise ValueError("CoView manifest is empty or is not an episode array")
    rows, seen = [], set()
    for original in raw:
        # Reject accidental changes of schema before doing path resolution.
        episode = Episode.from_dict(original)
        if expected_split is not None and original.get("split") != expected_split:
            raise ValueError("record split conflicts with its assigned manifest: " + expected_split)
        if episode.episode_id in seen:
            raise ValueError("duplicate episode ID: " + episode.episode_id)
        seen.add(episode.episode_id)
        row = episode.as_dict()
        row["local_image"] = str((path.parent / row["local_image"]).resolve())
        for view in row["collaborators"]:
            view["image"] = str((path.parent / view["image"]).resolve())
        rows.append(row)
    return rows


def validate_schedule(train_rows, schedule, *, expected_visits=EXPECTED_TRAIN_VISITS):
    """Allow intentional repeat visits, never omitted or held-out questions."""
    episodes = [Episode.from_dict(row) for row in train_rows]
    if any(episode.split != "train" for episode in episodes):
        raise ValueError("the training schedule can only reference TRAIN episodes")
    identities = [episode.episode_id for episode in episodes]
    if len(identities) != len(set(identities)):
        raise ValueError("the source TRAIN manifest must contain unique episode IDs")
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError("a nonempty explicit TRAIN visit schedule is required")
    if any(not isinstance(value, str) or not value for value in schedule):
        raise ValueError("schedule entries must be episode ID strings")
    if set(schedule) != set(identities):
        raise ValueError("TRAIN schedule must cover every source TRAIN ID and no other ID")
    if expected_visits is not None and len(schedule) != expected_visits:
        raise ValueError("TRAIN schedule visit count differs from its declared protocol")
    return list(schedule)


def _read_schedule(value):
    if isinstance(value, (str, os.PathLike)):
        value = json.loads(Path(value).read_text(encoding="utf-8"))
    if isinstance(value, dict):
        if "training" in value:
            value = value["training"]["train_schedule"]
        else:
            value = value["train_schedule"]
    return list(value) if value is not None else None


def _write_once(path, text):
    """An existing identical snapshot is reusable; a differing one is not."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError("refusing to overwrite a different dataset snapshot: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def write_manifest_snapshot(path, rows):
    """Write canonical rows as JSONL, preserving order and resolved image paths."""
    _write_once(
        path,
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
    )


def prepare_dataset_bundle(
    manifests,
    schedule,
    output_dir,
    *,
    expected_counts=None,
    expected_train_visits=EXPECTED_TRAIN_VISITS,
):
    """Audit all three splits and publish separate immutable working snapshots.

    The existing audit also checks physical-file aliases, source-group split
    overlap and legal TRAIN donor provenance. Reading TEST here validates its
    manifest; it does not run inference or use its labels for model selection.
    """
    from api_pipeline.working_dataset import audit_rows

    expected = dict(EXPECTED_COUNTS if expected_counts is None else expected_counts)
    if set(manifests) != set(EXPECTED_COUNTS):
        raise ValueError("train, val and test manifests must all be supplied")
    by_split = {
        split: read_canonical_manifest(manifests[split], expected_split=split)
        for split in EXPECTED_COUNTS
    }
    audit = audit_rows(
        [row for rows in by_split.values() for row in rows], expected_counts=expected
    )
    visits = validate_schedule(
        by_split["train"], _read_schedule(schedule), expected_visits=expected_train_visits
    )
    output = Path(output_dir).expanduser().resolve()
    paths = {split: str(output / (split + ".jsonl")) for split in EXPECTED_COUNTS}
    for split, rows in by_split.items():
        write_manifest_snapshot(paths[split], rows)
    schedule_path = output / "train-schedule.json"
    _write_once(schedule_path, json.dumps(visits, ensure_ascii=False, indent=2) + "\n")
    result = {
        "schema": "coview-verl-data-v1",
        "source_manifests": {
            key: str(Path(value).expanduser().resolve()) for key, value in manifests.items()
        },
        "manifests": paths,
        "train_schedule": str(schedule_path),
        "counts": {key: len(value) for key, value in by_split.items()},
        "scheduled_train_visits": len(visits),
        "train_visit_multiplicity": dict(Counter(visits)),
        "split_audit": audit,
        "model_inference_performed": False,
        "labels_or_questions_modified": False,
        "test_used_for_development": False,
    }
    _write_once(
        output / "data-manifest.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


def planner_payload(row):
    """Return the actual existing planner messages and its sole local image."""
    from PIL import Image
    from collab_vlm.research_plan import multi_local
    from collab_vlm.research_plan.evidence import load_image
    from collab_vlm.research_plan.view_identity import local_view_id

    episode = Episode.from_dict(row)
    # Match multi_rollout.episode_rollout before selecting any cell: the shared
    # loader performs EXIF correction and the established 1920x1088 letterbox.
    # Opening the original file directly changes geometry and can fail the grid.
    local = Image.fromarray(load_image(episode.local_image))
    menu = multi_local.candidate_menu()
    sheet, preview = multi_local.candidate_contact_sheet(local, menu)
    messages = multi_local.planner_messages(
        episode, local, menu, candidate_sheet=sheet, local_view_id=local_view_id(episode)
    )
    return messages, sheet, preview


class _SnapshotRows:
    """Match HF Dataset's fresh-dict indexing, which RLHFDataset mutates."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return copy.deepcopy(self.rows[index])


def __getattr__(name):
    # Keep schema/audit helpers usable in a light CPU environment. The actual
    # dataset class always inherits the real official RLHFDataset and requires
    # its dependencies; there is no substitute tokenizer or fake tensor path.
    if name != "CoViewDataset":
        raise AttributeError(name)
    from verl.utils.dataset.rl_dataset import RLHFDataset

    class CoViewDataset(RLHFDataset):
        """Official processor/padding/mRoPE with CoView's canonical JSON data."""

        def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
            if processor is None:
                raise ValueError("CoViewDataset requires the actual multimodal processor")
            if config.get("filter_overlong_prompts", False):
                raise ValueError(
                    "CoView does not silently filter questions; disable filter_overlong_prompts"
                )
            if config.get("truncation", "error") != "error":
                raise ValueError("CoView planner prompts must not be silently truncated")
            super().__init__(data_files, tokenizer, config, processor, max_samples)

        def _download(self, use_origin_parquet=False):
            # Source manifests already reside on the authorized training host.
            # No network or alternative dataset selection takes place here.
            files = self.original_data_files if use_origin_parquet else self.data_files
            self.data_files = [str(Path(path).expanduser().resolve(strict=True)) for path in files]

        def _read_files_and_tokenize(self):
            rows, source_paths = [], {}
            for path in self.data_files:
                for row in read_canonical_manifest(path):
                    if row["episode_id"] in source_paths:
                        raise ValueError(
                            "duplicate ID across source manifests: " + row["episode_id"]
                        )
                    source_paths[row["episode_id"]] = path
                    rows.append(row)
            splits = {row["split"] for row in rows}
            if len(splits) != 1 or not splits <= set(EXPECTED_COUNTS):
                raise ValueError("one CoViewDataset may contain exactly one declared split")
            self.coview_split = next(iter(splits))
            expected = self.config.get("coview_expected_counts", EXPECTED_COUNTS)
            if len(rows) != expected[self.coview_split]:
                raise ValueError("source unique-question count differs from the declared split")
            if self.coview_split == "train":
                visits = validate_schedule(
                    rows,
                    _read_schedule(self.config.get("coview_train_schedule")),
                    expected_visits=self.config.get(
                        "coview_expected_train_visits", EXPECTED_TRAIN_VISITS
                    ),
                )
            else:
                visits = [row["episode_id"] for row in rows]
            self.coview_original_unique_questions = len(rows)
            self.coview_original_visit_count = len(visits)
            # A caller may explicitly request a bounded integration diagnostic;
            # full scope counts remain available and the truncation is recorded.
            if self.max_samples > 0:
                visits = visits[: self.max_samples]
            self.coview_explicit_partial_dataset = len(visits) != self.coview_original_visit_count
            by_id = {row["episode_id"]: row for row in rows}
            self.dataframe = _SnapshotRows(
                [
                    {
                        "_coview_source": by_id[identity],
                        "data_source": "coview/" + self.coview_split,
                        "extra_info": {
                            "index": index,
                            "episode_id": identity,
                            "source_group": by_id[identity]["source_group"],
                            "split": self.coview_split,
                            "source_manifest": source_paths[identity],
                            "visit_index": index,
                            "explicit_partial_dataset": self.coview_explicit_partial_dataset,
                        },
                    }
                    for index, identity in enumerate(visits)
                ]
            )

        def _build_messages(self, example):
            row = example.pop("_coview_source")
            messages, sheet, preview = planner_payload(row)
            example[self.image_key] = [sheet]
            example["coview_episode_dict"] = row
            example["coview_planner_preview"] = preview
            # The processor receives the exact image through its images input;
            # raw chat retains the normal image marker, not an embedded duplicate.
            for message in messages:
                content = message["content"]
                if isinstance(content, list):
                    message["content"] = [
                        ({"type": "image"} if part.get("type") == "image" else part)
                        for part in content
                    ]
            return messages

    CoViewDataset.__module__ = __name__
    CoViewDataset.__qualname__ = "CoViewDataset"
    globals()[name] = CoViewDataset
    return CoViewDataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for split in EXPECTED_COUNTS:
        parser.add_argument("--" + split, required=True)
    parser.add_argument("--schedule-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = prepare_dataset_bundle(
        {key: getattr(args, key) for key in EXPECTED_COUNTS}, args.schedule_config, args.output
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "schema",
                    "counts",
                    "scheduled_train_visits",
                    "manifests",
                    "train_schedule",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
