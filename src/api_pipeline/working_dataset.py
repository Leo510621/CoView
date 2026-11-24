"""Prepare immutable-source CoView manifests without executing model code.

Only the canonical episode schema already used by this repository is accepted.
Unknown source schemas stop with an inventory; field aliases, labels, and source
groups are never inferred. Image checks use paths and filesystem metadata only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from collab_vlm.research_plan.protocol import Episode, normalize_needs_collaboration


DEFAULT_SOURCE = Path(
    "/home/news1/learning to colloborate/bench_li/aircopbench-coview-real-schema-20261025-direct-v2/data-v2"
)
DEFAULT_WORKING = Path(__file__).resolve().parents[2] / "current dataset"
EXPECTED_COUNTS = {"train": 1200, "val": 150, "test": 150}
SCHEMA = "coview-working-dataset-v1"
SPLITS = tuple(EXPECTED_COUNTS)


class DatasetIntegrationError(ValueError):
    """A dataset cannot safely be integrated without additional information."""


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise DatasetIntegrationError("duplicate JSON field: " + name)
        result[name] = value
    return result


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _expected(value):
    result = dict(EXPECTED_COUNTS if value is None else value)
    if set(result) != set(SPLITS) or any(type(n) is not int or n < 0 for n in result.values()):
        raise DatasetIntegrationError(
            "expected counts must contain nonnegative train, val and test integers"
        )
    return result


def _target(root, relative):
    root = Path(root)
    if root.is_symlink():
        raise DatasetIntegrationError("working dataset must not be a symlink")
    root = root.resolve()
    target = root / relative
    if root not in target.resolve().parents:
        raise DatasetIntegrationError("output escapes the working dataset")
    for component in (target, *target.parents):
        if component == root:
            break
        if component.is_symlink():
            raise DatasetIntegrationError(
                "working output must not traverse a symlink: " + str(component)
            )
    if target.is_file() and target.stat().st_nlink > 1:
        raise DatasetIntegrationError(
            "refusing to replace a hard-linked working file: " + str(target)
        )
    return target


def _write(root, relative, value):
    target = _target(root, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=target.parent, prefix=".integration-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _separate(source, working):
    original_working = Path(working).expanduser()
    if original_working.is_symlink():
        raise DatasetIntegrationError("working dataset must not be a symlink")
    source, working = Path(source).expanduser().resolve(), original_working.resolve()
    if source == working or source in working.parents or working in source.parents:
        raise DatasetIntegrationError(
            "source and working dataset must be distinct, non-nested directories"
        )
    if working.name != "current dataset":
        raise DatasetIntegrationError(
            "the working directory must be named exactly 'current dataset'"
        )
    return source, working


def source_inventory(source):
    """List source structure and candidate field names, never image fingerprints."""
    source = Path(source).expanduser().resolve()
    result = {"source": str(source), "exists": source.is_dir(), "top_level": []}
    if source.is_dir():
        result["top_level"] = [
            {"name": item.name, "kind": "directory" if item.is_dir() else "file"}
            for item in sorted(source.iterdir(), key=lambda p: p.name)
        ]
    return result


def _read_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique)
            except (ValueError, TypeError) as error:
                raise DatasetIntegrationError(f"{path}:{number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise DatasetIntegrationError(f"{path}:{number}: an episode must be a JSON object")
            rows.append(row)
    elif path.suffix == ".json":
        rows = _read_json(path)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise DatasetIntegrationError(
                str(path) + ": only a canonical episode-object array is accepted"
            )
    else:
        raise DatasetIntegrationError("manifest must be JSONL or a JSON array")
    if not rows:
        raise DatasetIntegrationError("manifest is empty: " + str(path))
    return rows


def _discover(source, manifests=None):
    if not source.is_dir():
        raise DatasetIntegrationError("immutable source directory is unavailable: " + str(source))
    if manifests:
        paths = [_source_manifest(source, source / Path(name)) for name in manifests]
        if len(set(paths)) != len(paths):
            raise DatasetIntegrationError("explicit manifest paths must be unique")
        return [(path, path.stem if path.stem in SPLITS else None) for path in paths]
    combined = [source / ("episodes" + ext) for ext in (".jsonl", ".json")]
    combined = [path for path in combined if path.is_file()]
    split_files = []
    for split in SPLITS:
        candidates = [source / (split + ext) for ext in (".jsonl", ".json")]
        candidates += [source / split / ("episodes" + ext) for ext in (".jsonl", ".json")]
        candidates += [source / "manifests" / (split + ext) for ext in (".jsonl", ".json")]
        found = [path for path in candidates if path.is_file()]
        if len(found) > 1:
            raise DatasetIntegrationError(
                "multiple " + split + " manifests; select explicit --manifest paths"
            )
        split_files.extend((path, split) for path in found)
    if len(combined) > 1 or combined and split_files:
        raise DatasetIntegrationError(
            "combined and/or split manifests are ambiguous; select explicit --manifest paths"
        )
    if combined:
        return [(_source_manifest(source, combined[0]), None)]
    if split_files:
        return [(_source_manifest(source, path), split) for path, split in split_files]
    raise DatasetIntegrationError(
        "no recognized episode manifests; inspect source-inventory.json and provide a schema adapter after inspecting real records"
    )


def _source_manifest(source, path):
    """Apply the same source boundary to automatic and explicit discovery."""
    path = Path(path).resolve(strict=True)
    if source not in path.parents or not path.is_file():
        raise DatasetIntegrationError(
            "manifests must remain inside the immutable source, including symlink targets"
        )
    return path


def _owned_blocker(working):
    """Recognize an active failed preparation without trusting an old PASS."""
    path = _target(working, "integration-blocked.json")
    if not path.exists():
        return None
    if not path.is_file():
        raise DatasetIntegrationError("working preparation blocker is not a regular file")
    try:
        record = _read_json(path)
    except (ValueError, TypeError) as error:
        raise DatasetIntegrationError(
            "working preparation blocker is malformed; inspect it before preparing again"
        ) from error
    if (
        not isinstance(record, dict)
        or record.get("schema") != SCHEMA
        or record.get("status") != "BLOCKED"
        or record.get("working") != str(Path(working).resolve())
    ):
        raise DatasetIntegrationError(
            "working preparation blocker has unrecognized ownership; inspect it before preparing again"
        )
    return path, record


def _clear_owned_blocker(working, previous):
    # Do not silently clear a failure published by a concurrent preparation.
    current = _owned_blocker(working)
    if current != previous:
        raise DatasetIntegrationError("working preparation blocker changed during integration")
    if current is not None:
        current[0].unlink()


def _canonical_rows(entries):
    rows, origins, fields = [], [], {}
    for manifest, declared_split in entries:
        raw_rows = _read_rows(manifest)
        fields[str(manifest)] = sorted({name for row in raw_rows for name in row})
        for index, original in enumerate(raw_rows, 1):
            row = dict(original)
            if "split" not in row:
                if declared_split is None:
                    raise DatasetIntegrationError(
                        f"{manifest}:{index}: combined records require an explicit split"
                    )
                row["split"] = declared_split
            if declared_split is not None and row["split"] != declared_split:
                raise DatasetIntegrationError(
                    f"{manifest}:{index}: record split conflicts with its source manifest"
                )
            try:
                # Validate the actual canonical schema before resolving any paths.
                Episode.from_dict(row)
                row["local_image"] = str(
                    (manifest.parent / row["local_image"]).resolve(strict=True)
                )
                row["collaborators"] = [
                    {**view, "image": str((manifest.parent / view["image"]).resolve(strict=True))}
                    for view in row["collaborators"]
                ]
            except (KeyError, TypeError, ValueError, OSError) as error:
                raise DatasetIntegrationError(
                    f"{manifest}:{index}: canonical schema/path validation failed: {error}; observed fields={fields[str(manifest)]}"
                ) from error
            rows.append(row)
            origins.append(
                {
                    "episode_id": row["episode_id"],
                    "source_manifest": str(manifest),
                    "source_record": index,
                    "split_bound_from_manifest": "split" not in original,
                }
            )
    return rows, origins, fields


def audit_rows(rows, *, expected_counts=None):
    """Cheap complete-manifest audit; no model loading or pixel comparisons."""
    expected = _expected(expected_counts)
    ids, groups, identities, image_splits = set(), {}, {}, {}
    counts, labels, collaborator_counts = Counter(), {}, Counter()
    episodes = []
    for row in rows:
        try:
            episode = Episode.from_dict(row)
        except (ValueError, TypeError, KeyError) as error:
            raise DatasetIntegrationError("invalid canonical episode: " + str(error)) from error
        if episode.split not in SPLITS:
            raise DatasetIntegrationError("invalid split for " + episode.episode_id)
        if episode.episode_id in ids:
            raise DatasetIntegrationError("duplicate episode ID: " + episode.episode_id)
        ids.add(episode.episode_id)
        if groups.setdefault(episode.source_group, episode.split) != episode.split:
            raise DatasetIntegrationError("source group crosses splits: " + episode.source_group)
        if "needs_collaboration" not in episode.annotations:
            raise DatasetIntegrationError(
                "missing explicit annotations.needs_collaboration: " + episode.episode_id
            )
        try:
            label = normalize_needs_collaboration(episode.annotations["needs_collaboration"])
        except ValueError as error:
            raise DatasetIntegrationError(episode.episode_id + ": " + str(error)) from error
        labels.setdefault(episode.split, Counter())[int(label)] += 1
        counts[episode.split] += 1
        collaborator_counts[len(episode.collaborators)] += 1
        paths = [episode.local_image, *(view.image for view in episode.collaborators)]
        physical = []
        for value in paths:
            path = Path(value)
            if not path.is_absolute():
                raise DatasetIntegrationError("audit rows require resolved absolute image paths")
            if not path.is_file() or path.stat().st_size == 0:
                raise DatasetIntegrationError("missing or empty image file: " + str(path))
            path = path.resolve(strict=True)
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            identities[str(path)] = identity
            if image_splits.setdefault(identity, episode.split) != episode.split:
                raise DatasetIntegrationError(
                    "the same physical image file crosses splits: " + str(path)
                )
            physical.append(identity)
        if physical[0] in physical[1:]:
            raise DatasetIntegrationError(
                "local and remote image files alias in " + episode.episode_id
            )
        episodes.append(episode)
    actual = {split: counts[split] for split in SPLITS}
    if actual != expected:
        raise DatasetIntegrationError(
            f"split counts differ: expected {expected}, observed {actual}"
        )
    train = [episode for episode in episodes if episode.split == "train"]
    donors = {}
    for episode in train:
        donors.setdefault(episode.source_group, set()).update(
            identities[view.image] for view in episode.collaborators
        )
    donor_checks = {}
    for episode in train:
        anchors = {
            identities[episode.local_image],
            *(identities[view.image] for view in episode.collaborators),
        }
        group = next(
            (
                group
                for group, images in donors.items()
                if group != episode.source_group and images - anchors
            ),
            None,
        )
        if group is None:
            raise DatasetIntegrationError(
                "no training-only, different-source-group donor for " + episode.episode_id
            )
        donor_checks[episode.episode_id] = group
    return {
        "counts": actual,
        "unique_episode_ids": len(ids),
        "source_groups": dict(Counter(groups.values())),
        "necessity_counts": {
            split: {"0": labels.get(split, Counter())[0], "1": labels.get(split, Counter())[1]}
            for split in SPLITS
        },
        "collaborator_count_distribution": {
            str(key): value for key, value in sorted(collaborator_counts.items())
        },
        "unique_image_paths": len(identities),
        "labels_explicit": True,
        "training_episodes_with_legal_metadata_donors": len(donor_checks),
        "donor_group_examples": donor_checks,
        "checks": "schema, counts, IDs, options, gold, explicit necessity, paths, physical-file aliases, declared groups, training-only donor eligibility",
        "semantic_limits": "No human-label quality, geographic independence, decoded-pixel equality, or donor informativeness is certified.",
    }


def integrate_dataset(
    source=DEFAULT_SOURCE,
    working=DEFAULT_WORKING,
    *,
    expected_counts=None,
    allow_existing=True,
    manifests=None,
    image_mode="reference",
):
    """Create/reuse working manifests, preserving all question/option/label text."""
    requested_source = str(Path(source).expanduser())
    source, working = _separate(source, working)
    blocker = _owned_blocker(working)
    if image_mode not in {"reference", "copy"}:
        raise DatasetIntegrationError("image_mode must be reference or copy")
    entries = _discover(source, manifests)
    rows, origins, fields = _canonical_rows(entries)
    audit = audit_rows(rows, expected_counts=expected_counts)
    receipt_path = _target(working, "integration-receipt.json")
    if receipt_path.exists():
        if not allow_existing:
            raise DatasetIntegrationError("working integration already exists")
        previous = _read_json(receipt_path)
        if previous.get("source") != str(source) or previous.get("image_mode") != image_mode:
            raise DatasetIntegrationError(
                "existing working integration belongs to another source or image mode"
            )
        if previous.get("source_records") != rows:
            raise DatasetIntegrationError(
                "source records changed; use a deliberately prepared new working integration"
            )
        # The source records were just reread and matched the published source.
        # Audit the existing working records before clearing a prior owned failure.
        result = _audit_working_dataset(
            working, expected_counts=expected_counts, expected_source=source
        )
        _clear_owned_blocker(working, blocker)
        return {**result, "reused": True}
    if _target(working, "episodes.jsonl").exists() or any(
        _target(working, split + ".jsonl").exists() for split in SPLITS
    ):
        raise DatasetIntegrationError(
            "existing working manifests have no integration receipt; refusing to overwrite them"
        )
    working.mkdir(parents=True, exist_ok=True)
    _write(
        working, "source-inventory.json", {**source_inventory(source), "manifest_fields": fields}
    )
    image_mappings = {}
    working_rows = json.loads(json.dumps(rows))
    for row in working_rows:
        owners = [(row, "local_image"), *((view, "image") for view in row["collaborators"])]
        for owner, key in owners:
            original = owner[key]
            if original not in image_mappings:
                if image_mode == "copy":
                    relative = (
                        "assets/image-"
                        + str(len(image_mappings) + 1).zfill(6)
                        + Path(original).suffix.lower()
                    )
                    target = _target(working, relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        raise DatasetIntegrationError(
                            "refusing to overwrite existing image asset: " + str(target)
                        )
                    shutil.copy2(original, target)
                    image_mappings[original] = str(target)
                else:
                    image_mappings[original] = original
            owner[key] = image_mappings[original]
    for index, (manifest, _) in enumerate(entries):
        target = _target(working, "source-manifests/" + str(index).zfill(3) + "-" + manifest.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, target)
    for split in SPLITS:
        _write(
            working,
            split + ".jsonl",
            "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in working_rows
                if row["split"] == split
            ),
        )
    _write(
        working,
        "episodes.jsonl",
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in working_rows
        ),
    )
    _write(working, "record-mapping.json", origins)
    _write(working, "image-mapping.json", image_mappings)
    result = {
        "schema": SCHEMA,
        "status": "PASS",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "requested_source": requested_source,
        "source": str(source),
        "working": str(working),
        "manifest_path": str(working / "episodes.jsonl"),
        "split_paths": {split: str(working / (split + ".jsonl")) for split in SPLITS},
        "source_manifests": [str(path) for path, _ in entries],
        "input_schema": "canonical CoView Episode",
        "image_mode": image_mode,
        "images_are_read_only_inputs": True,
        "source_modified": False,
        "copy_method": "shutil.copy2; no hard links"
        if image_mode == "copy"
        else "copied manifests and absolute immutable-image references",
        "expected_counts": _expected(expected_counts),
        "source_records": rows,
        **audit,
    }
    # Validate/remove stale failure state before publishing success. No cleanup
    # or additional file operation follows the canonical completion marker.
    _clear_owned_blocker(working, blocker)
    _write(working, "integration-receipt.json", result)
    return result


def audit_working_dataset(working=DEFAULT_WORKING, *, expected_counts=None, expected_source=None):
    """Check readiness, including the caller's required immutable source."""
    working = Path(working).expanduser()
    blocker = _owned_blocker(working)
    if blocker is not None:
        raise DatasetIntegrationError(
            "working dataset preparation is blocked: "
            + str(blocker[1].get("reason", "unresolved failure"))
        )
    return _audit_working_dataset(
        working, expected_counts=expected_counts, expected_source=expected_source
    )


def _audit_working_dataset(working, *, expected_counts=None, expected_source=None):
    working = Path(working).expanduser()
    receipt_path = _target(working, "integration-receipt.json")
    if not receipt_path.is_file():
        raise DatasetIntegrationError("working dataset has no completed integration receipt")
    receipt = _read_json(receipt_path)
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("status") != "PASS"
        or receipt.get("working") != str(working.resolve())
    ):
        raise DatasetIntegrationError("working dataset receipt is incompatible or incomplete")
    source = receipt.get("source")
    if not isinstance(source, str) or not source.strip():
        raise DatasetIntegrationError("working receipt must declare its immutable source")
    source, _ = _separate(source, working)
    if expected_source is not None and source != Path(expected_source).expanduser().resolve():
        raise DatasetIntegrationError("working dataset belongs to a different immutable source")
    if receipt.get("image_mode") not in {"copy", "reference"}:
        raise DatasetIntegrationError("working receipt has an unsupported image mode")
    manifest = _target(working, "episodes.jsonl")
    rows = _read_rows(manifest)
    audit = audit_rows(rows, expected_counts=expected_counts)
    mappings = _read_json(_target(working, "image-mapping.json"))
    bound_rows = json.loads(json.dumps(receipt.get("source_records", [])))
    for row in bound_rows:
        for owner, key in [
            (row, "local_image"),
            *((view, "image") for view in row["collaborators"]),
        ]:
            if owner[key] not in mappings:
                raise DatasetIntegrationError(
                    "working image mapping does not cover the source records"
                )
            expected = mappings[owner[key]]
            if receipt.get("image_mode") == "reference" and expected != owner[key]:
                raise DatasetIntegrationError("read-only image reference changed from the source")
            if (
                receipt.get("image_mode") == "copy"
                and working.resolve() not in Path(expected).resolve().parents
            ):
                raise DatasetIntegrationError("copied image mapping escapes the working dataset")
            owner[key] = expected
    if rows != bound_rows:
        raise DatasetIntegrationError("working records differ from their source/mapping receipt")
    for split in SPLITS:
        path = _target(working, split + ".jsonl")
        split_rows = _read_rows(path) if path.stat().st_size else []
        if split_rows != [row for row in rows if row["split"] == split]:
            raise DatasetIntegrationError(
                "working split differs from the combined manifest: " + split
            )
    if receipt.get("counts") != audit["counts"]:
        raise DatasetIntegrationError("working counts differ from the published receipt")
    return {**receipt, **audit}


def record_blocker(source, working, error):
    requested_source = str(Path(source).expanduser())
    source, working = _separate(source, working)
    working.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": SCHEMA,
        "status": "BLOCKED",
        "requested_source": requested_source,
        "source": str(source),
        "working": str(working),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "reason": str(error),
        "expected_counts": dict(EXPECTED_COUNTS),
        "real_dataset_integrated": False,
        "next_action": "Make the immutable source available; inspect its actual manifests/schema before adding any noncanonical adapter.",
    }
    _write(working, "source-inventory.json", source_inventory(source))
    _write(working, "integration-blocked.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit"))
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--working", default=str(DEFAULT_WORKING))
    parser.add_argument(
        "--manifest", action="append", help="explicit manifest path relative to source"
    )
    parser.add_argument("--image-mode", choices=("reference", "copy"), default="reference")
    args = parser.parse_args(argv)
    try:
        result = (
            integrate_dataset(
                args.source, args.working, manifests=args.manifest, image_mode=args.image_mode
            )
            if args.command == "prepare"
            else audit_working_dataset(args.working)
        )
    except (DatasetIntegrationError, OSError, ValueError) as error:
        if args.command == "prepare":
            try:
                result = record_blocker(args.source, args.working, error)
            except (DatasetIntegrationError, OSError):
                # Unsafe source/output relationships must not cause any writes.
                result = {"status": "BLOCKED", "reason": str(error)}
        else:
            result = {"status": "BLOCKED", "reason": str(error)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"source_records", "donor_group_examples"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
