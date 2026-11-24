"""Retire only validated checkpoints owned by this exact campaign directory.

This is file/receipt validation, not a second model load. Official save/load and
the live resume gate supply the tensor evidence. Older model/optimizer/adapter
payloads are deleted only after two newer complete checkpoints exist; their
RNG/data cursor, configuration, inventories and audit receipts remain.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re


REQUIRED_FILES = (
    "data.pt",
    "actor/model_world_size_1_rank_0.pt",
    "actor/optim_world_size_1_rank_0.pt",
    "actor/extra_state_world_size_1_rank_0.pt",
    "actor/lora_adapter/adapter_model.safetensors",
    "actor/lora_adapter/adapter_config.json",
)
RETIRABLE_FILES = (
    "actor/model_world_size_1_rank_0.pt",
    "actor/optim_world_size_1_rank_0.pt",
    "actor/lora_adapter/adapter_model.safetensors",
)
RETIREMENT_FILE = "checkpoint-retirement.json"


def _now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def _jsonl(path):
    rows = []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("checkpoint receipt is not an object")
                rows.append(dict(row, _receipt_file=str(path), _receipt_line=number))
    return rows


def _write_atomic(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _owned(path, checkpoint_root):
    path = Path(path)
    if (
        not path.is_absolute()
        or path.parent != checkpoint_root
        or path.is_symlink()
        or path.resolve() != path
        or not re.fullmatch(r"global_step_(0|[1-9][0-9]*)", path.name)
    ):
        return False
    return path.is_dir()


def _payload(folder, relative, *, missing_ok=False):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("checkpoint inventory contains an unsafe path")
    path = folder / relative
    if path.resolve() != path or any(
        p.is_symlink() for p in (path, *path.parents) if p != folder.parent
    ):
        raise ValueError("checkpoint payload must not traverse a symlink")
    if missing_ok and not path.exists():
        return path
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("checkpoint payload missing or empty: " + str(path))
    return path


def _validated(folder, trainer_rows, worker_rows):
    step = int(folder.name.removeprefix("global_step_"))
    trainers = [
        row
        for row in trainer_rows
        if row.get("event") == "official_checkpoint_complete"
        and row.get("checkpoint") == str(folder)
        and row.get("global_step") == step
    ]
    workers = [
        row
        for row in worker_rows
        if row.get("event") == "official_checkpoint_saved"
        and row.get("path") == str(folder / "actor")
    ]
    if not trainers or not workers:
        raise ValueError("checkpoint has no completed trainer/worker receipts")
    trainer, worker = trainers[-1], workers[-1]
    if (
        worker.get("adapter_export_exact") is not True
        or type(worker.get("optimizer_steps")) is not int
        or worker["optimizer_steps"] < 0
    ):
        raise ValueError("checkpoint actor export has not been validated")
    runtime = worker.get("checkpoint_runtime", {})
    contexts = runtime.get("contexts", [])
    if (
        runtime.get("clone_failures") != []
        or len(contexts) != 1
        or contexts[0].get("export_all_tensors_cpu") is not True
    ):
        raise ValueError("checkpoint has no successful full CPU export receipt")
    files = trainer.get("files")
    if (
        not isinstance(files, list)
        or any(not isinstance(x, str) for x in files)
        or not set(REQUIRED_FILES) <= set(files)
    ):
        raise ValueError("checkpoint lacks its complete model/optimizer/RNG/data inventory")
    inventory = [{"path": name, "bytes": _payload(folder, name).stat().st_size} for name in files]
    return {
        "checkpoint": str(folder),
        "global_step": step,
        "optimizer_steps": worker["optimizer_steps"],
        "inventory": inventory,
        "trainer_receipt": trainer,
        "worker_receipt": worker,
    }


def _gate_reviewed_paths(root, worker_rows):
    path = root / "migration-gate.json"
    if not path.is_file():
        return set()
    gate = json.loads(path.read_text())
    updates = gate.get("updates", [])
    if (
        gate.get("decision") != "pass"
        or gate.get("run_roots", [str(root)]) != [str(root)]
        or len(updates) != 2
        or {row.get("optimizer_steps") for row in updates} != {1, 2}
        or not gate.get("restore_and_generation")
    ):
        return set()
    saved_steps = {
        row["path"]: row.get("optimizer_steps")
        for row in worker_rows
        if row.get("event") == "official_checkpoint_saved" and isinstance(row.get("path"), str)
    }
    reviewed = set()
    for update in updates:
        checkpoint = update.get("checkpoint", {}).get("checkpoint")
        if not isinstance(checkpoint, str) or not _owned(checkpoint, root / "checkpoints"):
            return set()
        step = update["optimizer_steps"]
        saved = saved_steps.get(str(Path(checkpoint) / "actor"))
        if type(step) is not int or type(saved) is not int or step != saved:
            return set()
        # Current audits also record the schedule step. Later zero-variance
        # checkpoints can share this optimizer count but occur at a different step.
        if (
            "global_step" in update
            and Path(checkpoint).name != f"global_step_{update['global_step']}"
        ):
            return set()
        reviewed.add(checkpoint)
    return reviewed


def retain_complete_checkpoints(run_root, checkpoint_root, current_checkpoint):
    """Keep two complete checkpoints across process restarts; never sweep files.

    A current checkpoint without exact export/full-save receipts aborts before
    any deletion. Unlisted/incomplete/foreign directories are never candidates.
    The first two actual-update checkpoint payloads survive until their live
    save/restore/generation gate has read them and recorded a pass.
    """
    import pathlib

    root = pathlib.Path(run_root)
    if (root / "keep-all-checkpoints").exists():
        # Short experiment: keep every checkpoint. The retirement policy bounds
        # disk use over a full epoch and needs the migration-gate review that
        # only the campaign performs, so it is skipped rather than approximated.
        return {
            "retained_complete_checkpoints": sorted(
                str(x) for x in root.parent.rglob("global_step_*")
            ),
            "retirement_skipped": "keep-all-checkpoints marker in run root",
        }

    root = Path(run_root).resolve(strict=True)
    checkpoints = Path(checkpoint_root)
    current = Path(current_checkpoint)
    if (
        checkpoints != root / "checkpoints"
        or checkpoints.is_symlink()
        or checkpoints.resolve() != checkpoints
    ):
        raise ValueError("retention is restricted to this run's own checkpoints directory")
    if not _owned(current, checkpoints):
        raise ValueError("new complete checkpoint is outside the current run")
    trainers, workers = _jsonl(root / "trainer-events.jsonl"), _jsonl(root / "framework.jsonl")
    _validated(current, trainers, workers)  # Mandatory before discovering deletion candidates.
    known = {
        row.get("checkpoint")
        for row in trainers
        if row.get("event") == "official_checkpoint_complete"
    }
    complete, pending, ignored = [], [], []
    for path in sorted(known, key=str):
        if not isinstance(path, str) or not _owned(path, checkpoints):
            continue
        folder = Path(path)
        marker = folder / RETIREMENT_FILE
        if marker.exists():
            if marker.is_symlink():
                raise ValueError("retirement receipt cannot be a symlink")
            retired = json.loads(marker.read_text())
            if retired.get("status") == "retiring":
                pending.append((folder, retired))
            elif retired.get("status") != "retired":
                raise ValueError("unknown checkpoint retirement state")
            continue
        try:
            complete.append(_validated(folder, trainers, workers))
        except (ValueError, OSError) as error:
            ignored.append({"checkpoint": path, "reason": str(error)})
    complete.sort(key=lambda row: row["global_step"])
    if not complete or complete[-1]["checkpoint"] != str(current):
        raise ValueError("retention must follow the newest complete checkpoint")
    kept = complete[-2:]
    kept_paths = {row["checkpoint"] for row in kept}
    reviewed = _gate_reviewed_paths(root, workers)
    retiring = [
        (
            Path(row["checkpoint"]),
            {
                "schema": "coview-checkpoint-retention-v1",
                "at": _now(),
                "status": "retiring",
                "resumable": False,
                "run_root": str(root),
                **row,
                "payload_files": list(RETIRABLE_FILES),
                "retained_complete_checkpoints": sorted(kept_paths),
                "gate_reviewed_before_retirement": row["checkpoint"] in reviewed,
            },
        )
        for row in complete[:-2]
    ]
    # A stopped retirement can be completed after restart, once the two newest
    # successors are revalidated. Do not delete any otherwise incomplete folder.
    retiring += pending
    for folder, retirement in retiring:
        if (
            len(kept) != 2
            or str(folder) in kept_paths
            or folder == current
            or retirement.get("schema") != "coview-checkpoint-retention-v1"
            or retirement.get("run_root") != str(root)
            or retirement.get("checkpoint") != str(folder)
            or retirement.get("payload_files") != list(RETIRABLE_FILES)
            or retirement.get("global_step", -1) >= min(row["global_step"] for row in kept)
        ):
            raise ValueError("retirement requires two newer validated checkpoints in this run")
        # A later zero-variance schedule step may still have optimizer_steps=2.
        # The completed gate releases the initial-update protection globally;
        # those later snapshots need not be the two paths reviewed by the gate.
        if retirement.get("optimizer_steps") in (1, 2) and not reviewed:
            raise RuntimeError(
                "first-two-update checkpoint retirement requires the completed migration gate"
            )
        for name in RETIRABLE_FILES:
            _payload(folder, name, missing_ok=True)
    retired_paths = []
    for folder, retirement in retiring:
        # Durable intent before the first unlink allows a narrowly scoped resume
        # if this process stops during retirement. Original receipts stay intact.
        _write_atomic(folder / RETIREMENT_FILE, retirement)
        removed_bytes = 0
        for name in RETIRABLE_FILES:
            path = _payload(folder, name, missing_ok=True)
            if path.exists():
                removed_bytes += path.stat().st_size
                path.unlink()
        retirement.update(
            status="retired", completed_at=_now(), removed_bytes_this_attempt=removed_bytes
        )
        _write_atomic(folder / RETIREMENT_FILE, retirement)
        retired_paths.append(str(folder))
    result = {
        "at": _now(),
        "policy": "latest_two_validated_complete_checkpoints",
        "new_complete_checkpoint": str(current),
        "kept_complete": sorted(kept_paths),
        "retired": retired_paths,
        "ignored_incomplete": ignored,
        "old_metadata_rng_and_cursor_preserved": True,
        "upstream_pre_save_deletion_disabled": True,
    }
    _write_atomic(root / "checkpoint-retention.json", result)
    return result
