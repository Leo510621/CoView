"""Capacity checks and retention for one training run's bulky rollout traces."""

from datetime import datetime, timezone
import errno
import json
from pathlib import Path
import re
import shutil
import sys

from .failure import write_failure_receipt


DEFAULT_MIN_FREE_GIB = 20
DEFAULT_KEEP_STEPS = 5
_CHECKPOINTED = ".coview-checkpointed"
_BULK_DIRS = ("artifacts", "regions", "samples")
_TRAIN_ATTEMPT = re.compile(r"step-([0-9]{6,})-attempt-[0-9]+")


def check_free_space(run_root, destination, step, operation, min_free_gib):
    """Check the filesystem backing the next write, including a new checkpoint directory."""
    if type(min_free_gib) is not int or min_free_gib < 1:
        raise ValueError("min_free_disk_gib must be a positive integer")
    path = Path(destination).resolve()
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    minimum = min_free_gib * 1024**3
    if free >= minimum:
        return
    receipt = {
        "at": datetime.now(timezone.utc).isoformat(),
        "global_step": step,
        "operation": operation,
        "destination": str(destination),
        "free_bytes": free,
        "minimum_free_bytes": minimum,
    }
    try:
        write_failure_receipt(Path(run_root) / "disk-space-stop.json", receipt)
    except OSError:
        # The affected volume can already be full or read-only.
        print("disk-space-stop", json.dumps(receipt), file=sys.stderr, flush=True)
    raise OSError(
        errno.ENOSPC, f"insufficient free space for {operation}: {free} < {minimum}", path
    )


def training_attempt_name(step, nonce):
    return f"step-{step:06d}-attempt-{nonce}"


def mark_checkpointed(attempts):
    """The driver releases only its own attempts after its full checkpoint succeeds."""
    for attempt in attempts:
        (attempt / _CHECKPOINTED).touch(exist_ok=True)


def retire_rollout_payloads(run_root, step, keep_steps):
    """Drop bulky traces only after a covering checkpoint and the retention window."""
    if type(keep_steps) is not int or keep_steps < 1:
        raise ValueError("rollout_keep_steps must be a positive integer")
    cutoff = step - keep_steps - 1
    rollouts = Path(run_root) / "rollouts"
    if cutoff <= 2 or not rollouts.exists():
        return []
    if rollouts.is_symlink():
        raise ValueError(f"refusing to retire through rollout symlink {rollouts}")
    retired = []
    for attempt in sorted(rollouts.glob("step-*-attempt-*")):
        match = _TRAIN_ATTEMPT.fullmatch(attempt.name)
        if not match or not 2 < int(match[1]) <= cutoff or attempt.is_symlink():
            continue
        marker = attempt / _CHECKPOINTED
        if not marker.is_file() or marker.is_symlink() or (attempt / "keep-rollout").exists():
            continue
        bulk = [attempt / name for name in _BULK_DIRS]
        if any(path.is_symlink() for path in bulk):
            raise ValueError(f"refusing to retire a symlink in {attempt}")
        for path in bulk:
            if path.exists():
                shutil.rmtree(path)
        # The ready marker survives interruption, so a retry can finish partial removal.
        marker.rename(attempt / "rollout-payloads-retired")
        retired.append(attempt.name)
    return retired
