"""Recover periodic validation for the exact model restored by verl."""

import json
from pathlib import Path

from .campaign import checkpoint_receipt
from .checkpoint_integrity import MANIFEST
from .provenance import sha256_file


def catch_up_periodic_validation(trainer, checkpoint):
    settings, step = trainer.config.trainer, trainer.global_steps
    freq = settings.get("test_freq", -1)
    if (
        trainer.val_reward_fn is None
        or step <= 0
        or freq <= 0
        or step % freq
        or settings.get("val_only", False)
        or settings.get("val_before_train", True)
    ):
        return

    folder = Path(checkpoint).resolve()
    saved = checkpoint_receipt(folder) or {}
    state_id = saved.get("validation_state_id") or saved.get("sha256sums")
    if not state_id and (folder / MANIFEST).is_file():  # Copied sealed checkpoint.
        state_id = sha256_file(folder / MANIFEST)
    if not state_id and saved.get("at"):  # Historical checkpoints used timestamped receipts.
        state_id = f"{folder}@{saved['at']}"
    root = Path(trainer.config.actor_rollout_ref.coview.output_root)
    report = root / "validation" / f"step-{step:06d}.json"
    try:
        previous = json.loads(report.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        previous = None
    if (
        state_id
        and isinstance(previous, dict)
        and previous.get("validation_state_id") == state_id
        and previous.get("official_validation_finished") is True
        and previous.get("global_step") == step
        and previous.get("manifest") == list(trainer.config.data.val_files)
        and previous.get("completed_unique_cases") == len(trainer.val_dataset) > 0
        and previous.get("expected_cases") == len(trainer.val_dataset)
    ):
        return
    trainer._validate(validation_state_id=state_id)
