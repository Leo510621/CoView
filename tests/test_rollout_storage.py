import json
from types import SimpleNamespace

import pytest

from coview_verl import storage


def attempt(root, step, *, checkpointed=True, prefix="step", suffix=17):
    path = root / "rollouts" / f"{prefix}-{step:06d}-attempt-{suffix}"
    path.mkdir(parents=True)
    for name in ("artifacts", "regions", "samples"):
        (path / name).mkdir()
        (path / name / "payload").write_bytes(b"payload")
    (path / "trajectories.jsonl").write_text('{"answer":"A"}\n')
    if checkpointed:
        storage.mark_checkpointed([path])
    return path


def test_rotation_only_removes_consumed_checkpointed_training_payloads(tmp_path):
    paths = [attempt(tmp_path, step) for step in range(1, 12)]
    pinned = paths[3]
    (pinned / "keep-rollout").touch()
    failed = attempt(tmp_path, 3, checkpointed=False, suffix=18)
    validation = attempt(tmp_path, 3, prefix="validation-step")
    # At step 10, five prior steps are protected. Step 4 is pinned.
    removed = storage.retire_rollout_payloads(tmp_path, 10, 5)
    assert removed == [paths[2].name]
    for path in [*paths[:2], *paths[3:], failed, validation]:
        assert (path / "artifacts" / "payload").is_file()
    assert (paths[2] / "trajectories.jsonl").is_file()
    assert all(not (paths[2] / n).exists() for n in ("artifacts", "regions", "samples"))
    assert storage.retire_rollout_payloads(tmp_path, 10, 5) == []


def test_rotation_rejects_symlinks_and_preserves_foreign_payloads(tmp_path):
    root = tmp_path / "run"
    outside = attempt(tmp_path / "foreign", 3)
    path = attempt(root, 4)
    (root / "rollouts" / outside.name).symlink_to(outside, target_is_directory=True)
    payload = path / "artifacts"
    (payload / "payload").unlink()
    payload.rmdir()
    payload.symlink_to(outside / "artifacts", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        storage.retire_rollout_payloads(root, 12, 5)
    assert (outside / "artifacts" / "payload").is_file()


def test_interrupted_rotation_is_retryable(tmp_path, monkeypatch):
    path = attempt(tmp_path, 3)
    real_remove = storage.shutil.rmtree

    def remove(directory):
        if directory.name == "regions":
            raise OSError("interrupted removal")
        real_remove(directory)

    with monkeypatch.context() as mock:
        mock.setattr(storage.shutil, "rmtree", remove)
        with pytest.raises(OSError, match="interrupted removal"):
            storage.retire_rollout_payloads(tmp_path, 10, 5)
    assert not (path / "artifacts").exists()
    assert (path / "regions").exists()
    assert storage.retire_rollout_payloads(tmp_path, 10, 5) == [path.name]
    assert (path / "rollout-payloads-retired").is_file()
    assert (path / "trajectories.jsonl").is_file()


def test_low_space_receipt_and_exact_threshold(tmp_path, monkeypatch):
    available = 20 * 1024**3
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=available))
    storage.check_free_space(tmp_path, tmp_path, 7, "rollout", 20)
    available -= 1
    with pytest.raises(OSError, match="insufficient free space"):
        storage.check_free_space(tmp_path, tmp_path / "new-checkpoint-folder", 7, "checkpoint", 20)
    receipt = json.loads((tmp_path / "disk-space-stop.json").read_text())
    assert receipt["global_step"] == 7
    assert receipt["free_bytes"] == available
    assert receipt["minimum_free_bytes"] == 20 * 1024**3
    assert receipt["operation"] == "checkpoint"


def test_full_or_read_only_volume_preserves_stop_reason(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    # A read-only/unwritable run root cannot publish the receipt.
    unusable = tmp_path / "output"
    unusable.write_text("occupied")
    with pytest.raises(OSError, match="insufficient free space"):
        storage.check_free_space(unusable, tmp_path, 3, "rollout", 20)
    assert "disk-space-stop" in capsys.readouterr().err
