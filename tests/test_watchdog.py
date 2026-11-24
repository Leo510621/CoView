import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from coview_verl.checkpoint_integrity import RESTART_FILES
from tools import watchdog


@pytest.fixture(autouse=True)
def enough_space(monkeypatch):
    monkeypatch.setattr(
        "coview_verl.storage.shutil.disk_usage", lambda path: SimpleNamespace(free=32 * 1024**3)
    )


def make_run(root, *, backend="local_vllm", target=3):
    root.mkdir()
    method = root / "method-config.json"
    method.write_text(json.dumps({"selector_backend": backend}))
    config = {
        "trainer": {
            "total_training_steps": target,
            "resume_mode": "auto",
            "resume_from_path": None,
        },
        "actor_rollout_ref": {"coview": {"config_path": str(method), "output_root": str(root)}},
    }
    path = root / "verl-config.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    return path


def checkpoint(root, step):
    folder = root / "checkpoints" / f"global_step_{step}"
    for name in RESTART_FILES:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"payload")
    with (root / "trainer-events.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "event": "official_checkpoint_complete",
                    "checkpoint": str(folder),
                    "global_step": step,
                }
            )
            + "\n"
        )
    return folder


def test_resume_uses_confirmed_checkpoint_and_preserves_base(tmp_path):
    root = tmp_path / "run one"
    path = make_run(root)
    original = path.read_bytes()
    assert watchdog.stage_config(root, 3) == path
    valid = checkpoint(root, 1)
    (root / "checkpoints/global_step_2").mkdir()
    resumed = watchdog.stage_config(root, 3)
    assert resumed != path
    assert OmegaConf.load(resumed).trainer.resume_from_path == str(valid)
    assert path.read_bytes() == original
    checkpoint(root, 3)
    assert watchdog.stage_config(root, 3) is None


def test_partial_history_does_not_restart_from_scratch(tmp_path):
    root = tmp_path / "run"
    make_run(root)
    (root / "checkpoints/global_step_1").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        watchdog.stage_config(root, 3)


def test_low_disk_without_a_prior_receipt_stops_before_launch(tmp_path, monkeypatch):
    root = tmp_path / "run"
    make_run(root)
    monkeypatch.setattr("coview_verl.storage.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="insufficient free space"):
        watchdog.stage_config(root, 3)
    assert (
        json.loads((root / "disk-space-stop.json").read_text())["operation"] == "watchdog restart"
    )


def test_alive_matches_derived_config_of_exact_run(tmp_path):
    root = tmp_path / "run with spaces"
    config = make_run(root)
    proc = tmp_path / "proc"
    pid = proc / "123"
    pid.mkdir(parents=True)
    (pid / "cwd").symlink_to(root)
    path = pid / "cmdline"

    def command(*argv):
        path.write_bytes(b"\0".join(x.encode() for x in argv) + b"\0")

    command("python", "-m", "coview_verl.main", "--config", "resume-from-step-000001-13.yaml")
    assert watchdog.alive(root, proc)
    command(
        "python", "-m", "coview_verl.main", "--config", str(config) + "/../elsewhere/config.yaml"
    )
    assert not watchdog.alive(root, proc)
    command("less", "coview_verl.main", "--config", str(config))
    assert not watchdog.alive(root, proc)


def test_stored_disk_stop_and_unknown_selector_never_spawn(tmp_path, monkeypatch):
    root = tmp_path / "run"
    make_run(root, backend="unexpected")
    monkeypatch.setattr(
        watchdog.subprocess, "Popen", lambda *a, **kw: pytest.fail("spawned trainer")
    )
    (root / "disk-space-stop.json").write_text("{}")
    assert watchdog.main([str(root), "0", "3"]) == 1
    assert (root / "disk-space-stop.json").read_text() == "{}"
    (root / "disk-space-stop.json").rename(root / "acknowledged-disk-stop.json")
    with pytest.raises(ValueError, match="local_vllm"):
        watchdog.stage_config(root, 3)
