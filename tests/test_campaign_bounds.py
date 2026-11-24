"""Exercise the real campaign state machine with the GPU stages replaced by recorders."""

import json
from pathlib import Path
import sys
import time

from omegaconf import OmegaConf
import pytest

from coview_verl import campaign
from coview_verl.checkpoint_retention import REQUIRED_FILES


def campaign_config(root, target, *, group_size=4, questions=2):
    for split in ("val", "test"):
        (root / f"{split}.jsonl").write_text(json.dumps({"episode_id": split}) + "\n")
    schedule = root / "train-schedule.json"
    schedule.write_text(json.dumps([f"q-{i}" for i in range(target * questions)]))
    method = root / "method-config.json"
    method.write_text(
        json.dumps(
            {
                "training": {
                    "max_updates": target,
                    "group_size": group_size,
                    "questions_per_update": questions,
                }
            }
        )
    )
    return OmegaConf.create(
        {
            "trainer": {
                "total_training_steps": target,
                "resume_mode": "disable",
                "resume_from_path": None,
            },
            "actor_rollout_ref": {
                "actor": {"optim": {"total_training_steps": target}},
                "rollout": {"n": group_size},
                "model": {"path": "/base"},
                "coview": {
                    "output_root": str(root),
                    "config_path": str(method),
                    "deadline_unix": time.time() + 600,
                    "test_manifest": str(root / "test.jsonl"),
                },
            },
            "data": {
                "coview_train_schedule": str(schedule),
                "train_batch_size": questions,
                "val_files": [str(root / "val.jsonl")],
            },
        }
    )


def record_checkpoint(root, step):
    checkpoint = root / "checkpoints" / f"global_step_{step}"
    for name in REQUIRED_FILES:
        path = checkpoint / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test payload")
    with (root / "trainer-events.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "event": "official_checkpoint_complete",
                    "global_step": step,
                    "checkpoint": str(checkpoint),
                }
            )
            + "\n"
        )
    return checkpoint


def invoke(monkeypatch, root, config, *args):
    file = root / "verl-config.yaml"
    OmegaConf.save(config, file)
    monkeypatch.setattr(sys, "argv", ["campaign", "--config", str(file), *args])
    campaign.main()


def test_partial_training_config_cannot_launch_full_campaign(tmp_path, monkeypatch):
    config = campaign_config(tmp_path, 974)
    config.trainer.total_training_steps = 1
    config.actor_rollout_ref.actor.optim.total_training_steps = 1
    monkeypatch.setattr(
        campaign, "run_training_stage", lambda *args: pytest.fail("started a worker")
    )
    with pytest.raises(ValueError, match="coview-verl-train"):
        invoke(monkeypatch, tmp_path, config)


@pytest.mark.parametrize("truncate", [False, True])
def test_launcher_requires_the_whole_schedule_before_detaching(tmp_path, monkeypatch, truncate):
    from coview_verl import launch

    config = campaign_config(tmp_path, 2)
    if truncate:
        config.data.train_max_samples = 2
    else:
        Path(config.data.coview_train_schedule).write_text(json.dumps(["q"] * 6))
    path, log = tmp_path / "config.yaml", tmp_path / "launch.log"
    OmegaConf.save(config, path)
    monkeypatch.setattr(sys, "argv", ["launch", "--config", str(path), "--log", str(log)])
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **kw: pytest.fail("detached worker"))
    with pytest.raises(ValueError, match="full visit schedule"):
        launch.main()
    assert not log.exists()


def test_campaign_with_missing_held_out_manifest_reports_it_before_training(tmp_path, monkeypatch):
    config = campaign_config(tmp_path, 2)
    Path(config.actor_rollout_ref.coview.test_manifest).unlink()
    monkeypatch.setattr(
        campaign, "run_training_stage", lambda *args: pytest.fail("started training")
    )
    with pytest.raises(FileNotFoundError, match="test.jsonl"):
        invoke(monkeypatch, tmp_path, config)


@pytest.mark.parametrize(
    "target,expected,group_size,questions", [(2, [1, 2], 4, 2), (5, [1, 2, 5], 8, 16)]
)
def test_campaign_trains_and_evaluates_at_its_declared_target(
    tmp_path, monkeypatch, target, expected, group_size, questions
):
    config = campaign_config(tmp_path, target, group_size=group_size, questions=questions)
    steps, evaluations = [], []

    def train(stage, root, name, deadline):
        steps.append(stage.trainer.total_training_steps)
        record_checkpoint(root, steps[-1])
        if steps[-1] > 1:
            assert Path(stage.trainer.resume_from_path).name == f"global_step_{steps[-2]}"

    def evaluate(stage, root, name, deadline):
        evaluations.append((name, stage.trainer.resume_from_path, list(stage.data.val_files)))
        folder = Path(stage.actor_rollout_ref.coview.output_root)
        (folder / "validation-metrics.json").write_text(
            json.dumps(
                {
                    "official_validation_finished": True,
                    "manifest": list(stage.data.val_files),
                    "expected_cases": 1,
                    "completed_unique_cases": 1,
                    "episode_ids": ["q"],
                    "correct": 1,
                    "correct_by_episode": {"q": True},
                }
            )
        )

    monkeypatch.setattr(campaign, "run_training_stage", train)
    monkeypatch.setattr(campaign, "run_stage", evaluate)

    def audit(roots, *, group_size, questions_per_update):
        assert roots == [tmp_path]
        assert group_size == config.actor_rollout_ref.rollout.n
        assert questions_per_update == config.data.train_batch_size
        return {"decision": "pass"}

    monkeypatch.setattr("coview_verl.audit.audit_run", audit)
    invoke(monkeypatch, tmp_path, config)
    assert steps == expected
    assert (
        json.loads((tmp_path / "evaluations" / "paired-test.json").read_text())["both_correct"] == 1
    )
    final = str(tmp_path / "checkpoints" / f"global_step_{target}")
    assert evaluations == [
        ("evaluate-base-val", None, [str(tmp_path / "val.jsonl")]),
        ("evaluate-trained-val", final, [str(tmp_path / "val.jsonl")]),
        ("evaluate-base-test", None, [str(tmp_path / "test.jsonl")]),
        ("evaluate-trained-test", final, [str(tmp_path / "test.jsonl")]),
    ]
    assert (
        json.loads((tmp_path / "frozen-final-protocol.json").read_text())["final_checkpoint"]
        == final
    )


def test_incomplete_final_step_never_starts_evaluation(tmp_path, monkeypatch):
    config = campaign_config(tmp_path, 5)
    record_checkpoint(tmp_path, 4)
    monkeypatch.setattr(campaign, "run_stage", lambda *args: pytest.fail("started evaluation"))
    with pytest.raises(RuntimeError, match="5"):
        campaign.evaluate_frozen(config, tmp_path, time.time() + 600)
    assert not (tmp_path / "frozen-final-protocol.json").exists()
    assert not (tmp_path / "evaluations").exists()


@pytest.fixture
def explicit_resume(tmp_path):
    full = OmegaConf.to_container(campaign_config(tmp_path, 5), resolve=True)
    first = OmegaConf.to_container(OmegaConf.create(full), resolve=True)
    first["trainer"]["total_training_steps"] = 1
    checkpoint = record_checkpoint(tmp_path, 4)
    (tmp_path / "migration-gate.json").write_text(
        json.dumps({"decision": "pass", "run_roots": [str(tmp_path)]})
    )
    return full, first, tmp_path, checkpoint


def test_explicit_resume_preserves_original_campaign_endpoint(explicit_resume):
    full, first, root, checkpoint = explicit_resume
    assert campaign.validate_full_resume(full, first, root, checkpoint) == (checkpoint, 4)
    full["trainer"]["total_training_steps"] = 6
    with pytest.raises(ValueError, match="endpoint"):
        campaign.validate_full_resume(full, first, root, checkpoint)


@pytest.mark.parametrize("tail", [b'{"partial":', b'{"event":"update"}', b"broken\n{}\n"])
def test_damaged_receipt_log_blocks_explicit_and_automatic_resume(explicit_resume, tail):
    full, first, root, checkpoint = explicit_resume
    log = root / "trainer-events.jsonl"
    damaged = log.read_bytes() + tail
    log.write_bytes(damaged)
    with pytest.raises(ValueError, match=r"trainer-events\.jsonl:2"):
        campaign.validate_full_resume(full, first, root, checkpoint)
    with pytest.raises(ValueError, match=r"trainer-events\.jsonl:2"):
        campaign.latest_complete_checkpoint(root, 5)
    assert log.read_bytes() == damaged


def test_float_step_receipt_cannot_authorize_resume(explicit_resume):
    full, first, root, checkpoint = explicit_resume
    log = root / "trainer-events.jsonl"
    record = json.loads(log.read_text())
    record["global_step"] = 4.0
    log.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="completion receipt"):
        campaign.validate_full_resume(full, first, root, checkpoint)
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        campaign.latest_complete_checkpoint(root, 5)
