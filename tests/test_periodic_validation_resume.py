import json
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from coview_verl.validation_resume import catch_up_periodic_validation


def trainer(root, step=120, **overrides):
    settings = {"test_freq": 40, "val_before_train": False, "val_only": False, **overrides}
    config = OmegaConf.create(
        {
            "trainer": settings,
            "data": {"val_files": ["val.jsonl"]},
            "actor_rollout_ref": {"coview": {"output_root": str(root)}},
        }
    )
    calls = []
    return SimpleNamespace(
        config=config,
        global_steps=step,
        val_reward_fn=True,
        val_dataset=[1, 2],
        _validate=lambda **kwargs: calls.append(kwargs),
        calls=calls,
    )


def checkpoint(root, step, identity):
    path = root / "checkpoints" / f"global_step_{step}"
    path.mkdir(parents=True, exist_ok=True)
    with (root / "trainer-events.jsonl").open("a") as out:
        out.write(
            json.dumps(
                {
                    "event": "official_checkpoint_complete",
                    "checkpoint": str(path),
                    "global_step": step,
                    "validation_state_id": identity,
                    "at": "saved",
                }
            )
            + "\n"
        )
    return path


def pass_record(root, step, identity):
    path = root / "validation" / f"step-{step:06d}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "official_validation_finished": True,
                "global_step": step,
                "validation_state_id": identity,
                "manifest": ["val.jsonl"],
                "completed_unique_cases": 2,
                "expected_cases": 2,
            }
        )
    )
    return path


def test_missing_validation_runs_only_on_exact_restored_model(tmp_path):
    t = trainer(tmp_path)
    saved = checkpoint(tmp_path, 120, "step120-state-a")
    catch_up_periodic_validation(t, saved)
    assert t.calls == [{"validation_state_id": "step120-state-a"}]
    pass_record(tmp_path, 120, "step120-state-a")
    catch_up_periodic_validation(t, saved)
    assert len(t.calls) == 1
    checkpoint(tmp_path, 120, "step120-after-rewind")
    catch_up_periodic_validation(t, saved)
    assert t.calls[-1] == {"validation_state_id": "step120-after-rewind"}


@pytest.mark.parametrize(
    "step,settings",
    [
        (113, {}),
        (0, {}),
        (120, {"test_freq": -1}),
        (120, {"val_before_train": True}),
        (120, {"val_only": True}),
    ],
)
def test_no_catchup_from_another_step_or_during_final_evaluation(tmp_path, step, settings):
    t = trainer(tmp_path, step, **settings)
    catch_up_periodic_validation(t, None)
    assert not t.calls


@pytest.mark.parametrize("damage", ["truncated", "wrong_manifest", "missing_cases", "unlinked"])
def test_incomplete_or_unlinked_results_are_remeasured(tmp_path, damage):
    t = trainer(tmp_path)
    saved = checkpoint(tmp_path, 120, "state-a")
    report = pass_record(tmp_path, 120, "state-a")
    if damage == "truncated":
        report.write_text("{")
    else:
        previous = json.loads(report.read_text())
        if damage == "wrong_manifest":
            previous["manifest"] = ["some-other-val.jsonl"]
        elif damage == "missing_cases":
            previous["completed_unique_cases"] = 1
        elif damage == "unlinked":
            previous.pop("validation_state_id")
        report.write_text(json.dumps(previous))
    catch_up_periodic_validation(t, saved)
    assert t.calls == [{"validation_state_id": "state-a"}]


def test_historical_completion_can_link_a_fresh_pass_on_resume(tmp_path):
    t = trainer(tmp_path)
    saved = checkpoint(tmp_path, 120, None)
    pass_record(tmp_path, 120, None)
    catch_up_periodic_validation(t, saved)
    identity = t.calls[0]["validation_state_id"]
    assert identity
    pass_record(tmp_path, 120, identity)
    catch_up_periodic_validation(t, saved)
    assert len(t.calls) == 1
