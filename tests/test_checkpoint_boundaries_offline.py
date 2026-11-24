"""Offline state-machine/serialization checks: no optimizer, model forward or API.

The injected update callback changes an integer actor label only. Fake optimizer
state is constructed directly; neither optimizer.step nor production updates run.
"""

import asyncio
from copy import deepcopy
import json
import random
from types import SimpleNamespace

import pytest
import torch

from api_pipeline import grpo_training as trainer
from api_pipeline import hardware, qwen_runtime
from api_pipeline.common import SelectorOperationalError


class FakeModel:
    def __init__(self):
        self.adapter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

    def named_parameters(self):
        return [("adapter", self.adapter)]


class FakeOptimizer:
    def __init__(self, model, step=0):
        self.param_groups = [{"params": [model.adapter], "lr": 0.001}]
        self.state = (
            {}
            if step == 0
            else {
                model.adapter: {
                    "step": torch.tensor(float(step)),
                    "exp_avg": torch.tensor([0.1, 0.2]),
                    "exp_avg_sq": torch.tensor([0.01, 0.04]),
                }
            }
        )

    def state_dict(self):
        return {
            "param_groups": [{"params": [0], "lr": 0.001}],
            "state": {0: deepcopy(next(iter(self.state.values())))} if self.state else {},
        }

    def load_state_dict(self, value):
        self.state = (
            {self.param_groups[0]["params"][0]: deepcopy(value["state"][0])}
            if value["state"]
            else {}
        )

    def step(self, *args, **kwargs):
        raise AssertionError("Optimizer execution is forbidden in these offline checks")


@pytest.fixture(autouse=True)
def forbid_training_or_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Production update/model/GPU execution is forbidden")

    monkeypatch.setattr(qwen_runtime, "update_grpo", forbidden)
    monkeypatch.setattr(qwen_runtime, "make_model", forbidden)
    monkeypatch.setattr(hardware, "memory_metrics", lambda: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", forbidden)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", forbidden)


def cursor(step=1):
    return {
        "updates": step,
        "actor_version": step,
        "epoch": 0,
        "position": step,
        "order": ["q0", "q1"],
        "questions_seen": step,
        "groups_sampled": step,
        "zero_variance_groups": 0,
        "skipped_questions": 0,
        "nonzero_change_steps": step,
        "zero_change_steps": 0,
    }


def fake_adapter_writer(model, processor, path):
    path.mkdir()
    torch.save({"adapter": model.adapter.detach().clone()}, path / "trainable-state.pt")
    (path / "adapter_model.safetensors").write_bytes(b"offline-placeholder-only")
    (path / "adapter_config.json").write_text('{"r": 1}')
    (path / "processor.json").write_text("{}")


def test_atomic_complete_checkpoint_round_trip_without_optimizer_execution(tmp_path, monkeypatch):
    model, state = FakeModel(), cursor()
    optimizer = FakeOptimizer(model, step=1)
    monkeypatch.setattr(qwen_runtime, "save_adapter", fake_adapter_writer)
    compatibility = {"selected_episode_ids": ["q0", "q1"], "local_evidence_mode": "tiles_v3"}
    sampler = random.Random(123)
    path = tmp_path / "checkpoint-00000001"
    trainer.save_checkpoint(model, None, optimizer, path, state, compatibility, sampler)
    marker = json.loads((path / "trainer-state.json").read_text())
    assert marker["checkpoint_complete"] is True
    assert marker["publication"] == "atomic_directory_rename"
    assert set(marker["file_sizes"]) == {
        "trainable-state.pt",
        "adapter_model.safetensors",
        "adapter_config.json",
        "processor.json",
        "trainer-runtime.pt",
    }
    assert not list(tmp_path.glob("*.incomplete"))
    assert json.loads((tmp_path / "latest-checkpoint.json").read_text())["cursor"] == state
    restored_optimizer = FakeOptimizer(model)
    restored = trainer.load_resume(
        path,
        compatibility,
        model,
        restored_optimizer,
        trainer.LoopConfig(max_updates=2, group_size=4),
    )
    assert restored["cursor"] == state
    assert restored["sampler_rng_state"] == sampler.getstate()
    assert restored["restoration_audit"]["new_optimizer_steps"] == 0
    assert float(restored_optimizer.state[model.adapter]["step"]) == 1
    assert torch.equal(restored_optimizer.state[model.adapter]["exp_avg"], torch.tensor([0.1, 0.2]))
    with pytest.raises(FileExistsError):
        trainer.save_checkpoint(model, None, optimizer, path, state, compatibility, sampler)
    with pytest.raises(ValueError, match="incompatible"):
        trainer.load_resume(
            path,
            {**compatibility, "local_evidence_mode": "multi_v2"},
            model,
            FakeOptimizer(model),
            trainer.LoopConfig(max_updates=2),
        )


def test_failed_checkpoint_keeps_previous_boundary_and_incomplete_evidence(tmp_path, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(qwen_runtime, "save_adapter", fake_adapter_writer)
    trainer.save_checkpoint(
        model, None, FakeOptimizer(model), tmp_path / "initial", cursor(0), {}, random.Random(5)
    )
    previous = (tmp_path / "latest-checkpoint.json").read_text()

    def fail(model, processor, path):
        path.mkdir()
        (path / "partial-record.txt").write_text("interrupted serialization")
        raise OSError("disk failure")

    monkeypatch.setattr(qwen_runtime, "save_adapter", fail)
    with pytest.raises(OSError):
        trainer.save_checkpoint(
            model, None, FakeOptimizer(model), tmp_path / "next", cursor(0), {}, random.Random(5)
        )
    assert not (tmp_path / "next").exists()
    assert (tmp_path / "latest-checkpoint.json").read_text() == previous
    assert len(list(tmp_path.glob(".next.*.incomplete/partial-record.txt"))) == 1


def test_missing_runtime_payload_cannot_resume(tmp_path, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(qwen_runtime, "save_adapter", fake_adapter_writer)
    trainer.save_checkpoint(
        model, None, FakeOptimizer(model), tmp_path / "initial", cursor(0), {}, random.Random(5)
    )
    (tmp_path / "initial/trainer-runtime.pt").unlink()
    with pytest.raises(ValueError, match="inventory"):
        trainer.load_resume(
            tmp_path / "initial", {}, model, FakeOptimizer(model), trainer.LoopConfig()
        )


def fake_episodes(count):
    return [
        SimpleNamespace(
            episode_id=f"q{index}", split="train", annotations={"needs_collaboration": 1}
        )
        for index in range(count)
    ]


def limits():
    return SimpleNamespace(group_size=4, grpo_learning_rate=0.001)


def loop(count=4, max_updates=2):
    return trainer.LoopConfig(
        max_updates=max_updates,
        epochs=1,
        group_size=4,
        max_groups_per_question=1,
        shuffle=False,
        checkpoint_every=99,
        advantage_mode="gdpo_two_channel",
        questions_per_update=2,
        train_schedule=[f"q{index}" for index in range(count)],
    )


class FakeRollout:
    def __init__(self, failure=None):
        self.calls, self.failure = 0, failure

    async def __call__(self, backend, helper, episode, settings):
        index = self.calls
        self.calls += 1
        if self.failure and index == self.failure[0]:
            raise self.failure[1]
        score = float(index % 4) / 3
        return SimpleNamespace(
            episode_id=episode.episode_id,
            reward=score,
            actor_version=backend.actor_version,
            extra={
                "contract_valid": True,
                "reward": {
                    "answer_reward": score,
                    "communication_penalty": 0.0,
                    "format_penalty": 0.0,
                    "needs_collaboration": 1,
                    "answer_correct": True,
                    "no_collaboration": True,
                    "collaboration_reward": 0.0,
                },
            },
        )


class FakeBoundarySaver:
    def __init__(self):
        self.calls = []

    def __call__(self, model, processor, optimizer, path, state, compatibility, sampler):
        self.calls.append(
            {"name": path.name, "cursor": deepcopy(state), "sampler": sampler.getstate()}
        )
        return str(path)


def fake_update_callback(calls):
    def update(backend, trajectories, settings, path, group, **kwargs):
        assert len(trajectories) == 8
        calls.append([item.episode_id for item in trajectories])
        backend.actor_version += 1  # Integer state simulation only; no tensors change.
        return {"changed_elements": 0, "offline_fake_callback": True}

    return update


def run_fake(tmp_path, *, rollout=None, synchronization=None, saver=None, count=4, resume=None):
    backend = SimpleNamespace(
        model=object(),
        actor_version=resume["cursor"]["actor_version"] if resume else 0,
        supports_concurrent_generation=True,
    )
    if synchronization:
        backend.synchronize = synchronization
    saver = saver or FakeBoundarySaver()
    calls = []
    result = asyncio.run(
        trainer.train_loop(
            backend,
            None,
            object(),
            fake_episodes(count),
            limits(),
            loop(count),
            tmp_path,
            object(),
            compatibility={},
            rollout=rollout or FakeRollout(),
            updater=fake_update_callback(calls),
            checkpoint_saver=saver,
            resume_state=resume,
        )
    )
    return result, saver, calls


def test_every_fake_committed_update_precedes_sync_even_when_cadence_is_99(tmp_path):
    saver = FakeBoundarySaver()

    async def sync(actor):
        assert saver.calls[-1]["name"] == f"checkpoint-{actor:08d}"
        assert saver.calls[-1]["cursor"]["position"] == actor * 2
        return {"active_rollout_version": actor}

    result, _, calls = run_fake(tmp_path, saver=saver, synchronization=sync)
    assert result["optimizer_steps"] == 2  # Simulated counter; production optimizer is forbidden.
    assert [call["name"] for call in saver.calls] == [
        "initial-checkpoint",
        "checkpoint-00000001",
        "checkpoint-00000002",
        "final-adapter",
    ]
    assert all(len(call) == 8 for call in calls)
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["working_cursor"] == progress["committed_cursor"] == result["cursor"]


@pytest.mark.parametrize("failure_index", [1, 5])
def test_selector_failure_discards_entire_batch_preserves_members_and_continues(
    tmp_path, failure_index
):
    rollout = FakeRollout(
        (failure_index, SelectorOperationalError(reason="timeout", attempts=3, stage="selector"))
    )
    result, saver, calls = run_fake(tmp_path, rollout=rollout)
    assert calls == [["q2"] * 4 + ["q3"] * 4]
    state = result["cursor"]
    assert state["updates"] == 1 and state["skipped_questions"] == 2
    assert state["selector_failed_batches"] == state["selector_failed_groups"] == 1
    assert saver.calls[1]["name"] == "cursor-checkpoint-batch-00000001"
    assert saver.calls[1]["cursor"]["updates"] == 0 and saver.calls[1]["cursor"]["position"] == 2
    rows = [json.loads(line) for line in (tmp_path / "training-log.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["kind"] == "trajectory"]) == 15
    failure = next(row for row in rows if row["kind"] == "trajectory_failure")
    assert failure["J"] is failure["reward"] is None
    discarded = [row for row in rows if row["kind"] == "group"][:2]
    assert all(row["selected"] is False and row["advantages"] is None for row in discarded)


def test_fatal_partial_batch_reports_working_cursor_without_committing_it(tmp_path):
    saver = FakeBoundarySaver()
    with pytest.raises(RuntimeError, match="unexpected"):
        run_fake(tmp_path, saver=saver, rollout=FakeRollout((5, RuntimeError("unexpected"))))
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["committed_cursor"]["position"] == 0
    assert progress["working_cursor"]["position"] == 1
    assert progress["updates"] == 0
    assert [call["name"] for call in saver.calls] == ["initial-checkpoint"]


def test_failed_sync_resumes_committed_actor_and_does_not_reapply_first_batch(tmp_path):
    saver = FakeBoundarySaver()

    async def sync(actor):
        raise RuntimeError("worker sync failed")

    with pytest.raises(RuntimeError, match="sync failed"):
        run_fake(tmp_path / "first", saver=saver, synchronization=sync)
    committed = saver.calls[-1]
    assert committed["name"] == "checkpoint-00000001"
    progress = json.loads((tmp_path / "first/progress.json").read_text())
    assert progress["committed_cursor"]["updates"] == 1
    result, _, calls = run_fake(
        tmp_path / "resumed",
        resume={"cursor": committed["cursor"], "sampler_rng_state": committed["sampler"]},
    )
    assert result["new_optimizer_steps"] == 1
    assert calls == [["q2"] * 4 + ["q3"] * 4]


def test_resume_audit_requires_matching_worker_and_restores_rng_after_startup(tmp_path):
    saved = trainer.capture_rng()
    runtime = {"cursor": cursor(), "rng": saved, "restoration_audit": {"new_optimizer_steps": 0}}
    info = {
        "actual_backend": "vllm",
        "active_rollout_version": 0,
        "active_adapter_route": "actor-1",
    }
    backend = SimpleNamespace(actor_version=1, backend_info=lambda: dict(info))
    with pytest.raises(ValueError, match="synchronized"):
        trainer.complete_resume_backend_audit(backend, runtime, tmp_path)
    info["active_rollout_version"] = 1
    random.random()
    torch.rand(1)
    report = trainer.complete_resume_backend_audit(backend, runtime, tmp_path)
    assert report["rng_restored_after_worker_startup"] is True
    assert random.getstate() == saved["python"]
    assert torch.equal(torch.get_rng_state(), saved["torch"])
    assert (
        json.loads((tmp_path / "resume-audit.json").read_text())[
            "optimizer_steps_executed_by_restore"
        ]
        == 0
    )


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_permanent_selector_http_failure_stops_before_consuming_batch(tmp_path, status):
    saver = FakeBoundarySaver()
    rollout = FakeRollout(
        (5, SelectorOperationalError(reason=f"http_{status}", attempts=1, stage="selector"))
    )
    with pytest.raises(SelectorOperationalError):
        run_fake(tmp_path, saver=saver, rollout=rollout)
    assert rollout.calls == 8
    assert [call["name"] for call in saver.calls] == ["initial-checkpoint"]
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["committed_cursor"]["position"] == progress["committed_cursor"]["updates"] == 0
    assert progress["working_cursor"]["position"] == 1
    rows = [json.loads(line) for line in (tmp_path / "training-log.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["kind"] == "trajectory"]) == 7
    failure = next(row for row in rows if row["kind"] == "trajectory_failure")
    assert failure["reward"] is failure["J"] is None
    assert (
        next(row for row in rows if row["kind"] == "selector_repair_required")["batch_committed"]
        is False
    )


class SelectorOutageRollout(FakeRollout):
    def __init__(self, failed_batches, semantic_invalid_batches=()):
        super().__init__()
        self.failed_batches = set(failed_batches)
        self.semantic_invalid_batches = set(semantic_invalid_batches)

    async def __call__(self, *args):
        index = self.calls
        item = await super().__call__(*args)
        if index // 8 in self.failed_batches and index % 8 == 0:
            raise SelectorOperationalError(reason="http_429", attempts=3, stage="selector")
        if index // 8 in self.semantic_invalid_batches:
            item.extra["training_eligible"] = False
            item.reward = None
        return item


def test_three_consecutive_selector_failed_batches_commit_then_stop(tmp_path):
    saver, rollout = FakeBoundarySaver(), SelectorOutageRollout({0, 1, 2, 3})
    with pytest.raises(RuntimeError, match="persistent selector outage"):
        run_fake(tmp_path, count=8, saver=saver, rollout=rollout)
    assert rollout.calls == 24  # The fourth scheduled batch was never sampled.
    assert saver.calls[-1]["name"] == "cursor-checkpoint-batch-00000003"
    committed = saver.calls[-1]["cursor"]
    assert (
        committed["updates"] == 0 and committed["position"] == committed["skipped_questions"] == 6
    )
    assert (
        committed["consecutive_selector_failed_batches"]
        == committed["selector_failed_batches"]
        == 3
    )
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["working_cursor"] == progress["committed_cursor"] == committed
    rows = [json.loads(line) for line in (tmp_path / "training-log.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["kind"] == "trajectory_failure"]) == 3
    assert not [row for row in rows if row["kind"] in {"update", "update_committed"}]


def test_operationally_successful_semantic_skip_resets_selector_failure_streak(tmp_path):
    result, _, updates = run_fake(
        tmp_path, count=8, rollout=SelectorOutageRollout({0, 2, 3}, semantic_invalid_batches={1})
    )
    assert updates == []
    assert result["cursor"]["selector_failed_batches"] == 3
    assert result["cursor"]["consecutive_selector_failed_batches"] == 2
    assert result["cursor"]["unmeasured_batches"] == 1
    assert result["stop_reason"] == "epochs_exhausted"


def test_selector_outage_streak_survives_resume(tmp_path):
    saver = FakeBoundarySaver()
    with pytest.raises(RuntimeError, match="persistent selector outage"):
        run_fake(tmp_path / "first", count=8, saver=saver, rollout=SelectorOutageRollout({0, 1, 2}))
    prior = saver.calls[2]  # Explicit state after two complete discarded batches.
    assert prior["cursor"]["consecutive_selector_failed_batches"] == 2
    resumed_rollout, resumed_saver = SelectorOutageRollout({0}), FakeBoundarySaver()
    with pytest.raises(RuntimeError, match="persistent selector outage"):
        run_fake(
            tmp_path / "resumed",
            count=8,
            saver=resumed_saver,
            rollout=resumed_rollout,
            resume={"cursor": prior["cursor"], "sampler_rng_state": prior["sampler"]},
        )
    assert resumed_rollout.calls == 8
    assert resumed_saver.calls[-1]["cursor"]["consecutive_selector_failed_batches"] == 3
    assert resumed_saver.calls[-1]["cursor"]["position"] == 6
