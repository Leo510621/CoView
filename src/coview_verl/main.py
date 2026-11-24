"""CoView recipe: official verl TaskRunner and unchanged RayPPOTrainer.fit."""

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import ray
import torch
from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
from coview_verl.evaluation import answer_correct


def record(config, event, **fields):
    root = Path(config.actor_rollout_ref.coview.output_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "trainer-events.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    "event": event,
                    "pid": os.getpid(),
                    **fields,
                }
            )
            + "\n"
        )


def stratified_validation(manifest, rows, sentinel):
    """One pass split by needs_collaboration, plus the planner's picks on collaboration questions.

    Picks are read as the sentinel reads them (None = invalid contract). The partner rate is
    conditional on picking a collaborator; its chance level is a uniform pick from the offered
    menu. The sentinel's example-collaborator rate is repeated next to its two base rates.
    """
    from coview_verl.sentinel import _choice, _needs_collaboration

    by_id = {row["episode_id"]: row for row in manifest}

    def real(value):
        return None if isinstance(value, float) and value != value else value

    split = {}
    for name, flag in (("local", False), ("collaboration", True)):
        part = [row for row in rows if _needs_collaboration(by_id[row["episode_id"]]) is flag]
        correct = sum(answer_correct(row["extra"]) for row in part)
        split[name] = {
            "n": len(part),
            "correct": correct,
            "accuracy": correct / len(part) if part else None,
        }
    picks = [
        (by_id[row["episode_id"]], _choice(row))
        for row in rows
        if _needs_collaboration(by_id[row["episode_id"]])
    ]
    named = [(question, pick) for question, pick in picks if pick not in (None, "NONE")]
    partner = sum(
        pick == question["annotations"].get("official_partner") for question, pick in named
    )
    metrics = sentinel["metrics"]
    split["collaboration"].update(
        {
            "picked_a_collaborator": len(named),
            "picked_none": sum(pick == "NONE" for _, pick in picks),
            "invalid_contract": sum(pick is None for _, pick in picks),
            "picked_official_partner": partner,
            "picked_official_partner_rate_given_pick": partner / len(named) if named else None,
            "partner_chance_uniform_menu_given_pick": (
                sum(1 / len(question["collaborators"]) for question, _ in named) / len(named)
                if named
                else None
            ),
            "example_collaborator": sentinel["example_collaborator"],
            **{
                key: real(metrics[key])
                for key in (
                    "example_collaborator_rate",
                    "example_collaborator_label_base_rate",
                    "example_collaborator_menu_base_rate",
                )
            },
        }
    )
    return split


def fused_anchor_correction(coview, correction):
    """The IS config the worker's fused pi_old anchor recomputes per update row.

    The fused anchor is the only path, so every run needs this. A config that
    still names a removed separate-recompute mode was built for other numerics,
    and a batch-level correction cannot be recomputed per row; both are refused.
    """
    from omegaconf import OmegaConf

    if coview.get("old_log_prob_anchor", "fused") != "fused":
        raise ValueError("old_log_prob_anchor was removed; only the fused anchor exists")
    if (
        correction is None
        or correction.get("bypass_mode")
        or correction.get("rollout_is") is None
        or correction.get("rollout_rs") is not None
        or correction.get("rollout_token_veto_threshold") is not None
        or correction.get("rollout_is_batch_normalize")
    ):
        raise ValueError(
            "fused old_log_prob needs decoupled, rejection-free, per-row IS correction"
        )
    return (
        OmegaConf.to_container(correction, resolve=True)
        if not isinstance(correction, dict)
        else dict(correction)
    )


class CoViewTrainer(RayPPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._uncheckpointed_attempts = []
        self._last_validation_state = (None, None)
        from omegaconf import open_dict

        # Upstream retention is process-local and may delete before the new
        # checkpoint has been validated. Our receipt-based retention runs only
        # after the full actor + optimizer + RNG + data save succeeds.
        with open_dict(self.config.trainer):
            self.config.trainer.max_actor_ckpt_to_keep = None
            self.config.trainer.remove_previous_ckpt_in_save = False
        coview = self.config.actor_rollout_ref.coview
        with open_dict(coview):
            coview.rollout_correction = fused_anchor_correction(
                coview, self.config.algorithm.get("rollout_correction")
            )
        if not self.config.actor_rollout_ref.coview.get("enable_validation", False):
            self.val_reward_fn = None

    def _cursor(self):
        """The official dataloader position that data.pt saves and restores."""
        state = self.train_dataloader.state_dict()
        return {
            "batches_yielded": state.get("_num_yielded"),
            "sampler_yielded": state.get("_sampler_iter_yielded"),
            "state_sha256": hashlib.sha256(
                json.dumps(state, sort_keys=True, default=repr).encode()
            ).hexdigest(),
        }

    def _check_train_cursor(self, batch):
        """Step s must read exactly schedule visits (s-1)*B .. s*B-1, also after a resume."""
        extra = batch.non_tensor_batch.get("extra_info")
        if extra is None or any(row.get("split") != "train" for row in extra):
            return False
        size = int(self.config.data.train_batch_size)
        visits = [int(row["visit_index"]) for row in extra]
        expected = list(range((self.global_steps - 1) * size, self.global_steps * size))
        if visits != expected:
            raise RuntimeError(
                f"step {self.global_steps} read schedule visits {visits[:3]}..., "
                f"expected {expected[0]}..{expected[-1]}"
            )
        record(
            self.config,
            "train_batch_cursor",
            global_step=self.global_steps,
            first_visit=visits[0],
            last_visit=visits[-1],
            episode_ids=[row["episode_id"] for row in extra],
        )
        return True

    def _get_gen_batch(self, batch):
        from coview_verl.storage import (
            DEFAULT_KEEP_STEPS,
            DEFAULT_MIN_FREE_GIB,
            check_free_space,
            retire_rollout_payloads,
            training_attempt_name,
        )

        deadline = float(self.config.actor_rollout_ref.coview.deadline_unix)
        if time.time() >= deadline:
            raise RuntimeError("CoView campaign reached its declared wall-time deadline")
        policy = self.config.actor_rollout_ref.coview
        root = Path(policy.output_root)
        check_free_space(
            root,
            root,
            self.global_steps,
            "rollout",
            policy.get("min_free_disk_gib", DEFAULT_MIN_FREE_GIB),
        )
        training = self._check_train_cursor(batch)
        result = super()._get_gen_batch(batch)
        if training:
            retired = retire_rollout_payloads(
                root,
                self.global_steps,
                policy.get("rollout_keep_steps", DEFAULT_KEEP_STEPS),
            )
            if retired:
                record(
                    self.config,
                    "rollout_payloads_retired",
                    global_step=self.global_steps,
                    attempts=retired,
                )
            nonce = time.time_ns()
            result.meta_info["coview_attempt_ns"] = nonce
            self._uncheckpointed_attempts.append(
                root / "rollouts" / training_attempt_name(self.global_steps, nonce)
            )
        # Synchronous upstream rollout normally has no use for uid; our
        # two-stage environment must retain the same-question grouping.
        if "uid" in batch.non_tensor_batch:
            result.non_tensor_batch["uid"] = batch.non_tensor_batch["uid"].copy()
        return result

    def _load_checkpoint(self):
        resume_path = self.config.trainer.get("resume_from_path")
        explicit_restore = self.config.trainer.resume_mode == "resume_path"
        if explicit_restore and not (Path(resume_path) / "data.pt").is_file():
            raise RuntimeError("declared complete checkpoint has no data cursor")
        result = super()._load_checkpoint()
        if (
            self.global_steps == 0
            and not explicit_restore
            and not self.config.trainer.get("val_only", False)
        ):
            # Persist base actor, optimizer/RNG and initial schedule cursor before
            # the first external request. A failed first batch is resumable.
            self._save_checkpoint()
        cursor, saved_cursor = self._cursor(), None
        if explicit_restore:
            saved = torch.load(Path(resume_path) / "data.pt", weights_only=False)
            saved_cursor = {
                "batches_yielded": saved.get("_num_yielded"),
                "sampler_yielded": saved.get("_sampler_iter_yielded"),
            }
            if (cursor["batches_yielded"], cursor["sampler_yielded"]) != (
                saved_cursor["batches_yielded"],
                saved_cursor["sampler_yielded"],
            ):
                raise RuntimeError("restored dataloader cursor differs from the checkpoint data.pt")
            if cursor["batches_yielded"] != self.global_steps:
                raise RuntimeError("restored cursor does not sit at the restored global step")
        record(
            self.config,
            "official_restore_complete",
            global_step=self.global_steps,
            official_trainloader_restore=explicit_restore or bool(self.global_steps > 0),
            restored_from=str(resume_path) if explicit_restore else None,
            cursor=cursor,
            saved_cursor=saved_cursor,
            next_visit=self.global_steps * int(self.config.data.train_batch_size),
        )
        if explicit_restore or self.global_steps > 0:
            from coview_verl.validation_resume import catch_up_periodic_validation

            checkpoint = (
                resume_path
                if explicit_restore
                else (
                    Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
                )
            )
            catch_up_periodic_validation(self, checkpoint)
        return result

    def _validate(self, *, validation_state_id=None):
        root = Path(self.config.actor_rollout_ref.coview.output_root)
        # Only this pass's attempts: a training run holds earlier passes and steps.
        before = set((root / "rollouts").glob("validation-*"))
        started = time.time()
        metrics = super()._validate()
        seconds = time.time() - started
        attempts = sorted(set((root / "rollouts").glob("validation-*")) - before)
        from coview_verl.data import read_canonical_manifest
        from coview_verl.sentinel import collaborator_sentinel

        manifest = [
            row for path in self.config.data.val_files for row in read_canonical_manifest(path)
        ]
        expected = [row["episode_id"] for row in manifest]
        rows = [
            json.loads(line)
            for attempt in attempts
            for line in (attempt / "trajectories.jsonl").read_text().splitlines()
            if line.strip()
        ]
        completed = [row["episode_id"] for row in rows]
        if (
            len(completed) != len(expected)
            or len(set(completed)) != len(expected)
            or set(completed) != set(expected)
        ):
            raise RuntimeError("evaluation raw rows do not exactly cover the fixed manifest")
        outcomes = {row["episode_id"]: answer_correct(row["extra"]) for row in rows}
        correct = sum(outcomes.values())
        sentinel = collaborator_sentinel(manifest, rows)
        metrics.update({"val-sentinel/" + key: value for key, value in sentinel["metrics"].items()})
        validation_state_id = validation_state_id or uuid4().hex
        text = (
            json.dumps(
                {
                    "metrics": metrics,
                    "validation_state_id": validation_state_id,
                    "manifest": list(self.config.data.val_files),
                    "expected_cases": len(self.val_dataset),
                    "global_step": self.global_steps,
                    "completed_unique_cases": len(completed),
                    "episode_ids": completed,
                    "correct_by_episode": outcomes,
                    "correct": correct,
                    "accuracy": correct / len(completed),
                    "seconds": seconds,
                    "attempts": [str(a) for a in attempts],
                    "collaborator_sentinel": sentinel,
                    "official_validation_finished": True,
                },
                indent=2,
            )
            + "\n"
        )
        (root / "validation-metrics.json").write_text(text)
        # This pass's split next to validation-metrics.json, and one line per pass for the curve.
        strata = {
            "validation_state_id": validation_state_id,
            "global_step": self.global_steps,
            "seconds": seconds,
            "cases": len(completed),
            "correct": correct,
            "accuracy": correct / len(completed),
            **stratified_validation(manifest, rows, sentinel),
        }
        (root / "validation-stratified-pass.json").write_text(json.dumps(strata, indent=2) + "\n")
        with (root / "validation-curve.jsonl").open("a") as stream:
            stream.write(json.dumps(strata, sort_keys=True) + "\n")
        record(
            self.config,
            "validation_complete",
            validation_state_id=validation_state_id,
            global_step=self.global_steps,
            seconds=seconds,
            accuracy=correct / len(completed),
            cases=len(completed),
            sentinel=sentinel["metrics"],
        )
        # Only the per-step file commits this pass. A restart may see partial summaries.
        destination = root / "validation" / f"step-{self.global_steps:06d}.json"
        destination.parent.mkdir(exist_ok=True)
        stage = destination.with_suffix(f".{os.getpid()}.tmp")
        stage.write_text(text, encoding="utf-8")
        os.replace(stage, destination)
        self._last_validation_state = (self.global_steps, validation_state_id)
        return metrics

    def _save_checkpoint(self):
        from coview_verl.checkpoint_integrity import seal_checkpoint
        from coview_verl.checkpoint_retention import retain_complete_checkpoints
        from coview_verl.storage import DEFAULT_MIN_FREE_GIB, check_free_space, mark_checkpointed

        policy = self.config.actor_rollout_ref.coview
        check_free_space(
            policy.output_root,
            self.config.trainer.default_local_dir,
            self.global_steps,
            "checkpoint",
            policy.get("min_free_disk_gib", DEFAULT_MIN_FREE_GIB),
        )

        folder = (
            Path(self.config.trainer.default_local_dir).resolve()
            / f"global_step_{self.global_steps}"
        )
        record(
            self.config,
            "official_checkpoint_save_started",
            global_step=self.global_steps,
            checkpoint=str(folder),
        )
        result = super()._save_checkpoint()
        files, digest = seal_checkpoint(folder)
        validated_step, state_id = self._last_validation_state
        record(
            self.config,
            "official_checkpoint_complete",
            global_step=self.global_steps,
            checkpoint=str(folder),
            files=files,
            sha256sums=digest,
            validation_state_id=state_id if validated_step == self.global_steps else None,
            cursor=self._cursor(),
        )
        # A short experiment keeps every checkpoint: the retirement policy exists
        # to bound disk use over a full epoch and otherwise requires the
        # migration-gate review that only the campaign performs.
        if (Path(policy.output_root) / "keep-all-checkpoints").exists():
            record(
                self.config,
                "checkpoint_retention_skipped",
                reason="keep-all-checkpoints marker in run root",
            )
        else:
            retention = retain_complete_checkpoints(
                self.config.actor_rollout_ref.coview.output_root,
                self.config.trainer.default_local_dir,
                folder,
            )
            record(self.config, "checkpoint_retention_complete", **retention)
        mark_checkpointed(self._uncheckpointed_attempts)
        self._uncheckpointed_attempts.clear()
        return result


class CoViewTaskRunner(TaskRunner):
    def add_actor_rollout_worker(self, config):
        from coview_verl.worker import CoViewWorker
        from verl.single_controller.ray import RayWorkerGroup

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(CoViewWorker)
        return CoViewWorker, RayWorkerGroup

    def run(self, config):
        from coview_verl.runtime import install_processor_profile
        from coview_verl.reward import register_with_verl
        from coview_verl.advantages import install_verl_advantage_bridge
        import verl.trainer.main_ppo

        install_processor_profile()
        register_with_verl()
        install_verl_advantage_bridge()
        # Official TaskRunner uses its module's trainer constructor; the
        # subclass keeps fit/optimizer orchestration completely upstream.
        verl.trainer.main_ppo.RayPPOTrainer = CoViewTrainer
        return super().run(config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    from omegaconf import OmegaConf

    config = OmegaConf.load(args.config)
    try:
        from coview_verl.provenance import write_launch_snapshot

        manifest = write_launch_snapshot(OmegaConf.to_container(config, resolve=True), args.config)
        print(
            "provenance:",
            json.dumps({k: manifest[k] for k in ("snapshot", "seeds", "schedule")}),
            flush=True,
        )
        OmegaConf.update(config, "actor_rollout_ref.coview.driver_pid", os.getpid(), force_add=True)
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(CoViewTaskRunner))
    except BaseException as error:
        from coview_verl.failure import record_stage_failure

        try:
            record_stage_failure(config.actor_rollout_ref.coview.output_root, os.getpid(), error)
        except OSError as receipt_error:
            import sys

            print(f"Could not persist stage failure: {receipt_error}", file=sys.stderr, flush=True)
        raise
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
