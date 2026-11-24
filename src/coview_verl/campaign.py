"""Bounded fresh-start campaign with separate official worker restarts."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


NETWORK_RETRY_SECONDS = 1800


def load_campaign_config(path):
    """A full campaign may evaluate only at the endpoint declared by the method."""
    from omegaconf import OmegaConf

    base = OmegaConf.load(path)
    method_path = Path(base.actor_rollout_ref.coview.config_path)
    target = json.loads(method_path.read_text())["training"]["max_updates"]
    limits = (
        base.trainer.total_training_steps,
        base.actor_rollout_ref.actor.optim.total_training_steps,
    )
    if (
        type(target) is not int
        or target < 2
        or any(type(n) is not int or n != target for n in limits)
    ):
        raise ValueError(
            "Full campaign requires trainer and optimizer step limits equal to the method's "
            "max_updates (at least two for the restore gate). Use coview-verl-train for a bounded stage."
        )
    visits = json.loads(Path(base.data.coview_train_schedule).read_text(encoding="utf-8"))
    questions = base.data.train_batch_size
    sample_limit = base.data.get("train_max_samples", -1)
    if (
        not isinstance(visits, list)
        or type(questions) is not int
        or questions < 1
        or target * questions != len(visits)
        or 0 < sample_limit < len(visits)
    ):
        raise ValueError(
            "Final evaluation requires the full visit schedule: max_updates times train_batch_size "
            "must cover all visits without truncation. Use coview-verl-train for a bounded stage."
        )
    for manifest in (*base.data.val_files, base.actor_rollout_ref.coview.test_manifest):
        if not Path(manifest).is_file():
            raise FileNotFoundError(
                f"Full campaign requires the declared evaluation manifest: {manifest}"
            )
    return base


class StageFailure(RuntimeError):
    def __init__(self, name, code, driver_pid, receipt=None):
        super().__init__(
            f"{name} exited {code}; preserve logs and resume only from a complete checkpoint"
        )
        self.name, self.code, self.driver_pid = name, code, driver_pid
        self.receipt = receipt


def read_failure_receipt(root, driver_pid, started_unix):
    """Accept only this failed driver's fresh machine-readable classification."""
    path = Path(root) / "stage-failure.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
        at = datetime.fromisoformat(value["at"])
        if (
            type(value.get("driver_pid")) is not int
            or value["driver_pid"] != driver_pid
            or at.tzinfo is None
            or at.timestamp() < started_unix
        ):
            return None
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def transient_network_failure(error):
    receipt = error.receipt
    if not isinstance(receipt, dict) or receipt.get("retry_class") != "transient_network":
        return False
    reason = receipt.get("selector_reason")
    if reason in {
        "timeout",
        "transport_error",
        "request_deadline",
        "http_408",
        "http_425",
        "http_429",
    }:
        return True
    return isinstance(reason, str) and re.fullmatch(r"http_5\d\d", reason) is not None


def _checkpoint_receipts(root):
    """Read this run's completion events and verify the log is safe for the next append."""
    records = root / "trainer-events.jsonl"
    receipts = {}
    if not records.is_file():
        return receipts
    with records.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                raise ValueError(
                    f"{records}:{number}: unterminated receipt; repair the log before resuming"
                )
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError(f"{records}:{number}: malformed receipt") from error
            if not isinstance(row, dict):
                raise ValueError(f"{records}:{number}: expected a receipt object")
            step = row.get("global_step")
            if (
                row.get("event")
                not in ("official_checkpoint_save_started", "official_checkpoint_complete")
                or type(step) is not int
            ):
                continue
            raw_path = row.get("checkpoint")
            expected = root / "checkpoints" / f"global_step_{step}"
            if isinstance(raw_path, str) and Path(raw_path).resolve() == expected:
                receipts[step] = row
    return receipts


def latest_complete_checkpoint(root, maximum_step, *, declared_parent_step0=None):
    """Use completion receipts, not a directory name or partially-written file."""
    root = Path(root).resolve()
    receipts = _checkpoint_receipts(root)
    for step in sorted((n for n in receipts if 0 <= n <= maximum_step), reverse=True):
        try:
            return complete_checkpoint(receipts[step]["checkpoint"], receipt=receipts[step]), step
        except ValueError:
            continue
    if declared_parent_step0 is not None:
        path = Path(declared_parent_step0).resolve()
        if path.name != "global_step_0":
            raise ValueError("only the first gate may use its declared parent step-zero checkpoint")
        return complete_checkpoint(path), 0
    raise RuntimeError("transient failure has no complete checkpoint available for safe resume")


def wait_network_retry(deadline, retry_at):
    if retry_at >= deadline:
        raise RuntimeError(
            "the required network retry wait would exceed the original campaign deadline"
        )
    while time.time() < retry_at:
        time.sleep(max(0.0, min(60.0, retry_at - time.time())))


def retry_selector_archive(root, receipt):
    """Only offer the failed run's own saved replies to exact-input matching."""
    value = receipt.get("selector_archive")
    if value is None:
        return None
    archive = Path(value).resolve()
    try:
        archive.relative_to(Path(root).resolve() / "selector-api")
    except ValueError as error:
        raise ValueError("selector replay archive must belong to the failed run") from error
    if not archive.is_dir():
        raise ValueError("declared selector replay archive is unavailable")
    return str(archive)


def run_training_stage(config, root, name, deadline):
    """Retry only classified network failures, at fixed half-hour intervals."""
    working = deepcopy(config)
    attempt_name = name
    target_step = int(config.trainer.total_training_steps)
    parent = (
        config.trainer.resume_from_path
        if name == "gate-first-update" and config.trainer.resume_mode == "resume_path"
        else None
    )
    while True:
        try:
            run_stage(working, root, attempt_name, deadline)
            return
        except StageFailure as error:
            if not transient_network_failure(error):
                raise
            checkpoint, step = latest_complete_checkpoint(
                root, target_step, declared_parent_step0=parent
            )
            if step == target_step:
                # The requested schedule segment is already safely saved.
                # A cleanup failure must not repeat its finished trajectories.
                write_state(
                    root,
                    status="completed_stage_checkpoint_recovered",
                    stage=attempt_name,
                    checkpoint=str(checkpoint),
                    global_step=step,
                    deadline_unix=deadline,
                )
                return
            retry_at = time.time() + NETWORK_RETRY_SECONDS
            if retry_at >= deadline:
                raise RuntimeError(
                    "the required network retry wait would exceed the original campaign deadline"
                )
            write_state(
                root,
                status="waiting_for_transient_network_retry",
                stage=attempt_name,
                failed_driver_pid=error.driver_pid,
                failure=error.receipt,
                checkpoint=str(checkpoint),
                global_step=step,
                retry_after_seconds=NETWORK_RETRY_SECONDS,
                retry_at=datetime.fromtimestamp(retry_at, timezone(timedelta(hours=8))).isoformat(),
                deadline_unix=deadline,
            )
            wait_network_retry(deadline, retry_at)
            # Recheck after the wait. Keep any successful prior API replies
            # available for exact wire+pixel matches; model actions and missing
            # selector results still run normally from the complete checkpoint.
            complete_checkpoint(checkpoint)
            working.trainer.resume_mode = "resume_path"
            working.trainer.resume_from_path = str(checkpoint)
            archive = retry_selector_archive(root, error.receipt)
            if archive is not None:
                from omegaconf import OmegaConf

                OmegaConf.update(
                    working,
                    "actor_rollout_ref.coview.selector_replay_archive",
                    archive,
                    force_add=True,
                )
            attempt_name = name + "-network-retry-" + str(time.time_ns())


def _same_training_protocol(config):
    """Normalize only stage bounds and explicit checkpoint-location controls."""
    value = deepcopy(config)
    for key in ("total_training_steps", "resume_mode", "resume_from_path"):
        value["trainer"].pop(key, None)
    value["actor_rollout_ref"]["actor"]["optim"].pop("total_training_steps", None)
    return value


def checkpoint_receipt(checkpoint):
    """Look up the original saving run, including when restoring into a new evaluation root."""
    path = Path(checkpoint).resolve()
    match = re.fullmatch(r"global_step_(\d+)", path.name)
    if match is None:
        raise ValueError(f"invalid checkpoint directory: {path}")
    return _checkpoint_receipts(path.parent.parent).get(int(match.group(1)))


def complete_checkpoint(checkpoint, *, receipt=None):
    from coview_verl.checkpoint_integrity import inspect_checkpoint

    checkpoint = Path(checkpoint).resolve()
    inspect_checkpoint(
        checkpoint,
        checkpoint_receipt(checkpoint) if receipt is None else receipt,
        verify_payloads=False,
    )
    return checkpoint


def validate_full_resume(config, original_stage, root, checkpoint, *, now=None):
    """Accept only continuation of this already-gated, unevaluated campaign."""
    root, checkpoint = Path(root).resolve(), Path(checkpoint).resolve()
    match = re.fullmatch(r"global_step_(\d+)", checkpoint.name)
    if checkpoint.parent != root / "checkpoints" or match is None:
        raise ValueError("continuation checkpoint must belong to this exact run root")
    step = int(match.group(1))
    target = config["trainer"]["total_training_steps"]
    if target != original_stage["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"]:
        raise ValueError(
            "continuation must retain the campaign endpoint recorded at the first gate"
        )
    if not 2 <= step <= target:
        raise ValueError(
            f"full continuation requires a schedule checkpoint from step 2 through {target}"
        )
    expected = deepcopy(original_stage)
    old_deadline = original_stage["actor_rollout_ref"]["coview"]["deadline_unix"]
    new_deadline = config["actor_rollout_ref"]["coview"]["deadline_unix"]
    if new_deadline != old_deadline:
        extension_path = root / "deadline-extension.json"
        authorization = json.loads(extension_path.read_text()) if extension_path.is_file() else {}
        if (
            authorization.get("authorized_by") != "user"
            or authorization.get("original_deadline_unix") != old_deadline
            or authorization.get("new_deadline_unix") != new_deadline
        ):
            raise ValueError("deadline change must match the recorded user extension")
        expected["actor_rollout_ref"]["coview"]["deadline_unix"] = new_deadline
    if _same_training_protocol(config) != _same_training_protocol(expected):
        raise ValueError("continuation must retain the original method, schedule and configuration")
    deadline = float(config["actor_rollout_ref"]["coview"]["deadline_unix"])
    if (time.time() if now is None else now) >= deadline:
        raise ValueError("the original campaign deadline has expired")
    gate_path = root / "migration-gate.json"
    if not gate_path.is_file():
        raise ValueError("continuation requires the saved successful migration gate")
    gate = json.loads(gate_path.read_text())
    if gate.get("decision") != "pass" or {Path(p).resolve() for p in gate.get("run_roots", [])} != {
        root
    }:
        raise ValueError("migration gate must pass for this exact run root")
    if (
        (root / "evaluations").exists()
        or (root / "frozen-final-protocol.json").exists()
        or any(root.glob("evaluate-*.yaml"))
        or any(root.glob("evaluate-*.log"))
    ):
        raise ValueError(
            "evaluation has already started; preserve incomplete evidence, never repeat final TEST"
        )
    receipt = _checkpoint_receipts(root).get(step)
    if receipt is None or receipt["event"] != "official_checkpoint_complete":
        raise ValueError("checkpoint lacks its recorded official completion receipt")
    complete_checkpoint(checkpoint, receipt=receipt)
    return checkpoint, step


def write_state(root, **fields):
    state = {
        "at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "owner": "Codex",
        "pid": os.getpid(),
        **fields,
    }
    temp = root / "campaign-state.tmp"
    temp.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temp, root / "campaign-state.json")


def run_stage(config, root, name, deadline):
    from omegaconf import OmegaConf

    path = root / (name + ".yaml")
    if path.exists():
        raise FileExistsError("do not silently overwrite an attempted stage")
    OmegaConf.save(config, path, resolve=True)
    with (root / (name + ".log")).open("x") as log:
        started_unix = time.time()
        p = subprocess.Popen(
            [sys.executable, "-m", "coview_verl.main", "--config", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        write_state(
            root,
            status="running",
            stage=name,
            worker_driver_pid=p.pid,
            deadline_unix=deadline,
            config=str(path),
        )
        try:
            code = p.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            raise RuntimeError("bounded campaign wall-time expired")
    if code:
        raise StageFailure(name, code, p.pid, read_failure_receipt(root, p.pid, started_unix))


def evaluate_frozen(base, root, deadline):
    from omegaconf import OmegaConf
    from coview_verl.evaluation import compare_reports

    target = base.trainer.total_training_steps
    final, step = latest_complete_checkpoint(root, target)
    if step != target:
        raise RuntimeError(
            f"final evaluation requires the completed checkpoint at step {target}; found {step}"
        )
    freeze = {
        "final_checkpoint": str(final),
        "base_model": base.actor_rollout_ref.model.path,
        "validation": list(base.data.val_files),
        "test": base.actor_rollout_ref.coview.test_manifest,
        "selection": "predeclared end of fixed schedule; no validation-based checkpoint selection",
        "same_method_config": base.actor_rollout_ref.coview.config_path,
        "test_runs_per_model": 1,
    }
    with (root / "frozen-final-protocol.json").open("x") as stream:
        stream.write(json.dumps(freeze, indent=2) + "\n")
    for split in ("val", "test"):
        for model in ("base", "trained"):
            cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
            folder = root / "evaluations" / (model + "-" + split)
            folder.mkdir(parents=True, exist_ok=False)
            cfg.actor_rollout_ref.coview.output_root = str(folder)
            OmegaConf.update(
                cfg, "actor_rollout_ref.coview.enable_validation", True, force_add=True
            )
            cfg.trainer.val_before_train = True
            OmegaConf.update(cfg, "trainer.val_only", True, force_add=True)
            cfg.trainer.default_local_dir = str(folder / "checkpoints")
            cfg.trainer.validation_data_dir = str(folder / "raw-predictions")
            cfg.trainer.resume_mode = "disable" if model == "base" else "resume_path"
            cfg.trainer.resume_from_path = None if model == "base" else str(final)
            if split == "test":
                cfg.data.val_files = [base.actor_rollout_ref.coview.test_manifest]
            run_stage(cfg, root, "evaluate-" + model + "-" + split, deadline)
        outputs = root / "evaluations"
        reports = [
            json.loads((outputs / f"{model}-{split}" / "validation-metrics.json").read_text())
            for model in ("base", "trained")
        ]
        comparison = compare_reports(*reports)
        (outputs / f"paired-{split}.json").write_text(json.dumps(comparison, indent=2) + "\n")


def continue_full(base, root, checkpoint, deadline):
    from omegaconf import OmegaConf

    original = root / "gate-first-update.yaml"
    if not original.is_file():
        raise ValueError("continuation requires the original immutable first-stage config")
    restored, step = validate_full_resume(
        OmegaConf.to_container(base, resolve=True),
        OmegaConf.to_container(OmegaConf.load(original), resolve=True),
        root,
        checkpoint,
    )
    full = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    full.trainer.resume_mode = "resume_path"
    full.trainer.resume_from_path = str(restored)
    if step < full.trainer.total_training_steps:
        name = "full-fixed-schedule-resume-" + str(time.time_ns())
        run_training_stage(full, root, name, deadline)
    evaluate_frozen(full, root, deadline)


def main():
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--continue-full-from")
    args = parser.parse_args()
    base = load_campaign_config(args.config)
    root = Path(base.actor_rollout_ref.coview.output_root)
    deadline = float(base.actor_rollout_ref.coview.deadline_unix)
    try:
        if args.continue_full_from:
            continue_full(base, root, args.continue_full_from, deadline)
            write_state(
                root,
                status="training_and_frozen_evaluations_finished_pending_review",
                deadline_unix=deadline,
                test_started=True,
            )
            return
        # Gate 1: fixed first batch. A failed first batch may restore the
        # declared complete step-zero checkpoint, preserving actor/RNG/cursor.
        first = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        first.trainer.total_training_steps = 1
        if first.trainer.resume_mode != "disable":
            initial = Path(str(first.trainer.resume_from_path))
            if first.trainer.resume_mode != "resume_path" or initial.name != "global_step_0":
                raise ValueError(
                    "initial migration gate may only restore its declared step-zero checkpoint"
                )
            if not (initial / "data.pt").is_file():
                raise ValueError("declared initial checkpoint has no data cursor")
        run_training_stage(first, root, "gate-first-update", deadline)
        checkpoint = root / "checkpoints" / "global_step_1"
        if not (checkpoint / "data.pt").exists():
            raise RuntimeError("first complete checkpoint not saved")
        # Gate 2: a new OS process/Ray worker restores that complete checkpoint.
        second = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        second.trainer.total_training_steps = 2
        second.trainer.resume_mode = "resume_path"
        second.trainer.resume_from_path = str(checkpoint)
        run_training_stage(second, root, "gate-restored-update", deadline)
        from coview_verl.audit import audit_run

        evidence = audit_run(
            [root],
            group_size=base.actor_rollout_ref.rollout.n,
            questions_per_update=base.data.train_batch_size,
        )
        (root / "migration-gate.json").write_text(json.dumps(evidence, indent=2) + "\n")
        if evidence.get("decision") != "pass":
            raise RuntimeError(
                "actual two-update migration evidence did not pass; see migration-gate.json"
            )
        if base.trainer.total_training_steps > 2:
            full = deepcopy(base)
            full.trainer.resume_mode = "resume_path"
            full.trainer.resume_from_path = str(root / "checkpoints" / "global_step_2")
            run_training_stage(full, root, "full-fixed-schedule", deadline)
        evaluate_frozen(base, root, deadline)
        write_state(
            root,
            status="training_and_frozen_evaluations_finished_pending_review",
            deadline_unix=deadline,
            test_started=True,
        )
    except BaseException as error:
        write_state(
            root,
            status="stopped_at_safe_boundary",
            error_type=type(error).__name__,
            error=str(error),
            deadline_unix=deadline,
        )
        raise


if __name__ == "__main__":
    main()
