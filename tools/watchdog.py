#!/usr/bin/env python3
"""Supervise one standalone Linux training stage using its checkpoint completion records.

Usage: watchdog.py <run-root> <gpu-index> <max-steps>

A disk-space-stop.json receipt stops the supervisor. After freeing space,
archive that receipt under another name and explicitly restart the watchdog.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

POLL_SECONDS = 60
MAX_RESTARTS = 40
NO_PROGRESS_LIMIT = 40  # 40 quiet polls = 40 min, about 3x one optimizer step
SOURCE = Path(__file__).resolve().parents[1]


def record(run, **fields):
    fields["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with (run / "watchdog.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(fields, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress(run):
    """(updates recorded, highest optimizer step) for this run directory.

    The update count, not the step number, detects a stall: a restart replays
    steps that are already in the ledger, so the maximum step stops moving even
    while the trainer is working.
    """
    path = run / "framework.jsonl"
    if not path.is_file():
        return 0, 0
    updates = 0
    best = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "actual_optimizer_update":
            updates += 1
            step = event.get("optimizer_steps")
            if isinstance(step, int) and step > best:
                best = step
    return updates, best


def alive(run, proc_root=Path("/proc")):
    """Read real argv boundaries, including paths with spaces and relative configs."""
    if not proc_root.is_dir():
        raise RuntimeError("the CoView training watchdog requires Linux procfs")
    for pid in proc_root.iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            raw = (pid / "cmdline").read_bytes()
            if b"coview" not in raw:
                continue
            args = [os.fsdecode(arg) for arg in raw.rstrip(b"\0").split(b"\0")]
            modules = {"coview_verl.main", "coview_verl.campaign"}
            is_module = any(a == "-m" and b in modules for a, b in zip(args, args[1:]))
            if not is_module and not any(Path(arg).name == "coview-verl-train" for arg in args[:2]):
                continue
            for index, arg in enumerate(args):
                if arg.startswith("--config="):
                    path = Path(arg.split("=", 1)[1])
                elif arg == "--config" and index + 1 < len(args):
                    path = Path(args[index + 1])
                else:
                    continue
                if not path.is_absolute():
                    path = (pid / "cwd").resolve(strict=True) / path
                if path.resolve().parent == run:
                    return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def stage_config(run, max_steps):
    from omegaconf import OmegaConf
    from coview_verl.campaign import latest_complete_checkpoint
    from coview_verl.resume import resume_stage
    from coview_verl.storage import DEFAULT_MIN_FREE_GIB, check_free_space

    path = run / "verl-config.yaml"
    base = OmegaConf.load(path)
    policy = base.actor_rollout_ref.coview
    if Path(policy.output_root).resolve() != run or base.trainer.total_training_steps != max_steps:
        raise ValueError("watchdog run and max-steps must match the stage configuration")
    method = json.loads(Path(policy.config_path).read_text(encoding="utf-8"))
    if method.get("selector_backend") != "local_vllm":
        raise ValueError("the training watchdog supports selector_backend=local_vllm")
    has_history = any((run / name).exists() for name in ("trainer-events.jsonl", "framework.jsonl"))
    step = None
    if has_history or any((run / "checkpoints").glob("*")) or any((run / "rollouts").glob("*")):
        _, step = latest_complete_checkpoint(run, max_steps)
        if step == max_steps:
            return None
    check_free_space(
        run, run, step, "watchdog restart", policy.get("min_free_disk_gib", DEFAULT_MIN_FREE_GIB)
    )
    if step is None:
        return path
    return Path(resume_stage(run)["config"])


def launch(run, gpu, config):
    log = run / f"watchdog-resume-{time.time_ns()}.log"
    env = {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "RAY_memory_monitor_refresh_ms": "0",
        "RAY_memory_usage_threshold": "0.98",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "WANDB_MODE": "offline",
        "WANDB_DIR": str(run / "metrics"),
        "WANDB_SILENT": "true",
        "RAY_TMPDIR": f"/tmp/ray-{run.name}",
        "PYTHONPATH": str(SOURCE / "src"),
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/home/news1"),
    }
    with log.open("xb") as handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "coview_verl.main", "--config", str(config)],
            cwd=str(SOURCE),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return process.pid, log


def supervise(run, gpu, max_steps):
    record(run, event="watchdog_started", gpu=gpu, max_steps=max_steps, pid=os.getpid())
    restarts = 0
    quiet = 0
    last_updates, _ = progress(run)
    while True:
        updates, step = progress(run)
        if (run / "disk-space-stop.json").exists():
            record(run, event="stop", reason="disk-space-stop.json", optimizer_steps=step)
            return 1
        if alive(run):
            if updates > last_updates:
                quiet = 0
                last_updates = updates
            else:
                quiet += 1
                if quiet == NO_PROGRESS_LIMIT:
                    record(
                        run,
                        event="no_progress",
                        optimizer_steps=step,
                        polls=quiet,
                        note="trainer alive but no new step",
                    )
            time.sleep(POLL_SECONDS)
            continue
        config = stage_config(run, max_steps)
        if config is None:
            record(run, event="finished", checkpoint_step=max_steps, optimizer_steps=step)
            return 0
        if restarts >= MAX_RESTARTS:
            record(run, event="stop", reason="restart budget exhausted", optimizer_steps=step)
            return 1
        restarts += 1
        pid, log = launch(run, gpu, config)
        record(
            run,
            event="restart",
            attempt=restarts,
            pid=pid,
            optimizer_steps=step,
            config=str(config),
            log=str(log),
        )
        quiet = 0
        last_updates = updates
        time.sleep(90)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("gpu_index", type=int)
    parser.add_argument("max_steps", type=int)
    args = parser.parse_args(argv)
    run = args.run_root.resolve(strict=True)
    with (run / ".watchdog.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("a watchdog already supervises this run") from error
        return supervise(run, args.gpu_index, args.max_steps)


if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE / "src"))
    raise SystemExit(main())
