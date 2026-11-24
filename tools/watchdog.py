#!/usr/bin/env python3
"""Keep one CoView training run alive without losing optimizer steps.

verl is configured with resume_mode=auto and save_freq=1, so a restart always
continues from the last complete checkpoint. This supervisor therefore only has
to notice that the trainer is gone and start it again; it never resumes by
itself and never edits run state.

Usage: watchdog.py <run-root> <gpu-index> <max-steps>
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import time

POLL_SECONDS = 60
MAX_RESTARTS = 40
NO_PROGRESS_LIMIT = 40          # 40 quiet polls = 40 min, about 3x one optimizer step
KEY_FILE = "/home/news1/.config/coview/key"


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def record(run, **fields):
    fields["at"] = now()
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
        if event.get("event") == "actual_optimizer_update":
            updates += 1
            step = event.get("optimizer_steps")
            if isinstance(step, int) and step > best:
                best = step
    return updates, best


def alive(run):
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    marker = str(run / "verl-config.yaml")
    return any("coview_verl.main" in line and marker in line for line in out.splitlines())


def launch(run, gpu):
    source = pathlib.Path(__file__).resolve().parents[1]
    log = run / f"watchdog-resume-{int(time.time())}.log"
    method = json.loads((run / "method-config.json").read_text(encoding="utf-8"))
    local_selector = method.get("selector_backend") == "local_vllm"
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
        "PYTHONPATH": str(source / "src"),
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/home/news1"),
    }
    if local_selector:
        env["COVIEW_SELECTOR"] = "local_vllm"
    else:
        env["DASHSCOPE_API_KEY"] = pathlib.Path(KEY_FILE).read_text(encoding="utf-8").strip()
    handle = log.open("ab")


    _point_config_at_latest(run)
    process = subprocess.Popen(
        [sys.executable, "-m", "coview_verl.main", "--config", str(run / "verl-config.yaml")],
        cwd=str(source), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True)
    return process.pid, log


def failure_reason(log):
    """Last non-noise exception line from a resumed attempt, for the receipt."""
    if log is None or not log.is_file():
        return None
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if ("Error:" in stripped or "Exception:" in stripped) and "RLock" not in stripped:
            return stripped[:300]
    return None


def _latest_checkpoint(run):
    ck = run / "checkpoints"
    if not ck.is_dir():
        return None
    steps = [d for d in ck.iterdir() if d.is_dir() and d.name.startswith("global_step_")]
    if not steps:
        return None
    return max(steps, key=lambda d: int(d.name.rsplit("_", 1)[1]))


def _point_config_at_latest(run):
    """Rewriting resume_from_path before launch keeps every restart at the newest checkpoint."""
    ck = _latest_checkpoint(run)
    if ck is None:
        return
    cfg = run / "verl-config.yaml"
    text = cfg.read_text()
    new = re.sub(r"resume_from_path: .*", "resume_from_path: " + str(ck), text)
    # resume_mode must accept the path we just wrote, or the restart replays from step 0.
    new = re.sub(r"resume_mode: \w+", "resume_mode: resume_path", new)
    if new != text:
        cfg.write_text(new)


def main():
    run = pathlib.Path(sys.argv[1]).resolve()
    gpu = sys.argv[2]
    max_steps = int(sys.argv[3])
    run.mkdir(parents=True, exist_ok=True)
    record(run, event="watchdog_started", gpu=gpu, max_steps=max_steps, pid=os.getpid())

    restarts = 0
    quiet = 0
    last_updates, last_step = progress(run)
    last_log = None
    while True:
        updates, step = progress(run)
        if step >= max_steps:
            record(run, event="finished", optimizer_steps=step)
            return 0
        if alive(run):
            if updates > last_updates:
                quiet = 0
                last_updates, last_step = updates, step
            else:
                quiet += 1
                if quiet == NO_PROGRESS_LIMIT:
                    record(run, event="no_progress", optimizer_steps=step,
                           polls=quiet, note="trainer alive but no new step")
            time.sleep(POLL_SECONDS)
            continue
        if restarts >= MAX_RESTARTS:
            record(run, event="stop", reason="restart budget exhausted", optimizer_steps=step)
            return 1
        reason = failure_reason(last_log)
        restarts += 1
        pid, last_log = launch(run, gpu)
        record(run, event="restart", attempt=restarts, pid=pid, optimizer_steps=step,
               resume_from="auto", error=reason, log=str(last_log))
        quiet = 0
        last_updates, last_step = updates, step
        time.sleep(90)


if __name__ == "__main__":
    raise SystemExit(main())
