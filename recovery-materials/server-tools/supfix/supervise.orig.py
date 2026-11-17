#!/usr/bin/env python3
"""Keep one CoView run alive to its final step, unattended.

  supervise.py <run-name> [--max-restarts N] [--max-same N] [--hang-minutes M]

Each (re)start goes through `run_ctl.sh resume`, so it resumes from the newest
receipt-complete checkpoint (coview_verl.resume), with run_ctl's environment, and never
overwrites a log. A driver already running for the run is adopted, not duplicated.

A failure is classified from the run's own receipts (stage-failure.json written by
coview_verl.main, the driver log's final exception line) into a signature. The
supervisor stops and reports instead of restarting when:
  * the restart budget (--max-restarts) is spent;
  * the same signature repeats with no new complete checkpoint since its last occurrence;
  * the same signature has occurred --max-same times in total;
  * two consecutive failures of any kind made no checkpoint progress.
A driver whose run files stay silent for --hang-minutes is killed and treated as a failure.

Everything is recorded in <run>/supervisor/: events.jsonl (append-only: every start,
exit, restart and stop with its reason), status.json (current state), supervisor.log.
On a stop it also writes <run>/SUPERVISOR-STOPPED.json.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

C = Path("/home/news1/learning to colloborate/coview")
SRC = C / "implementation/source/src"
PY = "/home/news1/.venv-coview-verl-v012/bin/python"
RUN_CTL = "/home/news1/selector32b/harden-20261111/run_ctl.sh"
POLL_S = 60


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


class Supervisor:
    def __init__(self, run, args):
        self.run, self.args = run, args
        self.root = C / "runs/phase2" / run
        self.dir = self.root / "supervisor"
        self.dir.mkdir(exist_ok=True)
        self.failures = []          # this supervisor's classified failures, oldest first
        self.restarts = 0

    # ---- records -------------------------------------------------------------------
    def log(self, text):
        with (self.dir / "supervisor.log").open("a") as stream:
            stream.write(f"{now()} {text}\n")

    def event(self, kind, **fields):
        record = {"at": now(), "event": kind, "supervisor_pid": os.getpid(), **fields}
        with (self.dir / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        self.log(f"{kind} {json.dumps(fields, sort_keys=True)[:600]}")
        return record

    def status(self, state, **fields):
        value = {"at": now(), "state": state, "supervisor_pid": os.getpid(), "run": self.run,
                 "restarts_used": self.restarts, "max_restarts": self.args.max_restarts,
                 "complete_step": self.complete_step(), "failures": self.failures, **fields}
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(value, indent=2) + "\n")
        tmp.replace(self.dir / "status.json")

    # ---- run facts ------------------------------------------------------------------
    def driver(self):
        """(pid, sid) of the run's driver, exactly as run_ctl.sh finds it."""
        out = subprocess.run(["ps", "-eo", "pid,sid,args"], capture_output=True, text=True).stdout
        needle = f"coview_verl.main --config {self.root}/"
        for line in out.splitlines():
            if needle in line:
                pid, sid, _ = line.split(None, 2)
                return int(pid), int(sid)
        return None

    def complete_step(self):
        """Newest receipt-complete checkpoint step (coview_verl.campaign), -1 if unknown."""
        code = ("import sys; from omegaconf import OmegaConf; from coview_verl.campaign import "
                "latest_complete_checkpoint as f; r=sys.argv[1]; "
                "t=int(OmegaConf.load(r+'/verl-config.yaml').trainer.total_training_steps); "
                "print(f(r, t)[1], t)")
        try:
            out = subprocess.run([PY, "-c", code, str(self.root)], capture_output=True, text=True,
                                 timeout=120, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(SRC)})
            step, target = out.stdout.split()[-2:]
            self.target = int(target)
            return int(step)
        except Exception as error:  # noqa: BLE001 - a status probe must not kill the supervisor
            self.log(f"complete_step probe failed: {error!r}")
            return -1

    def activity(self, log):
        """Newest mtime among files a live run keeps writing."""
        paths = [log, self.root / "framework.jsonl", self.root / "trainer-events.jsonl"]
        rollouts = sorted((self.root / "rollouts").glob("step-*"), key=lambda p: p.stat().st_mtime)
        if rollouts:
            paths.append(rollouts[-1] / "debug.jsonl")
        validation = self.root / "validation"
        if validation.is_dir():
            paths.extend(validation.iterdir())
        return max((p.stat().st_mtime for p in map(Path, paths) if p.exists()), default=time.time())

    def classify(self, launched_at, log):
        """Signature of why the driver exited, from receipts newer than its launch."""
        info = {"log": str(log)}
        receipt = self.root / "stage-failure.json"
        if receipt.exists() and receipt.stat().st_mtime >= launched_at - 5:
            stage = json.loads(receipt.read_text())
            info.update(error_type=stage.get("error_type"), retry_class=stage.get("retry_class"),
                        selector_reason=stage.get("selector_reason"), global_step=stage.get("global_step"))
        message = None
        if log and Path(log).exists():
            with Path(log).open("rb") as stream:
                stream.seek(max(0, Path(log).stat().st_size - 400_000))
                tail = stream.read().decode(errors="replace").splitlines()
            pattern = re.compile(r"^(\w+\.)*\w*(Error|Exception|Interrupt|Exit)\b(\(\w+\))?: ")
            hits = [line.strip() for line in tail if pattern.match(line.strip())]
            # Ray wraps the worker's exception; the innermost line names the cause.
            core = [h for h in hits if not h.startswith("ray.exceptions.")] or hits
            if core:
                message = core[-1][:400]
            info["log_tail"] = [line[:300] for line in tail[-12:]]
        else:
            tail = []
        info["message"] = message
        text = f"{info.get('error_type')} {message}\n" + "\n".join(tail[-400:])
        if "Expected a cached item for mm_hash" in text:
            kind = "vllm_mm_processor_cache_desync"
        elif "CUDA out of memory" in text or "OutOfMemoryError" in text:
            kind = "cuda_oom"
        elif "OutOfMemory" in text or "memory monitor" in text.lower():
            kind = "host_oom"
        elif info.get("retry_class") not in (None, "code_or_unknown"):
            kind = f"selector_{info.get('retry_class')}"
        elif info.get("error_type"):
            norm = re.sub(r"[0-9a-f]{16,}|\d+", "#", message or "")[:160]
            kind = f"{info['error_type']}:{norm}"
        else:
            kind = "exited_without_failure_receipt"   # SIGKILL / host OOM killer / power
        info["signature"] = kind
        return info

    def cleanup_session(self, sid):
        """SIGKILL what is left of a dead driver's session (Ray workers holding GPU0)."""
        if sid is None or sid == os.getsid(0):
            return 0
        out = subprocess.run(["ps", "-eo", "pid,sid"], capture_output=True, text=True).stdout
        left = [int(p) for p, s in (l.split() for l in out.splitlines()[1:]) if int(s) == sid]
        for pid in left:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
        return len(left)

    def gpu0_used_mib(self):
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() else -1

    def selector_up(self):
        return subprocess.run(["curl", "-sf", "-m", "5", "http://127.0.0.1:8001/v1/models"],
                              capture_output=True).returncode == 0

    # ---- control --------------------------------------------------------------------
    def start(self):
        """Resume via run_ctl.sh; returns (pid, sid, log, resumed_step) or a stop reason string."""
        deadline = time.time() + 30 * 60
        while not self.selector_up():
            if time.time() > deadline:
                return "selector_on_8001_down_30min"
            self.log("selector :8001 not up; waiting")
            time.sleep(120)
        out = subprocess.run(["bash", RUN_CTL, "resume", self.run], capture_output=True, text=True, timeout=600)
        text = out.stdout + out.stderr
        if "already holds its final complete checkpoint" in text:
            return "final_checkpoint_complete"
        launch = [json.loads(l) for l in out.stdout.splitlines() if l.startswith('{"pid"')]
        stage = [json.loads(l.split("resume: ", 1)[1]) for l in out.stdout.splitlines() if l.startswith("resume: ")]
        if out.returncode != 0 or not launch:
            self.event("start_refused", returncode=out.returncode, output=text[-2000:])
            return "run_ctl_resume_refused"
        time.sleep(10)
        found = self.driver()
        if found is None or found[0] != launch[0]["pid"]:
            # the driver can die within seconds (e.g. a refused provenance check)
            return {"pid": launch[0]["pid"], "sid": None, "log": launch[0]["log"],
                    "resumed_from_step": stage[0]["global_step"] if stage else None, "launched_at": time.time() - 10}
        return {"pid": found[0], "sid": found[1], "log": launch[0]["log"],
                "resumed_from_step": stage[0]["global_step"] if stage else None, "launched_at": time.time() - 10}

    def decide(self, failure):
        """None to restart, else the reason to stop."""
        same = [f for f in self.failures[:-1] if f["signature"] == failure["signature"]]
        if self.restarts >= self.args.max_restarts:
            return "restart_budget_exhausted"
        if same and failure["complete_step_at_exit"] <= same[-1]["complete_step_at_exit"]:
            return "same_failure_repeated_without_checkpoint_progress"
        if len(same) + 1 >= self.args.max_same:
            return f"same_failure_occurred_{len(same) + 1}_times"
        if (len(self.failures) >= 2 and failure["progress_steps"] <= 0
                and self.failures[-2]["progress_steps"] <= 0):
            return "two_consecutive_failures_without_checkpoint_progress"
        return None

    def stop(self, reason, **fields):
        record = self.event("supervisor_stopped", reason=reason, **fields)
        self.status("stopped", reason=reason, needs_attention=reason != "final_checkpoint_complete", **fields)
        if reason != "final_checkpoint_complete":
            (self.root / "SUPERVISOR-STOPPED.json").write_text(json.dumps(
                {**record, "failures": self.failures}, indent=2) + "\n")
        return 0 if reason == "final_checkpoint_complete" else 3

    def loop(self):
        self.event("supervisor_started", args=vars(self.args), complete_step=self.complete_step())
        running = self.driver()
        if running:
            try:
                log = os.readlink(f"/proc/{running[0]}/fd/1")
            except OSError:
                log = None
            current = {"pid": running[0], "sid": running[1], "log": log, "resumed_from_step": None,
                       "launched_at": time.time(), "adopted": True}
            self.event("driver_adopted", pid=running[0], sid=running[1])
        else:
            current = None
        while True:
            if current is None:
                started = self.start()
                if isinstance(started, str):
                    return self.stop(started)
                current = started
                self.event("driver_started", attempt=self.restarts, **current)
            start_step = self.complete_step()
            self.status("running", driver=current, complete_step_at_start=start_step)
            hung = None
            last_status = time.time()
            while (found := self.driver()) and found[0] == current["pid"]:
                current["sid"] = found[1]
                quiet = (time.time() - self.activity(current.get("log") or self.root / "train.log")) / 60
                if quiet > self.args.hang_minutes:
                    hung = round(quiet, 1)
                    self.event("driver_hang_kill", pid=current["pid"], quiet_minutes=hung)
                    subprocess.run(["bash", RUN_CTL, "kill", self.run], capture_output=True, timeout=120)
                    time.sleep(10)
                    break
                if time.time() - last_status > 600:
                    self.status("running", driver=current, complete_step_at_start=start_step)
                    last_status = time.time()
                time.sleep(POLL_S)
            step = self.complete_step()
            if step >= getattr(self, "target", 10 ** 9):
                self.event("driver_exited", pid=current["pid"], outcome="final_checkpoint_complete", complete_step=step)
                return self.stop("final_checkpoint_complete", complete_step=step)
            failure = self.classify(current["launched_at"], current.get("log"))
            if hung is not None:
                failure.update(signature="hang_no_run_file_activity", quiet_minutes=hung)
            failure.update(pid=current["pid"], exited_at=now(), complete_step_at_exit=step,
                           progress_steps=step - start_step, resumed_from_step=current.get("resumed_from_step"))
            self.failures.append(failure)
            killed = self.cleanup_session(current.get("sid"))
            self.event("driver_exited", outcome="failure", leftover_session_processes_killed=killed,
                       **{k: v for k, v in failure.items() if k != "log_tail"}, log_tail=failure.get("log_tail"))
            reason = self.decide(failure)
            if reason:
                return self.stop(reason, last_failure=failure["signature"])
            for _ in range(30):                      # wait for GPU0 to drain (<= 5 min)
                if 0 <= self.gpu0_used_mib() < 2000:
                    break
                time.sleep(10)
            self.restarts += 1
            self.event("restart_scheduled", restart=self.restarts, budget_left=self.args.max_restarts - self.restarts,
                       reason=failure["signature"], gpu0_used_mib=self.gpu0_used_mib(), from_complete_step=step)
            time.sleep(60)
            current = None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--max-restarts", type=int, default=6)
    parser.add_argument("--max-same", type=int, default=3, help="stop at the N-th occurrence of one signature")
    parser.add_argument("--hang-minutes", type=float, default=60.0)
    args = parser.parse_args()
    supervisor = Supervisor(args.run, args)
    lock = supervisor.dir / "supervisor.pid"
    if lock.exists():
        try:
            os.kill(int(lock.read_text()), 0)
            sys.exit(f"supervisor already running (pid {lock.read_text().strip()})")
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    try:
        sys.exit(supervisor.loop())
    except BaseException as error:
        supervisor.event("supervisor_crashed", error=repr(error)[:1000])
        supervisor.status("supervisor_crashed", error=repr(error)[:1000])
        raise


if __name__ == "__main__":
    main()
