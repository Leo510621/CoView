#!/usr/bin/env python3
"""Keep one CoView run alive to its final step, unattended.

  supervise.py <run-name> [--max-restarts N] [--max-same N] [--hang-minutes M]
               [--selector-errors N] [--retrieval-seconds T] [--selector-stall-seconds S]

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

A live driver whose selector dependency has failed is also killed and treated as a failure
(signature selector_dependency_failure), because its run files stay busy while it waits:
  * its live rollout attempt has more than --selector-errors rows that ended in SelectorError
    (one already dooms the batch; several mean the dependency, not one request, is broken);
  * a row's original_retrieval (finished, failed or still in flight) exceeds
    --retrieval-seconds while the selector client has completed no call for
    --selector-stall-seconds AND the selector fails a real one-token completion (probed at
    most once per stall window): queueing behind a live selector, or a client-side stall
    such as a frozen-scoring round, never trips this.
A restart after any failure waits for the selector to answer a real chat completion;
GET /v1/models keeps answering 200 when the engine core can no longer take requests.

Everything is recorded in <run>/supervisor/: events.jsonl (append-only: every start,
exit, restart and stop with its reason), status.json (current state), supervisor.log.
On a stop it also writes <run>/SUPERVISOR-STOPPED.json.
"""
import argparse
import datetime as dt
import http.client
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
VAL_REPORT = Path(__file__).resolve().parent / "val_report.py"
POLL_S = 60


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def attempt_ns(path):
    """Launch time (ns) encoded in a rollouts/<...>-attempt-<ns> or workers/worker-<pid>-<ns> name."""
    tail = re.split(r"-attempt-|-", path.name)[-1]
    return int(tail) if tail.isdigit() else -1


class DependencyWatch:
    """Selector-dependency failure signatures for one driver, read from its own receipts.

    Sources, both append-only and read incrementally:
      rollouts/<attempt>/debug.jsonl            per-row markers; a row is in original
          retrieval from debug_request until its next marker; debug_rollout_timings with
          status error carries stage_seconds.original_retrieval and error_type
      selector-api/workers/<worker>/calls.jsonl one line per finished selector call
    Validation writes one attempt directory per batch, so its errors accumulate per
    validation step; a training attempt is its own unit.
    """

    LATER = ("debug_answer_processed_inputs", "debug_answer", "debug_joint_mask",
             "debug_rollout_complete", "debug_rollout_timings")

    def __init__(self, max_errors, retrieval_s, stall_s, started_at):
        self.max_errors, self.retrieval_s, self.stall_s = max_errors, retrieval_s, stall_s
        self.started_ns = int(started_at * 1e9)
        self.unit = None
        self.reset_unit(None, started_at)
        self.calls_path, self.calls_offset, self.calls_tail = None, 0, b""
        self.last_ok = started_at          # no completion seen yet: the stall clock starts here
        self.ok_calls = 0

    def reset_unit(self, unit, at):
        self.unit, self.unit_since, self.attempt = unit, at, None
        self.offsets, self.tails = {}, {}
        self.requested, self.retrieval, self.errors = {}, {}, {}

    @staticmethod
    def unit_of(attempt):
        name = attempt.name
        return name.split("-attempt-")[0] if name.startswith("validation-") else name

    # ---- feeding --------------------------------------------------------------------
    def feed_debug(self, line):
        if '"tag": "debug_' not in line:
            return
        record = json.loads(line)
        tag, row = record.get("tag"), record.get("rollout_id")
        at = dt.datetime.fromisoformat(record["time_utc"]).timestamp()
        if tag == "debug_request":
            self.requested.setdefault(row, at)
            return
        if tag not in self.LATER:
            return
        if row in self.requested and row not in self.retrieval:
            self.retrieval[row] = at - self.requested[row]
        if tag == "debug_rollout_timings" and record.get("status") == "error":
            output = record.get("output") or {}
            stage = (output.get("stage_seconds") or {}).get("original_retrieval")
            if stage is not None:
                self.retrieval[row] = max(self.retrieval.get(row, 0.0), float(stage))
            kinds = [record.get("error_type")] + [s.get("error_type") for s in output.get("stages") or []]
            if "SelectorError" in kinds:
                self.errors[row] = next(
                    (s["stage"] for s in output.get("stages") or [] if s.get("error_type") == "SelectorError"),
                    "unknown_stage")

    def feed_call(self, line, at):
        if json.loads(line).get("status") == "ok":
            self.last_ok, self.ok_calls = max(self.last_ok, at), self.ok_calls + 1

    @staticmethod
    def _read(path, offset, tail):
        """New complete lines of an append-only file since `offset`."""
        size = path.stat().st_size
        if size < offset:                      # replaced file: start over
            offset, tail = 0, b""
        with path.open("rb") as stream:
            stream.seek(offset)
            chunk = tail + stream.read(size - offset)
        complete, _, rest = chunk.rpartition(b"\n")
        lines = complete.decode(errors="replace").splitlines() if complete else []
        return lines, size, rest

    def _drain(self, attempt):
        debug = attempt / "debug.jsonl"
        if not debug.exists():
            return
        lines, self.offsets[debug], self.tails[debug] = self._read(
            debug, self.offsets.get(debug, 0), self.tails.get(debug, b""))
        for line in lines:
            try:
                self.feed_debug(line)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue

    def poll(self, root, at):
        """Read new receipts of the driver's newest attempt and worker; return the verdict."""
        attempts = [p for p in (root / "rollouts").iterdir()
                    if "-attempt-" in p.name and attempt_ns(p) >= self.started_ns]
        if attempts:
            attempt = max(attempts, key=attempt_ns)
            if self.unit_of(attempt) != self.unit:
                self.reset_unit(self.unit_of(attempt), at)
            elif self.attempt is not None and attempt != self.attempt:
                self._drain(self.attempt)      # a finished validation batch: read its last markers
            self.attempt = attempt
            self._drain(attempt)
        workers = [p for p in (root / "selector-api/workers").glob("worker-*") if attempt_ns(p) >= self.started_ns]
        if workers:
            calls = max(workers, key=attempt_ns) / "calls.jsonl"
            if calls != self.calls_path:
                self.calls_path, self.calls_offset, self.calls_tail = calls, 0, b""
            if calls.exists():
                backlog = self.calls_offset == 0
                stamp = calls.stat().st_mtime if backlog else at
                lines, self.calls_offset, self.calls_tail = self._read(calls, self.calls_offset, self.calls_tail)
                for line in lines:
                    try:
                        self.feed_call(line, stamp)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
        return self.verdict(at)

    # ---- judging --------------------------------------------------------------------
    def snapshot(self, at):
        inflight = {row: at - t for row, t in self.requested.items() if row not in self.retrieval}
        worst = max(list(self.retrieval.items()) + list(inflight.items()), key=lambda kv: kv[1],
                    default=(None, 0.0))
        return {"unit": self.unit, "rows_requested": len(self.requested), "rows_in_retrieval": len(inflight),
                "selector_errors": len(self.errors), "error_stages": sorted(set(self.errors.values())),
                "worst_retrieval_row": worst[0], "worst_retrieval_s": round(worst[1], 1),
                "worst_retrieval_in_flight": worst[0] in inflight,
                "selector_ok_calls_seen": self.ok_calls, "selector_quiet_s": round(at - self.last_ok, 1)}

    def verdict(self, at):
        """None while healthy, else the snapshot with the rule that fired."""
        state = self.snapshot(at)
        if state["selector_errors"] > self.max_errors:
            return {"rule": f"selector_errors>{self.max_errors}", **state}
        if state["worst_retrieval_s"] > self.retrieval_s and state["selector_quiet_s"] > self.stall_s:
            return {"rule": f"original_retrieval>{self.retrieval_s:g}s_with_selector_quiet>{self.stall_s:g}s",
                    **state}
        return None


class Supervisor:
    def __init__(self, run, args):
        self.run, self.args = run, args
        self.root = C / "runs/phase2" / run
        self.dir = self.root / "supervisor"
        self.dir.mkdir(exist_ok=True)
        self.failures = []          # this supervisor's classified failures, oldest first
        self.restarts = 0
        self.watch = None           # DependencyWatch of the live driver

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

    def selector_answers(self, timeout=120):
        """One real one-token chat completion on :8001 (the engine core must take the request)."""
        try:
            model = json.loads((self.root / "method-config.json").read_text())["selector_api"]["model"]
        except (OSError, ValueError, KeyError):
            model = "qwen32b"
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                           "max_tokens": 1, "temperature": 0}).encode()
        started = time.time()
        connection = http.client.HTTPConnection("127.0.0.1", 8001, timeout=timeout)
        try:
            connection.request("POST", "/v1/chat/completions", body=body,
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            answered = response.status == 200 and bool(json.loads(response.read()).get("choices"))
            detail = f"http_{response.status}"
        except (OSError, http.client.HTTPException, ValueError) as error:
            answered, detail = False, type(error).__name__
        finally:
            connection.close()
        return {"ok": answered, "detail": detail, "seconds": round(time.time() - started, 1)}

    def driver_started_at(self, pid):
        out = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return time.time() - int(out) if out.isdigit() else time.time()

    def refresh_validation_report(self):
        """Rewrite validation-stratified.{jsonl,csv} after a new validation pass; never raises."""
        try:
            passes = list((self.root / "validation").glob("step-*.json"))
            report = self.root / "validation-stratified.jsonl"
            newest = max((p.stat().st_mtime for p in passes), default=None)
            if (newest is None or (report.exists() and report.stat().st_mtime >= newest)
                    or getattr(self, "report_failed_for", None) == newest):
                return
            out = subprocess.run([PY, "-I", str(VAL_REPORT), str(self.root)],
                                 capture_output=True, text=True, timeout=300)
            if out.returncode == 0:
                self.event("validation_report_written", summary=out.stdout.strip().splitlines()[-1:])
            else:
                self.report_failed_for = newest       # retried only after the next pass
                self.event("validation_report_failed", returncode=out.returncode,
                           output=(out.stdout + out.stderr)[-1500:])
        except Exception as error:  # noqa: BLE001 - reporting must not kill the supervisor
            self.log(f"validation report refresh failed: {error!r}")

    def check_dependency(self, current):
        """The selector-dependency verdict for the live driver; never raises."""
        try:
            if self.watch is None:
                self.watch = DependencyWatch(self.args.selector_errors, self.args.retrieval_seconds,
                                             self.args.selector_stall_seconds, current["started_at"])
                self.last_probe_at, self.slow_unit_logged = 0.0, None
            verdict = self.watch.poll(self.root, time.time())
            if verdict is None or not verdict["rule"].startswith("original_retrieval"):
                return verdict
            # A client-side stall looks the same in the receipts: in step 37 a frozen-scoring
            # round held 8 rows in retrieval for 518 s while the selector sat idle (0 running,
            # 0 waiting). Only a selector that does not answer makes it a dependency failure.
            if time.time() - self.last_probe_at < self.args.selector_stall_seconds:
                return None
            self.last_probe_at = time.time()
            probe = self.selector_answers()
            if probe["ok"]:
                if self.slow_unit_logged != verdict["unit"]:
                    self.event("retrieval_slow_selector_answering", selector_probe=probe, **verdict)
                    self.slow_unit_logged = verdict["unit"]
                return None
            return {**verdict, "selector_probe": probe}
        except Exception as error:  # noqa: BLE001 - a broken probe must not kill the supervisor
            self.log(f"dependency watch failed: {error!r}")
            return None

    # ---- control --------------------------------------------------------------------
    def start(self):
        """Resume via run_ctl.sh; returns (pid, sid, log, resumed_step) or a stop reason string."""
        deadline = time.time() + 30 * 60
        while not (probe := self.selector_answers())["ok"]:
            if time.time() > deadline:
                return "selector_on_8001_not_answering_30min"
            self.log(f"selector :8001 does not answer a chat completion ({probe}); waiting")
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
                    "resumed_from_step": stage[0]["global_step"] if stage else None,
                    "launched_at": time.time() - 10, "started_at": time.time() - 10}
        return {"pid": found[0], "sid": found[1], "log": launch[0]["log"],
                "resumed_from_step": stage[0]["global_step"] if stage else None,
                "launched_at": time.time() - 10, "started_at": time.time() - 10}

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
                       "launched_at": time.time(), "started_at": self.driver_started_at(running[0]),
                       "adopted": True}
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
            self.watch = None
            self.status("running", driver=current, complete_step_at_start=start_step)
            hung, dependency, watched = None, None, None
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
                dependency = self.check_dependency(current)
                if dependency is not None:
                    self.event("dependency_failure_kill", pid=current["pid"], **dependency)
                    subprocess.run(["bash", RUN_CTL, "kill", self.run], capture_output=True, timeout=120)
                    time.sleep(10)
                    dependency["selector_probe_after_kill"] = self.selector_answers()
                    self.event("selector_probe", **dependency["selector_probe_after_kill"])
                    break
                self.refresh_validation_report()
                if time.time() - last_status > 600:
                    watched = self.watch.snapshot(time.time()) if self.watch else None
                    self.status("running", driver=current, complete_step_at_start=start_step, dependency=watched)
                    last_status = time.time()
                time.sleep(POLL_S)
            step = self.complete_step()
            self.refresh_validation_report()          # the final pass runs just before exit
            if step >= getattr(self, "target", 10 ** 9):
                self.event("driver_exited", pid=current["pid"], outcome="final_checkpoint_complete", complete_step=step)
                return self.stop("final_checkpoint_complete", complete_step=step)
            failure = self.classify(current["launched_at"], current.get("log"))
            if hung is not None:
                failure.update(signature="hang_no_run_file_activity", quiet_minutes=hung)
            elif dependency is not None:
                failure.update(signature="selector_dependency_failure", dependency=dependency)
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


def run_name(value):
    """run_ctl.sh takes a run NAME; an absolute path became phase2//<abs> and every restart was refused."""
    if "/" not in value:
        return value
    path = Path(value)
    if path.parent != C / "runs/phase2":
        sys.exit(f"run must be a name (or path) under {C / 'runs/phase2'}: {value}")
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--max-restarts", type=int, default=6)
    parser.add_argument("--max-same", type=int, default=3, help="stop at the N-th occurrence of one signature")
    parser.add_argument("--hang-minutes", type=float, default=60.0)
    parser.add_argument("--selector-errors", type=int, default=2,
                        help="kill when the live attempt has more than N SelectorError rows")
    parser.add_argument("--retrieval-seconds", type=float, default=800.0,
                        help="kill when a row's original_retrieval exceeds T s while the selector is quiet "
                             "(healthy steps 1-42: p99 261 s, max 596 s; one fully failed call: 909 s)")
    parser.add_argument("--selector-stall-seconds", type=float, default=300.0,
                        help="'quiet' = no selector call completed for this long (selector_api.timeout_s)")
    args = parser.parse_args()
    args.run = run_name(args.run)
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
