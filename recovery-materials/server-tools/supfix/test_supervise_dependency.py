"""DependencyWatch rules on synthetic receipts.  python3 -m pytest test_supervise_dependency.py"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as S  # noqa: E402

T0 = 1_794_480_000.0                      # an arbitrary epoch second


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def marker(attempt, row, tag, t, **extra):
    return json.dumps({"stage": "rollout", "rollout_id": f"{attempt}/row{row}", "tag": tag,
                       "status": extra.pop("status", "ok"), "time_utc": iso(t), **extra}) + "\n"


def timings_error(attempt, row, t, retrieval):
    return marker(attempt, row, "debug_rollout_timings", t, status="error", error_type="SelectorError",
                  output={"stage_seconds": {"original_retrieval": retrieval},
                          "stages": [{"stage": "original_retrieval", "status": "failed",
                                      "error_type": "SelectorError"}]})


@pytest.fixture
def run(tmp_path):
    (tmp_path / "rollouts").mkdir()
    (tmp_path / "selector-api/workers").mkdir(parents=True)
    return tmp_path


def attempt_dir(run, kind, t):
    path = run / "rollouts" / f"{kind}-attempt-{int(t * 1e9)}"
    path.mkdir()
    return path


def worker(run, t):
    path = run / "selector-api/workers" / f"worker-4242-{int(t * 1e9)}"
    path.mkdir()
    return path / "calls.jsonl"


def append(path, text):
    with path.open("a") as stream:
        stream.write(text)


def ok_call(calls, t):
    """One finished call at synthetic time t (the first read of calls.jsonl trusts its mtime)."""
    append(calls, json.dumps({"status": "ok", "seconds": 3.0}) + "\n")
    os.utime(calls, (t, t))


def watch(**kw):
    return S.DependencyWatch(kw.get("n", 2), kw.get("t", 800.0), kw.get("stall", 300.0), T0)


def test_healthy_step_never_fires(run):
    a, calls, w = attempt_dir(run, "step-000041", T0 + 5), worker(run, T0 + 1), watch()
    debug = a / "debug.jsonl"
    for minute in range(1, 15):
        now = T0 + 60 * minute
        for row in range(4):
            append(debug, marker(a.name, 10 * minute + row, "debug_request", now - 50))
            append(debug, marker(a.name, 10 * minute + row, "debug_answer_processed_inputs", now - 20))
        ok_call(calls, now - 10)
        assert w.poll(run, now) is None
    assert w.snapshot(now)["rows_requested"] == 56


def test_dead_selector_fires_on_in_flight_retrieval(run):
    """The 16:32:46 shape: requests go out, nothing returns, no call completes."""
    a, calls, w = attempt_dir(run, "step-000043", T0 + 5), worker(run, T0 + 1), watch()
    debug = a / "debug.jsonl"
    append(debug, marker(a.name, 0, "debug_request", T0 + 60))
    append(debug, marker(a.name, 0, "debug_answer_processed_inputs", T0 + 70))
    ok_call(calls, T0 + 70)
    assert w.poll(run, T0 + 100) is None
    append(debug, marker(a.name, 1, "debug_request", T0 + 110))      # never answered
    assert w.poll(run, T0 + 110 + 799) is None                       # age 799 s
    verdict = w.poll(run, T0 + 110 + 801)
    assert verdict and verdict["rule"].startswith("original_retrieval>800s")
    assert verdict["worst_retrieval_in_flight"] and verdict["worst_retrieval_row"].endswith("row1")


def test_queueing_behind_a_live_selector_does_not_fire(run):
    a, calls, w = attempt_dir(run, "step-000060", T0 + 5), worker(run, T0 + 1), watch()
    append(a / "debug.jsonl", marker(a.name, 0, "debug_request", T0 + 10))
    for minute in range(1, 30):                                       # 29 min in flight
        ok_call(calls, T0 + 60 * minute - 5)
        assert w.poll(run, T0 + 60 * minute) is None
    assert w.snapshot(T0 + 60 * 29)["worst_retrieval_s"] > 1500


def test_selector_errors_threshold(run):
    a, _, w = attempt_dir(run, "step-000041", T0 + 5), worker(run, T0 + 1), watch(n=2)
    debug = a / "debug.jsonl"
    for row in range(2):
        append(debug, marker(a.name, row, "debug_request", T0 + 10))
        append(debug, timings_error(a.name, row, T0 + 20, 9.0))
    assert w.poll(run, T0 + 30) is None                              # 2 is not more than 2
    append(debug, marker(a.name, 2, "debug_request", T0 + 10))
    append(debug, timings_error(a.name, 2, T0 + 25, 9.0))
    verdict = w.poll(run, T0 + 40)
    assert verdict["rule"] == "selector_errors>2" and verdict["error_stages"] == ["original_retrieval"]


def test_finished_validation_batch_is_drained(run):
    """Markers written after the newest-dir switch must still close the old batch's rows."""
    calls, w = worker(run, T0 + 1), watch()
    v1 = attempt_dir(run, "validation-step-000040", T0 + 5)
    append(v1 / "debug.jsonl", marker(v1.name, 0, "debug_request", T0 + 10))
    assert w.poll(run, T0 + 20) is None
    append(v1 / "debug.jsonl", marker(v1.name, 0, "debug_answer_processed_inputs", T0 + 25))
    v2 = attempt_dir(run, "validation-step-000040", T0 + 30)
    append(v2 / "debug.jsonl", marker(v2.name, 0, "debug_request", T0 + 31))
    append(v2 / "debug.jsonl", marker(v2.name, 0, "debug_answer_processed_inputs", T0 + 32))
    w.poll(run, T0 + 40)
    state = w.snapshot(T0 + 2000)                                    # selector quiet, long after
    assert state["rows_in_retrieval"] == 0 and state["worst_retrieval_s"] < 20
    assert w.verdict(T0 + 2000) is None


def test_partial_line_is_read_once_complete(run):
    a, _, w = attempt_dir(run, "step-000041", T0 + 5), worker(run, T0 + 1), watch()
    line = marker(a.name, 0, "debug_request", T0 + 10)
    append(a / "debug.jsonl", line[:40])
    w.poll(run, T0 + 20)
    assert w.snapshot(T0 + 20)["rows_requested"] == 0
    append(a / "debug.jsonl", line[40:])
    w.poll(run, T0 + 30)
    assert w.snapshot(T0 + 30)["rows_requested"] == 1


def test_attempts_from_before_the_driver_are_ignored(run):
    """A dead driver's unfinished attempt must not be judged while the new one restores."""
    old = attempt_dir(run, "step-000041", T0 - 3600)
    append(old / "debug.jsonl", marker(old.name, 0, "debug_request", T0 - 3500))
    w = watch()
    assert w.poll(run, T0 + 1200) is None
    assert w.snapshot(T0 + 1200)["unit"] is None


def test_unit_change_resets_counts(run):
    calls, w = worker(run, T0 + 1), watch(n=0)
    a = attempt_dir(run, "step-000041", T0 + 5)
    append(a / "debug.jsonl", marker(a.name, 0, "debug_request", T0 + 10))
    append(a / "debug.jsonl", marker(a.name, 0, "debug_answer_processed_inputs", T0 + 12))
    assert w.poll(run, T0 + 20) is None
    b = attempt_dir(run, "step-000042", T0 + 30)
    append(b / "debug.jsonl", marker(b.name, 0, "debug_request", T0 + 40))
    w.poll(run, T0 + 50)
    assert w.snapshot(T0 + 50)["unit"] == b.name and w.snapshot(T0 + 50)["rows_requested"] == 1


def test_run_name_normalisation():
    assert S.run_name("expV-l32-full270") == "expV-l32-full270"
    assert S.run_name(str(S.C / "runs/phase2/expV-l32-full270")) == "expV-l32-full270"
    assert S.run_name(str(S.C / "runs/phase2/expV-l32-full270") + "/") == "expV-l32-full270"
    with pytest.raises(SystemExit):
        S.run_name("/tmp/elsewhere/expV")


def test_validation_report_refresh_runs_once_per_pass(tmp_path, monkeypatch):
    stub = tmp_path / "stub_report.py"
    stub.write_text("import sys, pathlib\n"
                    "root = pathlib.Path(sys.argv[1])\n"
                    "(root / 'validation-stratified.jsonl').write_text('{}\\n')\n"
                    "print('step 40: stub')\n")
    monkeypatch.setattr(S, "VAL_REPORT", stub)
    monkeypatch.setattr(S, "PY", sys.executable)
    args = type("A", (), {"max_restarts": 6})()
    sup = S.Supervisor.__new__(S.Supervisor)
    sup.run, sup.args, sup.root, sup.dir = "x", args, tmp_path, tmp_path / "supervisor"
    sup.dir.mkdir()
    sup.refresh_validation_report()                       # no pass yet: nothing to do
    assert not (tmp_path / "validation-stratified.jsonl").exists()
    (tmp_path / "validation").mkdir()
    (tmp_path / "validation/step-000040.json").write_text("{}")
    sup.refresh_validation_report()
    sup.refresh_validation_report()                       # up to date: not rerun
    events = [json.loads(l) for l in (sup.dir / "events.jsonl").open()]
    assert [e["event"] for e in events] == ["validation_report_written"]
    assert events[0]["summary"] == ["step 40: stub"]


def _supervisor(run, monkeypatch, probe_ok):
    args = type("A", (), {"max_restarts": 6, "selector_errors": 2, "retrieval_seconds": 800.0,
                          "selector_stall_seconds": 300.0})()
    sup = S.Supervisor.__new__(S.Supervisor)
    sup.run, sup.args, sup.root, sup.dir, sup.watch = "x", args, run, run / "supervisor", None
    sup.dir.mkdir()
    probes = []
    monkeypatch.setattr(sup, "selector_answers",
                        lambda timeout=120: probes.append(1) or {"ok": probe_ok, "detail": "stub", "seconds": 0.0})
    return sup, probes


def _stuck_row(run, clock, monkeypatch):
    a = attempt_dir(run, "step-000043", T0 + 5)
    worker(run, T0 + 1)
    append(a / "debug.jsonl", marker(a.name, 1, "debug_request", T0 + 10))
    monkeypatch.setattr(S.time, "time", lambda: clock[0])


def test_retrieval_rule_kills_only_when_the_selector_does_not_answer(run, monkeypatch):
    clock = [T0 + 2000]
    _stuck_row(run, clock, monkeypatch)
    sup, probes = _supervisor(run, monkeypatch, probe_ok=False)
    verdict = sup.check_dependency({"started_at": T0})
    assert verdict["rule"].startswith("original_retrieval") and verdict["selector_probe"]["ok"] is False
    assert probes == [1]


def test_retrieval_rule_spares_a_client_side_stall(run, monkeypatch):
    clock = [T0 + 2000]
    _stuck_row(run, clock, monkeypatch)
    sup, probes = _supervisor(run, monkeypatch, probe_ok=True)
    assert sup.check_dependency({"started_at": T0}) is None
    clock[0] += 60
    assert sup.check_dependency({"started_at": T0}) is None and probes == [1]      # rate-limited
    clock[0] += 300
    assert sup.check_dependency({"started_at": T0}) is None and probes == [1, 1]
    events = [json.loads(l)["event"] for l in (sup.dir / "events.jsonl").open()]
    assert events == ["retrieval_slow_selector_answering"]                          # once per unit


def test_error_rule_does_not_wait_for_a_probe(run, monkeypatch):
    clock = [T0 + 100]
    a = attempt_dir(run, "step-000041", T0 + 5)
    worker(run, T0 + 1)
    for row in range(3):
        append(a / "debug.jsonl", marker(a.name, row, "debug_request", T0 + 10))
        append(a / "debug.jsonl", timings_error(a.name, row, T0 + 20, 909.0))
    monkeypatch.setattr(S.time, "time", lambda: clock[0])
    sup, probes = _supervisor(run, monkeypatch, probe_ok=True)
    assert sup.check_dependency({"started_at": T0})["rule"] == "selector_errors>2" and probes == []
