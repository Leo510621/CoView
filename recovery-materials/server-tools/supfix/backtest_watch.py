#!/usr/bin/env python3
"""Replay every rollout/validation unit of a run through supervise.DependencyWatch at 60 s polls.

  backtest_watch.py <run-root> <out.jsonl> [--n 2] [--t 800] [--stall 300]

Call completion times come from calls/<folder>/{response,failed-response}.json mtimes.
Per unit it reports whether/when the rules fire and the closest healthy approach.
Units cut short by a dead driver get their real end time from DEATHS (UTC epoch s).
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supervise as S  # noqa: E402

TAGS = tuple(f'"tag": "{t}"' for t in ("debug_request",) + S.DependencyWatch.LATER)
DEATHS = {"step-000043-attempt-1794472226809647920": "2026-11-12T17:40:38+08:00",
          "step-000041-attempt-1794477789272777815": "2026-11-12T18:30:47+08:00"}


def call_times(worker, budget_s=240):
    out, deadline = [], time.time() + budget_s
    with os.scandir(worker / "calls") as entries:
        for entry in entries:
            if time.time() > deadline:
                raise SystemExit(f"call scan over budget in {worker}")
            for name, status in (("response.json", "ok"), ("failed-response.json", "failed")):
                try:
                    out.append((os.stat(os.path.join(entry.path, name)).st_mtime, status))
                    break
                except FileNotFoundError:
                    continue
    return sorted(out)


def markers(debugs):
    rows = []
    for debug in debugs:
        if not debug.exists():
            continue
        with debug.open(errors="replace") as stream:
            for line in stream:
                if any(tag in line for tag in TAGS):
                    at = line.rfind('"time_utc": "') + 13
                    rows.append((dt.datetime.fromisoformat(line[at:line.index('"', at)]).timestamp(), line))
    return sorted(rows, key=lambda r: r[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--t", type=float, default=800.0)
    parser.add_argument("--stall", type=float, default=300.0)
    args = parser.parse_args()
    units = defaultdict(list)
    for path in (args.run / "rollouts").iterdir():
        if "-attempt-" in path.name:
            units[S.DependencyWatch.unit_of(path)].append(path)
    workers = sorted((S.attempt_ns(p), p) for p in (args.run / "selector-api/workers").glob("worker-*"))
    cache = {}
    with args.out.open("w") as sink:
        for unit, dirs in sorted(units.items(), key=lambda kv: min(map(S.attempt_ns, kv[1]))):
            start = min(map(S.attempt_ns, dirs)) / 1e9
            worker = max((p for ns, p in workers if ns / 1e9 <= start), key=S.attempt_ns, default=None)
            if worker not in cache:
                cache[worker] = call_times(worker) if worker else []
            calls = cache[worker]
            events = markers([d / "debug.jsonl" for d in sorted(dirs, key=S.attempt_ns)])
            if not events:
                continue
            death = DEATHS.get(dirs[0].name)
            end = dt.datetime.fromisoformat(death).timestamp() if death else events[-1][0] + 120
            watch = S.DependencyWatch(args.n, args.t, args.stall, start)
            watch.unit = unit
            previous = [t for t, s in calls if s == "ok" and t <= start]
            watch.last_ok = previous[-1] if previous else start
            i = j = 0
            fired, closest, max_worst, max_quiet_busy = None, 0.0, 0.0, 0.0
            poll = start + 60
            while poll <= end + 60:
                while i < len(events) and events[i][0] <= poll:
                    watch.feed_debug(events[i][1])
                    i += 1
                while j < len(calls) and calls[j][0] <= poll:
                    if calls[j][0] > start:
                        watch.feed_call(json.dumps({"status": calls[j][1]}), calls[j][0])
                    j += 1
                state = watch.snapshot(poll)
                max_worst = max(max_worst, state["worst_retrieval_s"])
                if state["rows_in_retrieval"]:
                    max_quiet_busy = max(max_quiet_busy, state["selector_quiet_s"])
                closest = max(closest, min(state["worst_retrieval_s"] / args.t,
                                           state["selector_quiet_s"] / args.stall))
                verdict = watch.verdict(poll)
                if verdict:
                    fired = {"at": dt.datetime.fromtimestamp(poll).isoformat(timespec="seconds"),
                             "minutes_after_unit_start": round((poll - start) / 60, 1), **verdict}
                    break
                poll += 60
            result = {"unit": unit, "dirs": len(dirs), "rows": len(watch.requested),
                      "start": dt.datetime.fromtimestamp(start).isoformat(timespec="seconds"),
                      "end": dt.datetime.fromtimestamp(end).isoformat(timespec="seconds"),
                      "selector_errors": len(watch.errors), "max_worst_retrieval_s": round(max_worst, 1),
                      "max_quiet_while_rows_in_retrieval_s": round(max_quiet_busy, 1),
                      "closest_approach": round(closest, 3), "fired": fired}
            sink.write(json.dumps(result) + "\n")
            sink.flush()
            print(json.dumps({k: v for k, v in result.items() if k != "fired"}),
                  "FIRED " + json.dumps({k: fired[k] for k in ("at", "minutes_after_unit_start", "rule",
                                                                 "selector_errors", "worst_retrieval_s",
                                                                 "selector_quiet_s")}) if fired else "",
                  flush=True)


if __name__ == "__main__":
    main()
