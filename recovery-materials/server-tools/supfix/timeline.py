#!/usr/bin/env python3
"""30-s bucketed rollout timeline of one attempt: per-row markers, weight syncs, GPU util.
  timeline.py <run-root> <attempt-name> [gpu-samples.csv]"""
import json, sys, datetime as dt, collections
from pathlib import Path
root, att = Path(sys.argv[1]), sys.argv[2]
T = lambda s: dt.datetime.fromisoformat(s).timestamp()
ns = int(att.rsplit("-", 1)[1]) / 1e9
step = int(att.split("-")[1])
tags = ("debug_planner_processed_inputs", "debug_request", "debug_answer_processed_inputs", "debug_answer",
        "debug_joint_mask", "debug_rollout_complete")
short = dict(zip(tags, ("pin", "req", "ain", "ans", "jm", "done")))
ev = []
for l in (root / "rollouts" / att / "debug.jsonl").open(errors="replace"):
    for t in tags:
        if f'"tag": "{t}"' in l:
            i = l.rfind('"time_utc": "') + 13
            ev.append((T(l[i:l.index('"', i)]), t))
            break
fw = [json.loads(l) for l in (root / "framework.jsonl").open()]
end = min((T(r["at"]) for r in fw if r["event"] == "complete_rollout_batch" and r["global_step"] == step
           and T(r["at"]) > ns), default=max(t for t, _ in ev))
syncs = [T(r["at"]) for r in fw if r["event"] == "official_rollout_weight_sync" and ns - 60 <= T(r["at"]) <= end + 5]
gpu = collections.defaultdict(list)
if len(sys.argv) > 3:
    for line in open(sys.argv[3]):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            continue
        if ns <= t <= end:
            gpu[(int((t - ns) // 30), p[1])].append(int(p[2].split()[0]))
f = lambda t: dt.datetime.fromtimestamp(t).strftime("%T")
print("attempt", att, "start", f(ns), "end", f(end), "rollout_s", round(end - ns), "syncs", [f(s) for s in syncs])
b = collections.defaultdict(collections.Counter)
for t, tag in ev:
    b[int((t - ns) // 30)][tag] += 1
for k in range(int((end - ns) // 30) + 1):
    s = " ".join(f"{short[t]}={b[k][t]}" for t in tags if b[k][t])
    g = " ".join(f"g{i}={round(sum(v)/len(v))}%" for i in ("0", "1") if (v := gpu.get((k, i))))
    mark = " <SYNC" if any(ns + 30 * k <= x < ns + 30 * (k + 1) for x in syncs) else ""
    print(f"{30*k:5d}s {f(ns+30*k)} [{g}] {s}{mark}")
