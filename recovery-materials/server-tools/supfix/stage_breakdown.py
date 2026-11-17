#!/usr/bin/env python3
"""Per-step rollout stage breakdown from trajectories.jsonl (extra.timings.stage_seconds).
  stage_breakdown.py <run-root> <out.jsonl>"""
import json, re, sys, glob, os
from pathlib import Path
root, out = Path(sys.argv[1]), open(sys.argv[2], "w")
pat = re.compile(r'"timings": (\{"schema": "coview-rollout-wall-clock-v1".*?"stage_seconds": \{[^}]*\})')
calls = re.compile(r'"retrieval_calls": (\d+)')
for d in sorted((root / "rollouts").glob("step-*-attempt-*")):
    f = d / "trajectories.jsonl"
    if not f.exists():
        continue
    rows = []
    with f.open() as stream:
        for line in stream:
            m = pat.search(line)
            if not m:
                continue
            t = json.loads(m.group(1) + "}")
            c = calls.search(line)
            rows.append({"total": t.get("total_seconds"), **t["stage_seconds"], "calls": int(c.group(1)) if c else None})
    def q(key, p):
        v = sorted(r[key] for r in rows if r.get(key) is not None)
        return round(v[min(len(v) - 1, int(len(v) * p))], 1) if v else None
    keys = sorted({k for r in rows for k in r if k not in ("calls",)})
    rec = {"attempt": d.name, "rows": len(rows), "collaborating_rows": sum((r["calls"] or 0) > 0 for r in rows),
           "selector_calls": sum(r["calls"] or 0 for r in rows)}
    for k in keys:
        rec[k] = {"p50": q(k, .5), "p90": q(k, .9), "max": q(k, 1.0)}
    out.write(json.dumps(rec) + "\n"); out.flush()
