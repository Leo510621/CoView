#!/usr/bin/env python3
"""Where a clean step's time goes: phases from framework.jsonl, timings from train.log,
GPU utilisation per phase from an nvidia-smi 2-s sample file.

  step_report.py <run-root> <gpu-samples.csv> <since-iso> [train.log]
"""
import datetime as dt
import json
import re
import statistics as st
import sys
from pathlib import Path

root, samples, since = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
log = Path(sys.argv[4]) if len(sys.argv) > 4 else root / "train.log"
T = lambda s: dt.datetime.fromisoformat(s).timestamp()
t0 = T(since)
fw = [json.loads(l) for l in (root / "framework.jsonl").open()]
fw = [r for r in fw if T(r["at"]) >= t0]
gpu = {"0": [], "1": []}
for line in open(samples):
    p = [x.strip() for x in line.split(",")]
    try:
        gpu[p[1]].append((dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(p[2].split()[0])))
    except (ValueError, IndexError, KeyError):
        continue
util = lambda i, a, b: [u for t, u in gpu[i] if a <= t < b]
timing = {}
for line in log.open(errors="replace"):
    m = re.search(r"step:(\d+) - (.*)", line)
    if m:
        kv = dict(re.findall(r"([\w/@.-]+):([-0-9.e]+)", m.group(2)))
        timing[int(m.group(1))] = {k: float(v) for k, v in kv.items() if k.startswith("timing_s/")}
crb = [r for r in fw if r["event"] == "complete_rollout_batch" and r["trajectories"] == 128]
upd = [T(r["at"]) for r in fw if r["event"] == "actual_optimizer_update"]
syncs = [T(r["at"]) for r in fw if r["event"] == "official_rollout_weight_sync"]
ckpt = [r for r in fw if r["event"] == "official_checkpoint_saved"]
print("step  step_s  rollout_s  update_s  mid_syncs | GPU0 util% rollout/update | GPU1 util% rollout/update | "
      "GPU1>30% share of rollout | GPU0<10% share of rollout")
totals = []
for r in crb:
    end = T(r["at"]); start = end - r["elapsed_seconds"]; step = r["global_step"]
    u = min((x for x in upd if x > end), default=None)
    if u is None:
        continue
    g0r, g0u, g1r, g1u = util("0", start, end), util("0", end, u), util("1", start, end), util("1", end, u)
    if len(g0r) < 10:
        continue
    t = timing.get(step, {})
    mid = sum(start < x < end for x in syncs)
    busy1 = sum(x > 30 for x in g1r) / len(g1r); idle0 = sum(x < 10 for x in g0r) / len(g0r)
    totals.append((t.get("timing_s/step"), r["elapsed_seconds"], u - end))
    print(f"{step:4d} {t.get('timing_s/step', float('nan')):7.1f} {r['elapsed_seconds']:9.1f} {u-end:8.1f} {mid:6d}"
          f"     | {st.mean(g0r):5.1f} / {st.mean(g0u):5.1f}            | {st.mean(g1r):5.1f} / {st.mean(g1u):5.1f}"
          f"            | {busy1:6.0%}                  | {idle0:6.0%}")
if totals:
    s = [x[0] for x in totals if x[0]]
    print(f"mean step {st.mean(s):.1f} s over {len(s)} steps; rollout {st.mean(x[1] for x in totals):.1f} s; "
          f"update+handoff {st.mean(x[2] for x in totals):.1f} s")
for c in ckpt:
    print("checkpoint", c["at"][11:19], {k: c[k] for k in c if k in ("global_step", "seconds", "bytes")})
