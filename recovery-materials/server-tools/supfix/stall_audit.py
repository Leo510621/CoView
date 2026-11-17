#!/usr/bin/env python3
"""Per step: selector busy time, client-side stall (rows in retrieval, selector idle >=60 s),
and per validation batch: render->sync gap.  stall_audit.py <run-root>"""
import json, sys, datetime as dt, os
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_watch as B, supervise as S
root = Path(sys.argv[1]); T = lambda s: dt.datetime.fromisoformat(s).timestamp()
fw = [json.loads(l) for l in (root / "framework.jsonl").open()]
syncs = sorted(T(r["at"]) for r in fw if r["event"] == "official_rollout_weight_sync")
done = {(r["global_step"], round(T(r["at"]))): r for r in fw if r["event"] == "complete_rollout_batch"}
workers = sorted((S.attempt_ns(p), p) for p in (root / "selector-api/workers").glob("worker-*"))
cache = {}
for d in sorted((root / "rollouts").glob("step-*-attempt-*"), key=S.attempt_ns):
    s = S.attempt_ns(d) / 1e9
    if s < T("2026-11-12T12:20:00+08:00"):
        continue                                   # steps 31+ (worker 469495) and later
    w = max((p for ns, p in workers if ns / 1e9 <= s), key=S.attempt_ns)
    if w not in cache:
        cache[w] = [t for t, st in B.call_times(w) if st == "ok"]
    ev = B.markers([d / "debug.jsonl"])
    if not ev:
        continue
    end = min((T(r["at"]) for (g, _), r in done.items() if T(r["at"]) > s), default=ev[-1][0])
    oks = [t for t in cache[w] if s <= t <= end]
    req, ain = {}, {}
    for t, line in ev:
        r = json.loads(line); row = r["rollout_id"]
        if r["tag"] == "debug_request": req[row] = t
        elif row in req and row not in ain and r["tag"] in S.DependencyWatch.LATER: ain[row] = t
    stall = 0.0; t = s
    while t < end:                                 # 10-s grid
        inflight = any(req[r] <= t < ain.get(r, end) for r in req)
        quiet = (t - max([o for o in oks if o <= t], default=s)) >= 60
        stall += 10 if inflight and quiet else 0
        t += 10
    busy = sum(min(b - a, 20) for a, b in zip(oks, oks[1:]))
    rounds = sum(s < x <= end for x in syncs)
    print(f"{d.name[:11]} rollout {end-s:6.0f}s  selector_calls {len(oks):4d}  selector_busy~{busy:5.0f}s  "
          f"client_stall_with_idle_selector {stall:5.0f}s  mid_syncs {rounds}")
