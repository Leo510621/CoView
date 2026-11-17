# READ-ONLY probe 5: read replay logs + count candidates in the first 20 expR replay cases. No GPU, no writes.
set +e
H=/home/news1; L=$H/selector32b/logs
ls -la --time-style=long-iso $L | head -40
for f in $L/replay-*.log; do echo "== $f"; grep -v "^\s*$" "$f" | grep -iE "cases|agree|397|trunc|wall|latency|mismatch|match" | head -12; done
grep -rl "397\|agree" $L/*.log 2>/dev/null | head
echo "== candidate counts (replay_vllm.py case order)"
python3 -I - <<'PY'
import json, pathlib
ROOT = pathlib.Path("/home/news1/learning to colloborate/coview/runs/phase2/expR/rollouts")
cases=[]
for d in sorted(ROOT.iterdir()):
    if not d.name.startswith("step-"): continue
    reg = d / "regions"
    if not reg.is_dir(): continue
    for q in sorted(reg.iterdir()):
        for s in sorted(q.glob("selection-*")):
            orig = s / "original.json"; ctx = s / "selector-inputs" / "remote-context.json"
            if not orig.is_file() or not ctx.is_file(): continue
            o = json.loads(orig.read_text()); sel = (o.get("selections") or {}).get("remote")
            if not sel or not sel.get("image_files"): continue
            a = json.loads(ctx.read_text())
            call = sel.get("call")
            cases.append((d.name, len(a["candidates"]), sel.get("choice"), call))
            break
        if len(cases) >= 60: break
    if len(cases) >= 60: break
import statistics
for n in (20, 60):
    c=[x[1] for x in cases[:n]]
    print(n, "cases; candidates min/median/max", min(c), statistics.median(c), max(c), "chance agreement ~%.1f%%" % (100*statistics.mean(1/x for x in c)))
print(cases[:3])
# recorded 397B usage for the first case: was thinking used?
root = pathlib.Path("/home/news1/learning to colloborate/coview/runs/phase2/expR")
for st, k, ch, call in cases[:3]:
    if not call: continue
    p = root / call
    for f in sorted(p.glob("*.json"))[:4]:
        t = f.read_text()[:4000]
        for key in ("reasoning_tokens", "reasoning_content", "enable_thinking", "thinking_budget", "completion_tokens"):
            if key in t: print(f.name, key, t[t.find(key):t.find(key)+60].replace("\n"," "))
PY
