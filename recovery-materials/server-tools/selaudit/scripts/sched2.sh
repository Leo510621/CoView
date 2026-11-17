R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
timeout 100 python3 - "$R" <<'PY'
import json, sys, os
R = sys.argv[1]
m = json.load(open(R + "/method-config.json"))
p = m["episodes"]; print("episodes", p if isinstance(p, str) else type(p).__name__)
txt = open(p).read()
try:
    data = json.loads(txt); data = data.get("episodes", data) if isinstance(data, dict) else data
except Exception:
    data = [json.loads(l) for l in txt.splitlines() if l.strip()]
n = {e["episode_id"]: (e.get("annotations") or {}).get("needs_collaboration") for e in data}
s = m["training"]["train_schedule"]; q = m["training"]["questions_per_update"]
per = [sum(1 for e in s[i:i+q] if n.get(e) in (True, 1)) for i in range(0, len(s), q)]
print("label values", {str(v): list(n.values()).count(v) for v in set(n.values())})
print("n=1 per step:", per)
print("steps with any n=1:", sum(1 for x in per if x), "of", len(per), "| first such step:", next((i + 1 for i, x in enumerate(per) if x), None), "| n=1 questions", sum(per), "of", len(s))
PY
