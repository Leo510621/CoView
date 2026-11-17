R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
timeout 100 python3 - "$R" <<'PY'
import json, sys, os, collections
R = sys.argv[1]
m = json.load(open(R + "/method-config.json"))
cl = m.get("collaboration_labels"); print("collaboration_labels type", type(cl).__name__, (cl if isinstance(cl, str) else str(cl)[:300]))
lab = cl
if isinstance(cl, str) and os.path.exists(cl):
    txt = open(cl).read()
    try: lab = json.loads(txt)
    except Exception: lab = [json.loads(l) for l in txt.splitlines() if l.strip()]
if isinstance(lab, dict) and "labels" in lab: lab = lab["labels"]
def need(e):
    if isinstance(lab, dict):
        v = lab.get(e); return v.get("needs_collaboration") if isinstance(v, dict) else v
    if isinstance(lab, list):
        for x in lab:
            if isinstance(x, dict) and x.get("episode_id") == e: return x.get("needs_collaboration")
print("label sample", str(lab)[:400])
s = m["training"]["train_schedule"]; q = m["training"]["questions_per_update"]
print("schedule len", len(s), "q/step", q)
per = []
for i in range(0, len(s), q):
    per.append(sum(1 for e in s[i:i+q] if need(e) in (True, 1)))
print("needs per step (first 60)", per[:60]); print("needs per step (rest)", per[60:])
print("steps with any n=1:", sum(1 for x in per if x), "of", len(per), "; total n=1 questions", sum(per), "of", len(s))
PY
