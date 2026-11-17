R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
nice -n 19 ionice -c2 -n7 timeout 150 python3 - "$R" <<'PY'
import json, sys, glob, os, collections
R = sys.argv[1]
steps = sorted(glob.glob(R + "/rollouts/step-*/trajectories.jsonl"), key=os.path.getmtime)[-8:]
c = collections.Counter(); J = collections.defaultdict(list); ex_req = collections.Counter(); bind = collections.Counter()
for f in steps:
    for line in open(f):
        e = json.loads(line)["extra"]; rw = e.get("reward") or {}
        k = e.get("contract") or {}
        if not isinstance(k, dict) or e.get("no_collaboration") or not e.get("contract_valid", True): continue
        req = str(k.get("request", ""))
        none = req.strip().casefold().startswith("none")
        c[("collab", none)] += 1
        if none: ex_req[req[:90]] += 1
        if rw.get("Jswap") is not None:
            J[none].append(rw["Jswap"])
            cc = rw.get("contrast") or rw.get("collaboration_contrast") or {}
            bind[(none, cc.get("binding_condition") if isinstance(cc, dict) else None)] += 1
        c[("needs", none, rw.get("needs_collaboration"))] += 1
print("counts", sorted(c.items(), key=str))
print("J n/mean none:", len(J[True]), sum(J[True]) / max(1, len(J[True])), " real:", len(J[False]), sum(J[False]) / max(1, len(J[False])))
print("binding", sorted(bind.items(), key=str))
print("examples", ex_req.most_common(12))
PY
