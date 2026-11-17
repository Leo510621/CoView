R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
ls -la "$R"/rollouts/step-000041*/trajectories.jsonl
nice -n 19 ionice -c2 -n7 timeout 200 python3 - "$R" <<'PY'
import json, sys, glob, os, collections, time
R = sys.argv[1]; T0 = time.time()
out = collections.Counter(); probs = collections.defaultdict(list); keys = None; n = 0; js = []
steps = sorted(glob.glob(R + "/rollouts/step-*/trajectories.jsonl"), key=os.path.getmtime)[-8:]
for f in steps:
    for line in open(f):
        row = json.loads(line); ex = row["extra"]; rw = ex.get("reward") or {}
        if keys is None: keys = (sorted(ex)[:80], sorted(rw))
        n += 1
        out[("status", ex.get("counterfactual_status") or rw.get("counterfactual_status"))] += 1
        c = rw.get("contrast") or rw.get("collaboration_contrast") or {}
        b = c.get("binding_condition") if isinstance(c, dict) else None
        if rw.get("Jswap") is not None:
            out[("binding", b)] += 1; js.append(rw["Jswap"])
            sp = rw.get("selected_probabilities") or c.get("selected_probabilities")
            if isinstance(sp, dict):
                for k, v in sp.items(): probs[k].append(v)
print(json.dumps({"n": n, "steps": [os.path.basename(os.path.dirname(s)) for s in steps], "counts": [[list(k), v] for k, v in out.items()],
  "mean_prob": {k: sum(v)/len(v) for k, v in probs.items()}, "nprob": {k: len(v) for k, v in probs.items()},
  "J_mean": sum(js)/len(js) if js else None, "J_n": len(js), "keys": keys, "sec": time.time() - T0}))
PY
echo "== replay evidence"; ls -la /home/news1/selector32b/logs /home/news1/selector32b/stage-expV | head -40; sed -n 1,200p /home/news1/selector32b/replay_vllm.py
