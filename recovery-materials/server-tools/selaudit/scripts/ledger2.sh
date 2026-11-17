R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
timeout 150 python3 - "$R" <<'PY'
import json, glob, sys, collections, os, time
R = sys.argv[1]; T0 = time.time()
ws = sorted(glob.glob(R + "/selector-api/workers/*"))
print("workers", [os.path.basename(w) for w in ws], flush=True)
last = None
for w in ws:
    st = collections.Counter(); att = collections.Counter(); err = collections.Counter(); secs = []; ct = []; esc = 0; rows = []
    for line in open(w + "/calls.jsonl"):
        r = json.loads(line); rows.append(r); st[r["status"]] += 1; att[r["attempts"]] += 1; secs.append(r["seconds"])
        if r.get("last_error"): err[r["last_error"][:60]] += 1
        if r.get("escalated_max_tokens"): esc += 1
        if r.get("completion_tokens"): ct.append(r["completion_tokens"])
    secs.sort(); ct.sort()
    print(os.path.basename(w), dict(st), "attempts", dict(att), "errors", dict(err), "escalated", esc,
          "sec p50/p95/max %.1f/%.1f/%.1f" % (secs[len(secs)//2], secs[int(len(secs)*.95)], secs[-1]),
          "completion p50/p99/max", ct[len(ct)//2], ct[int(len(ct)*.99)], ct[-1], "t=%.0f" % (time.time() - T0), flush=True)
    last = (w, rows)
w, rows = last
train = [r for r in rows if "remote" in r["stage"] or "case" in r["stage"] or "donor" in r["stage"]]
for r in rows[-1300::130]:
    try:
        c = json.load(open(w + "/" + r["folder"] + "/response.json"))["choices"][0]
        print(r["stage"][:55], c["finish_reason"], c["message"]["content"][:220].replace("\n", " "), flush=True)
    except Exception as e:
        print("ERR", r["folder"], e)
PY
echo "rc=$?"
