import json, glob, sys, collections, statistics, os
R = sys.argv[1]
for w in sorted(glob.glob(R + "/selector-api/workers/*")):
    st = collections.Counter(); att = collections.Counter(); err = collections.Counter(); secs = []; ct = []; esc = 0
    for line in open(w + "/calls.jsonl"):
        r = json.loads(line); st[r["status"]] += 1; att[r["attempts"]] += 1; secs.append(r["seconds"])
        if r.get("last_error"): err[r["last_error"][:60]] += 1
        if r.get("escalated_max_tokens"): esc += 1
        if r.get("completion_tokens"): ct.append(r["completion_tokens"])
    secs.sort(); ct.sort()
    print(os.path.basename(w), dict(st), "attempts", dict(att), "errors", dict(err), "escalated", esc,
          "sec p50/p95/max %.1f/%.1f/%.1f" % (secs[len(secs)//2], secs[int(len(secs)*.95)], secs[-1]),
          "completion p50/p99/max", ct[len(ct)//2], ct[int(len(ct)*.99)], ct[-1],
          "failed-response files", len(glob.glob(w + "/calls/*/failed-response.json")))
w = sorted(glob.glob(R + "/selector-api/workers/*"), key=os.path.getmtime)[-1]
for f in sorted(glob.glob(w + "/calls/*/response.json"))[-400::40]:
    r = json.load(open(f)); c = r["choices"][0]
    print(os.path.basename(os.path.dirname(f))[:60], c["finish_reason"], c["message"]["content"][:230].replace("\n", " "))
