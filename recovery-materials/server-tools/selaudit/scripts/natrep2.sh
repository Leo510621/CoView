R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
cat /proc/pressure/io >&2
nice -n 19 ionice -c2 -n7 timeout 260 python3 - "$R" 200 <<'PY'
# Read-only, light: identical selector inputs (episode + context JSON + PNG byte sizes) -> compare choices.
import hashlib, json, os, sys, glob, collections, time
R = sys.argv[1]; T0 = time.time(); BUDGET = float(sys.argv[2])
NAMES = ("remote", "local_donor_shape", "same_case", "cross_case")
rows, cross_src, none_req, done = [], collections.Counter(), [0, 0], []
dirs = sorted(glob.glob(R + "/rollouts/*"), key=os.path.getmtime, reverse=True)
for d in dirs:
    if time.time() - T0 > BUDGET: break
    kind = "val" if os.path.basename(d).startswith("validation") else "train"
    step = os.path.basename(d)
    for s in glob.glob(d + "/regions/question-*/selection-*"):
        try:
            prog = json.load(open(s + "/selection-progress.json"))
            ep = json.load(open(s + "/original.json"))["source_binding"]["episode_id"]
        except Exception:
            continue
        if os.path.exists(s + "/conditions.json"):
            cs = json.load(open(s + "/conditions.json")).get("cross_source_binding", {})
            cross_src[(cs.get("episode_id"), cs.get("view_id"))] += 1
        for n in NAMES:
            if n not in prog: continue
            ctxp = s + "/selector-inputs/%s-context.json" % n
            if not os.path.exists(ctxp): continue
            ctx = open(ctxp, 'rb').read()
            if n == "remote":
                none_req[1] += 1
                if json.loads(ctx).get("request", "").strip().upper().startswith("NONE"): none_req[0] += 1
            sizes = [os.path.getsize(p) for p in sorted(glob.glob(s + "/selector-inputs/%s-*.png" % n))]
            key = hashlib.md5(ep.encode() + ctx + json.dumps(sizes).encode()).hexdigest()
            sel = prog[n]
            rows.append([kind, step, n, key, sel["choice"], sel.get("call"), s[len(R):]])
    done.append(step)
json.dump(dict(rows=rows, cross=[[list(k), v] for k, v in cross_src.most_common()], none_req=none_req,
               done=done, seconds=time.time() - T0), sys.stdout)
PY
cat /proc/pressure/io >&2
