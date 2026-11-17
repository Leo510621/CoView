R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
nice -n 19 ionice -c3 python3 - "$R" <<'PY'
# Read-only: group selector requests with identical inputs and compare choices.
import hashlib, json, os, sys, glob, collections
R = sys.argv[1]
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
NAMES = ("remote", "local_donor_shape", "same_case", "cross_case")
rows = []
cross_src = collections.Counter(); none_req = [0, 0]
for d in sorted(glob.glob(R + "/rollouts/*")):
    kind = "val" if os.path.basename(d).startswith("validation") else "train"
    step = os.path.basename(d).split("-attempt")[0]
    for s in glob.glob(d + "/regions/question-*/selection-*"):
        try:
            prog = json.load(open(s + "/selection-progress.json"))
            orig = json.load(open(s + "/original.json"))
        except Exception:
            continue
        ep = orig["source_binding"]["episode_id"]
        try:
            cond = json.load(open(s + "/conditions.json")); cs = cond.get("cross_source_binding", {})
            cross_src[(cs.get("episode_id"), cs.get("view_id"))] += 1
        except Exception:
            pass
        for n in NAMES:
            if n not in prog: continue
            ctxp = s + f"/selector-inputs/{n}-context.json"
            if not os.path.exists(ctxp): continue
            ctx = open(ctxp, 'rb').read()
            if n == "remote":
                c = json.loads(ctx); none_req[1] += 1
                if c.get("request", "").strip().upper().startswith("NONE"): none_req[0] += 1
            imgs = sorted(glob.glob(s + f"/selector-inputs/{n}-*.png"))
            key = hashlib.md5(ep.encode() + ctx + b"".join(md5(p).encode() for p in imgs)).hexdigest()
            sel = prog[n]
            rows.append(dict(kind=kind, step=step, name=n, key=key, choice=sel["choice"],
                             rect=sel.get("rectangle"), call=sel.get("call"), folder=s))
json.dump(dict(rows=rows, cross=[[list(k), v] for k, v in cross_src.most_common()], none_req=none_req),
          sys.stdout)
PY
