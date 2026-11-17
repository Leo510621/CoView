"""Replay the EXACT recorded selector payloads against any OpenAI-compatible endpoint.

Usage: replay.py <base_url> <model> [n_cases]
Reports agreement with the recorded (397B) choice AND the pick distribution.
A degenerate model concentrates on one candidate; a working one spreads out.
"""
import base64, io, json, pathlib, re, sys, collections
from PIL import Image
SRC = "/home/news1/learning to colloborate/coview/implementation/source/src"
sys.path.insert(0, SRC)
from api_pipeline.multi_region_helper import (ORIGINAL_PROMPT, ORIGINAL_EXAMPLE, DONOR_PROMPT,
                                              DONOR_EXAMPLE, canonical_json)
from api_pipeline.selector import _post

BASE = sys.argv[1]; MODEL = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
KEY = pathlib.Path("/home/news1/.config/coview/key").read_text().strip()
ROOT = pathlib.Path("/home/news1/learning to colloborate/coview/runs/phase2/expR/rollouts")

def b64(p):
    """Send the file exactly as stored. No resize, no re-encode."""
    return base64.b64encode(pathlib.Path(p).read_bytes()).decode()


cases = []
for d in sorted(ROOT.glob("step-*")):
    for orig in d.glob("regions/question-*/selection-*/original.json"):
        try: o = json.loads(orig.read_text())
        except Exception: continue
        for role in ("remote", "same_case", "cross_case", "local_donor_shape"):
            sel = (o.get("selections") or {}).get(role)
            if not sel or not sel.get("image_files"): continue
            imgs = sel["image_files"]
            if not all(pathlib.Path(p).is_file() for p in imgs): continue
            ctxs = list((orig.parent/"selector-inputs").glob(f"{role}-context.json"))
            if not ctxs: continue
            actual = json.loads(ctxs[0].read_text())
            if role == "remote":
                prompt = ORIGINAL_PROMPT.format(request=actual["request"]); example = ORIGINAL_EXAMPLE
            else:
                prompt = DONOR_PROMPT.format(evidence_role=actual.get("evidence_role",""),
                                             source_rule="")
                example = DONOR_EXAMPLE
            if sel.get("image_binding"):
                prompt = ("Image headers identify each source, reference and candidate. "
                          "Assess the pixels within the candidate's labelled region.\n" + prompt)
            full = prompt + "\n" + example + "\n\nActual data:\n" + canonical_json(actual)
            cases.append(dict(role=role, imgs=imgs, full=full, choice=sel.get("choice")))
            if len(cases) >= N: break
        if len(cases) >= N: break
    if len(cases) >= N: break

print(f"cases {len(cases)} | endpoint {BASE} | model {MODEL}", flush=True)
hit = 0; picks = collections.Counter()
for i, c in enumerate(cases, 1):
    content = [{"type": "text", "text": c["full"]}]
    for p in c["imgs"]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(p)}})
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": 400,
                       "messages": [{"role": "user", "content": content}]}).encode()
    try:
        s, r = _post(BASE, KEY, body, 300.0)
        raw = json.loads(r)["choices"][0]["message"]["content"] if s == 200 else ""
    except Exception:
        raw = ""
    m = re.search(r'"choice"\s*:\s*"([^"]+)"', raw) or re.search(r"[A-Z]+_C\d+", raw)
    pick = m.group(1) if (m and m.lastindex) else (m.group(0) if m else None)
    picks[pick] += 1
    ok = pick == c["choice"]; hit += ok
    print(f"  [{i}/{len(cases)}] {c['role']:17s} got={pick} want={c['choice']} {'OK' if ok else 'diff'}", flush=True)

top = picks.most_common(1)[0] if picks else (None, 0)
print(f"\nagreement {hit}/{len(cases)} = {hit/max(len(cases),1):.0%}")
print("pick distribution:", dict(picks))
print("degenerate?" , "YES" if len(cases) and top[1] >= 0.6*len(cases) else "no",
      f"(top pick {top[0]} x{top[1]})")
