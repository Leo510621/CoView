"""Replay recorded selector payloads with transformers (no vLLM, no AWQ kernel server).
Usage: replay_tf.py <model_dir> [n_cases]
"""
import base64, json, pathlib, re, sys, torch
SRC = "/home/news1/learning to colloborate/coview/implementation/source/src"
sys.path.insert(0, SRC)
from api_pipeline.multi_region_helper import (ORIGINAL_PROMPT, ORIGINAL_EXAMPLE, DONOR_PROMPT,
                                              DONOR_EXAMPLE, canonical_json)
from PIL import Image

M = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
ROOT = pathlib.Path("/home/news1/learning to colloborate/coview/runs/phase2/expR/rollouts")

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
                prompt = DONOR_PROMPT.format(evidence_role=actual.get("evidence_role",""), source_rule="")
                example = DONOR_EXAMPLE
            full = prompt + "\n" + example + "\n\nActual data:\n" + canonical_json(actual)
            cases.append(dict(role=role, imgs=imgs, full=full, choice=sel.get("choice")))
            if len(cases) >= N: break
        if len(cases) >= N: break
    if len(cases) >= N: break

print(f"cases {len(cases)} | model {M}", flush=True)
from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(M, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(M, local_files_only=True,
    dtype=torch.bfloat16, device_map="auto",
    max_memory={0: "21GiB", 1: "21GiB"}).eval()
print("loaded; devices:", {n for n in {p.device.type for p in model.parameters()}}, flush=True)

hit = 0; picks = {}
for i, c in enumerate(cases, 1):
    content = [{"type": "image", "image": p} for p in c["imgs"]]
    content.append({"type": "text", "text": c["full"]})
    msgs = [{"role": "user", "content": content}]
    t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[t], return_tensors="pt", padding=True, images=c["imgs"]).to(model.device)
    with torch.inference_mode():
        g = model.generate(**inp, max_new_tokens=200, do_sample=False)
    raw = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r'"choice"\s*:\s*"([^"]+)"', raw) or re.search(r"[A-Z]+_C\d+", raw)
    pick = m.group(1) if (m and m.lastindex) else (m.group(0) if m else None)
    picks[pick] = picks.get(pick, 0) + 1
    ok = pick == c["choice"]; hit += ok
    print(f"  [{i}/{len(cases)}] {c['role']:17s} got={pick} want={c['choice']} {'OK' if ok else 'diff'}", flush=True)

print(f"\nagreement {hit}/{len(cases)}")
print("distribution:", picks)
top = max(picks.values()) if picks else 0
print("degenerate?", "YES" if len(cases) and top >= 0.6*len(cases) else "no")
