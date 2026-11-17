"""Batched transformers replay for the local selector. Measures throughput vs batch size."""
import json, pathlib, re, sys, time, torch
SRC = "/home/news1/learning to colloborate/coview/implementation/source/src"
sys.path.insert(0, SRC)
from api_pipeline.multi_region_helper import (ORIGINAL_PROMPT, ORIGINAL_EXAMPLE, DONOR_PROMPT,
                                              DONOR_EXAMPLE, canonical_json)

M = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
BATCH = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "4"])]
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
            cases.append(dict(role=role, imgs=imgs,
                              full=prompt + "\n" + example + "\n\nActual data:\n" + canonical_json(actual),
                              choice=sel.get("choice")))
            if len(cases) >= N: break
        if len(cases) >= N: break
    if len(cases) >= N: break
print(f"cases {len(cases)} | model {M}", flush=True)

from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(M, local_files_only=True)
proc.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(M, local_files_only=True,
    dtype=torch.bfloat16, device_map="auto",
    max_memory={0: "21GiB", 1: "21GiB"}).eval()
print("loaded", flush=True)

def run(bs):
    hit = 0; picks = {}; t0 = time.time(); out_tok = 0
    for i in range(0, len(cases), bs):
        chunk = cases[i:i+bs]
        texts, imgs = [], []
        for c in chunk:
            msgs = [{"role": "user", "content": [{"type": "image", "image": p} for p in c["imgs"]]
                     + [{"type": "text", "text": c["full"]}]}]
            texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(c["imgs"])
        inp = proc(text=texts, return_tensors="pt", padding=True, images=imgs).to(model.device)
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=160, do_sample=False)
        new = g[:, inp["input_ids"].shape[1]:]
        out_tok += int(new.numel())
        for c, raw in zip(chunk, proc.batch_decode(new, skip_special_tokens=True)):
            m = re.search(r'"choice"\s*:\s*"([^"]+)"', raw) or re.search(r"[A-Z]+_C\d+", raw)
            pick = m.group(1) if (m and m.lastindex) else (m.group(0) if m else None)
            picks[pick] = picks.get(pick, 0) + 1
            hit += (pick == c["choice"])
    dt = time.time() - t0
    print(f"batch={bs:2d}  {dt:6.1f}s  {len(cases)/dt:5.2f} case/s  {out_tok/dt:6.1f} tok/s  "
          f"agree={hit}/{len(cases)}  dist={dict(picks)}", flush=True)
    return dt

for bs in BATCH:
    run(bs)
