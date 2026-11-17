"""Compare val-only passes at several val_batch_size values with the batch-1 reference.

usage: valbs_compare.py <candidate-root> [...]

Reference: expV-l32-gate validation at global_step 3 (in-process, val_batch_size 1).
Per question it compares the dataset prompt verl decoded, the planner/answer requests
the worker sent (debug_request inputs, attempt paths and object addresses
normalised away), the full policy response token ids, the selector-derived local
evidence, the parsed answer and the correctness; it also re-derives each pass's
score from its raw rows. Timing and memory windows come from the run's own event
receipts and the samplers valbs_measure.sh started.
"""
import datetime as dt
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path

P = Path("/home/news1/learning to colloborate/coview/runs/phase2")
REF, STEP = P / "expV-l32-gate", 3
sha = lambda v: hashlib.sha256((v if isinstance(v, str) else json.dumps(v, sort_keys=True)).encode()).hexdigest()
ts = lambda s: dt.datetime.fromisoformat(s).timestamp()


def load(root):
    v = json.loads((root / "validation" / f"step-{STEP:06d}.json").read_text())
    rows, rid_to_ep = {}, {}
    for a in map(Path, v["attempts"]):
        norm = lambda s: re.sub(r" at 0x[0-9a-fA-F]+", "", str(s).replace(str(a), "<ATTEMPT>").replace(str(root), "<ROOT>"))
        dbg = {}
        for line in (a / "debug.jsonl").read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                dbg.setdefault(e.get("rollout_id"), []).append(e)
        for line in (a / "trajectories.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            x, ep = r["extra"], r["episode_id"]
            events = dbg.get(x["rollout_id"], [])
            req = [norm(e.get("input", "")) for e in events if e.get("tag") == "debug_request"]
            ans = [norm(e.get("input", "")) for e in events if e.get("tag") == "debug_answer"]
            shapes = [norm(e.get("input", ""))[:200] for e in events if e.get("tag", "").endswith("processed_inputs")]
            menu = [norm(e.get("output", "")) for e in events if e.get("tag") == "debug_planner_candidate_menu"]
            rid_to_ep[x["rollout_id"]] = ep
            rows[ep] = {"planner_request": sha(req), "answer_request": sha(ans), "processed_inputs": sha(shapes),
                        "candidate_menu": sha(menu), "request_chars": sum(map(len, req + ans)),
                        "response_ids": sha(r["response_ids"]), "contract": x.get("contract_text"),
                        "raw_answer": x.get("raw_answer"),
                        "evidence": sha([x.get("effective_local_evidence"), x.get("raw_local_evidence"),
                                         x.get("retrieval_calls"), x.get("condition_answers")]),
                        "selected": x.get("selected_answer"), "target": x.get("target"),
                        "correct": bool(x.get("answer_valid")) and x.get("selected_answer") == x.get("target")}
    recs = [json.loads(l) for l in (root / "official-validation-records" / f"{STEP}.jsonl").read_text().splitlines() if l.strip()]
    for rec in recs:
        ep = rid_to_ep[rec["coview_trajectory_id"]]
        rows[ep]["dataset_prompt"] = sha(rec["input"])
        rows[ep]["record_acc"] = float(rec["acc"])
    return v, rows


def memory(root, start, end):
    out = {}
    path = root / "gpu-samples.csv"
    if path.is_file():
        g = {0: [], 1: []}
        for line in path.read_text().splitlines():
            try:
                t, i, m = [x.strip() for x in line.split(",")]
                g[int(i)].append((dt.datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(m)))
            except ValueError:
                continue
        out["gpu0_peak_val_MiB"] = max((m for t, m in g[0] if start <= t <= end), default=None)
        out["gpu0_peak_run_MiB"] = max((m for t, m in g[0]), default=None)
        out["gpu1_peak_val_MiB"] = max((m for t, m in g[1] if start <= t <= end), default=None)
        out["samples_in_val_window"] = sum(1 for t, m in g[0] if start <= t <= end)
    path = root / "host-mem.txt"
    if path.is_file():
        h = [tuple(map(float, l.split())) for l in path.read_text().splitlines() if len(l.split()) == 2]
        out["host_used_peak_val_MiB"] = max((m for t, m in h if start <= t <= end), default=None)
    return out


def call_costs(root, start, end):
    fw = [json.loads(l) for l in (root / "framework.jsonl").read_text().splitlines() if l.strip()]
    fw = [e for e in fw if "at" in e and start - 1 <= ts(e["at"]) <= end + 1]
    sync, gen, last_release = [], [], None
    last_sync = None
    for e in fw:
        if e["event"] == "rollout_engine_released":
            last_release = ts(e["at"])
        elif e["event"] == "official_rollout_weight_sync":
            last_sync = ts(e["at"])
            if last_release is not None:
                sync.append(last_sync - last_release)
        elif e["event"] == "complete_rollout_batch" and last_sync is not None:
            gen.append(ts(e["at"]) - last_sync)
    cap = [e for e in fw if e["event"] == "rollout_engine_capacity"]
    return {"calls": sum(1 for e in fw if e["event"] == "complete_rollout_batch"),
            "release_to_sync_mean_s": round(st.mean(sync), 1) if sync else None,
            "sync_to_complete_mean_s": round(st.mean(gen), 1) if gen else None,
            "engine_capacity": {k: v for k, v in cap[-1].items() if k not in ("at", "event", "pid")} if cap else None}


ref_v, ref = load(REF)
ref_end = max(ts(json.loads(l)["at"]) for l in (REF / "trainer-events.jsonl").read_text().splitlines()
              if '"validation_complete"' in l and f'"global_step": {STEP},' in l)
results = [{"root": str(REF), "k": 1, "kind": "reference (in-process gate)", "seconds": round(ref_v["seconds"], 1),
            "correct": ref_v["correct"], "accuracy": ref_v["accuracy"],
            **call_costs(REF, ref_end - ref_v["seconds"], ref_end)}]
fields = ("dataset_prompt", "planner_request", "processed_inputs", "candidate_menu", "answer_request",
          "response_ids", "contract", "evidence", "raw_answer", "selected", "correct")
for arg in sys.argv[1:]:
    root = Path(arg)
    res = {"root": str(root)}
    try:
        cfg = (root / "verl-config.yaml").read_text()
        res["k"] = int(re.search(r"val_batch_size: (\d+)", cfg).group(1))
        v, rows = load(root)
    except (OSError, AttributeError, KeyError, ValueError) as error:
        res["error"] = f"{type(error).__name__}: {error}"
        results.append(res)
        continue
    ev = [json.loads(l) for l in (root / "trainer-events.jsonl").read_text().splitlines() if l.strip()]
    end = ts(next(e["at"] for e in ev if e["event"] == "validation_complete"))
    start = end - v["seconds"]
    launch = [json.loads(l) for l in (root / "launches.jsonl").read_text().splitlines() if l.startswith('{"pid"')][0]
    res.update(kind="val-only restore", seconds=round(v["seconds"], 1), correct=v["correct"], accuracy=v["accuracy"],
               startup_s=round(start - ts(launch["at"]), 1), **call_costs(root, start, end), **memory(root, start, end))
    res["same_question_list_and_order"] = v["episode_ids"] == ref_v["episode_ids"]
    res["same_question_set"] = sorted(v["episode_ids"]) == sorted(ref_v["episode_ids"]) and len(v["episode_ids"]) == 80
    res["equal_vs_reference"] = {f: sum(rows[e].get(f) == ref[e].get(f) for e in ref) for f in fields}
    res["differing_questions"] = {f: sorted(e for e in ref if rows[e].get(f) != ref[e].get(f))[:12]
                                  for f in fields if res["equal_vs_reference"][f] != 80}
    # Scoring: the pass's reported count, the verl record acc and the raw-row rule must agree.
    res["scoring_consistent"] = (sum(r["correct"] for r in rows.values()) == v["correct"]
                                 and all(r["record_acc"] == float(r["correct"]) for r in rows.values()))
    res["accuracy_identical_to_reference"] = v["correct"] == ref_v["correct"]
    results.append(res)
print(json.dumps({"reference_scoring_consistent": sum(r["correct"] for r in ref.values()) == ref_v["correct"]
                  and all(r["record_acc"] == float(r["correct"]) for r in ref.values()),
                  "results": results}, indent=1))
