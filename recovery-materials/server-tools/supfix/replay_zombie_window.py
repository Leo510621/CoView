#!/usr/bin/env python3
"""Replay the step-43 selector calls around the 16:32:46 mm-cache crash against :8001.

  replay_zombie_window.py <worker-dir> <attempt-dir> <out.jsonl> [--before N] [--wait-idle FRAMEWORK_JSONL]

Request bodies are not archived, so each call is rebuilt with the project's own
payload code from <attempt>/regions/<question>/<selection>/selector-inputs/
(<name>-{i}.png are the exact images sent, <name>-context.json is the `actual`
block). Faithfulness check: rebuilt OK calls must reproduce the recorded
prompt_tokens. Replays the N OK calls before the first failure (sequence
context) plus every failed call, in the original order.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = "/home/news1/learning to colloborate/coview/implementation/source/src"
sys.path.insert(0, SRC)
from api_pipeline import multi_region_helper as M          # noqa: E402
from api_pipeline import selector as S                     # noqa: E402
from api_pipeline.core import canonical_json               # noqa: E402
from api_pipeline.run import evidence_payload, image_part, text  # noqa: E402
from api_pipeline.selector_protocol import choice_schema   # noqa: E402

ROLE = {"remote": "remote", "local_donor_shape": "local_donor",
        "same_case": "same_case", "cross_case": "cross_case"}
REFERENCE = {"remote": "SELECTED LOCAL EVIDENCE COMPOSITE", "local_donor": "LOCAL REFERENCE TO REPLACE",
             "same_case": "REMOTE REFERENCE TO REPLACE", "cross_case": "REMOTE REFERENCE TO REPLACE"}
RUN = Path("/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270")


def rebuild(region, name):
    """The payload multi_region_helper._choose sent for selection `name` (image_binding=True)."""
    role, inputs = ROLE[name], region / "selector-inputs"
    actual = json.loads((inputs / f"{name}-context.json").read_text())
    labels = [M._REFERENCE_LABELS[REFERENCE[role]], M._SOURCE_LABELS[role],
              M._CANDIDATE_PREFIXES[role] + "CANDIDATE_CROPS"]
    files = sorted(inputs.glob(f"{name}-[0-9]*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    if len(files) != len(labels):
        raise ValueError(f"{region}/{name}: {len(files)} images, expected {len(labels)}")
    content = []
    for label, path in zip(labels, files):
        content += [text(label), image_part(path)]
    if role == "remote":
        prompt, example = M.ORIGINAL_PROMPT.format(request=actual["request"]), M.ORIGINAL_EXAMPLE
    else:
        prompt = M.DONOR_PROMPT.format(evidence_role=actual["evidence_role"], source_rule=M.SOURCE_RULES[role])
        example = M.DONOR_EXAMPLE
    prompt = ("Image headers identify each source, reference and candidate. "
              "Assess the pixels within the candidate's labelled region.\n" + prompt)
    content.append(text(prompt + "\n" + example + "\n\nActual data:\n" + canonical_json(actual)))
    schema = choice_schema(actual["candidates"], role)
    payload = evidence_payload(content, 256)
    payload.update(temperature=0, top_p=1, response_format={"type": "json_schema", "json_schema": {
        "name": "multi_region_choice", "strict": True, "schema": schema}})
    return payload, schema


def recorded_choice(worker, folder):
    path = worker / folder / "response.json"
    if not path.exists():
        return None
    message = json.loads(path.read_text())["choices"][0]["message"]["content"]
    return json.loads(message).get("choice")


def wait_idle(framework, budget_s):
    """Block until a complete_rollout_batch newer than now (selector idle during update_actor)."""
    start, deadline = time.time(), time.time() + budget_s
    while time.time() < deadline:
        with open(framework, "rb") as stream:
            stream.seek(max(0, os.path.getsize(framework) - 200_000))
            lines = stream.read().decode(errors="replace").splitlines()[1:]
        for line in reversed(lines):
            if '"complete_rollout_batch"' in line:
                at = dt.datetime.fromisoformat(json.loads(line)["at"]).timestamp()
                if at > start:
                    return json.loads(line)
                break
        time.sleep(15)
    raise SystemExit("no idle window within budget")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--before", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--wait-idle")
    args = parser.parse_args()
    config = json.loads((RUN / "method-config.json").read_text())["selector_api"]
    config["backend"] = "local_vllm"       # injected at runtime by COVIEW_SELECTOR=local_vllm
    records = [json.loads(l) for l in (args.worker / "calls.jsonl").open()]
    first_fail = next(i for i, r in enumerate(records) if r["status"] != "ok")
    window = records[max(0, first_fail - args.before):]
    jobs = []
    for index, record in enumerate(window):
        stage = record["stage"]                     # question-0013-selection-3-select-remote
        head, name = stage.split("-select-", 1)
        question, selection = head.rsplit("-selection-", 1)
        region = args.attempt / "regions" / question / f"selection-{selection}"
        payload, schema = rebuild(region, name)
        body = json.dumps(S.build_payload(config, payload), ensure_ascii=False, allow_nan=False).encode()
        jobs.append((index, record, body, schema))
    print(f"rebuilt {len(jobs)} payloads ({sum(r['status'] != 'ok' for _, r, _, _ in jobs)} originally failed)",
          flush=True)
    if args.wait_idle:
        event = wait_idle(args.wait_idle, 45 * 60)
        print(f"idle window: complete_rollout_batch step {event['global_step']} at {event['at']}", flush=True)

    def run(job):
        index, record, body, schema = job
        started = time.perf_counter()
        out = {"index": index, "stage": record["stage"], "folder": record["folder"],
               "original_status": record["status"], "original_reason": record.get("reason"),
               "original_seconds": record.get("seconds"), "original_prompt_tokens": record.get("prompt_tokens"),
               "original_choice": recorded_choice(args.worker, record["folder"]),
               "replayed_at": dt.datetime.now().isoformat(timespec="seconds")}
        try:
            status, raw = S._post(config["base_url"], "local", body, float(config["timeout_s"]))
            response = S._decode(status, raw)
            S._check_schema(response, schema)
            usage = response.get("usage") or {}
            out.update(status="ok", http_status=status, prompt_tokens=usage.get("prompt_tokens"),
                       completion_tokens=usage.get("completion_tokens"),
                       choice=json.loads(response["choices"][0]["message"]["content"]).get("choice"))
        except S.SelectorError as error:
            out.update(status="failed", reason=error.reason, http_status=error.status)
        out["seconds"] = round(time.perf_counter() - started, 2)
        return out

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, args.out.open("w") as sink:
        for result in pool.map(run, jobs):
            sink.write(json.dumps(result) + "\n")
            sink.flush()
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
