#!/usr/bin/env python3
"""Stratified CoView validation report: local vs collaboration questions, one row per pass.

  val_report.py <run-root> [--records-check STEP]

Per pass it reads what coview_verl.main._validate itself scores: validation/step-XXXXXX.json
(attempts + manifest), the attempts' trajectories.jsonl (one row per question) and the canonical
val manifest (annotations.needs_collaboration, annotations.official_partner, collaborator menus).
It recomputes the logged totals and sentinel with the trainer's own functions and refuses to
write if they disagree with what the trainer logged. Writes next to validation-metrics.json:

  validation-stratified.jsonl  one object per pass (full detail)
  validation-stratified.csv    one row per pass: the trend, plottable without wandb

--records-check STEP recomputes the same strata from official-validation-records/STEP.jsonl
alone (joined to the manifest through the question/view/menu printed in each prompt) and
reports whether that file carries enough to reproduce the report.
Idempotent: every run recomputes every pass and replaces both files atomically.
"""
import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/home/news1/learning to colloborate/coview/implementation/source/src")
from coview_verl.data import read_canonical_manifest          # noqa: E402
from coview_verl.sentinel import _choice, _needs_collaboration, collaborator_sentinel  # noqa: E402

STRATA = (("local", False), ("collaboration", True))


def rate(part, whole):
    return part / whole if whole else None


def correct(extra):
    """main._validate's definition: a valid answer equal to the target."""
    return bool(extra.get("answer_valid")) and extra.get("selected_answer") == extra.get("target")


def stratum(items):
    """items: (manifest row, outcome) with outcome keys correct/contract_valid/answer_valid/strict/pick."""
    n = len(items)
    picks = [o["pick"] for _, o in items]
    named = [(row, o) for row, o in items if o["pick"] not in (None, "NONE")]
    none = [(row, o) for row, o in items if o["pick"] == "NONE"]
    hits = sum(o["pick"] == row["annotations"].get("official_partner") for row, o in named)
    out = {
        "n": n,
        "correct": sum(o["correct"] for _, o in items),
        "contract_valid": sum(o["contract_valid"] for _, o in items),
        "answer_valid": sum(o["answer_valid"] for _, o in items),
        "strict_format_valid": sum(o["strict"] for _, o in items),
        "picked_a_collaborator": len(named),
        "picked_none": len(none),
        "invalid_contract": sum(p is None for p in picks),
        "correct_when_picked_a_collaborator": sum(o["correct"] for _, o in named),
        "correct_when_picked_none": sum(o["correct"] for _, o in none),
        "picked_official_partner": hits,
        # chance of naming the partner by picking uniformly from the offered menu
        "partner_chance_uniform_menu_given_pick": (
            sum(1 / len(row["collaborators"]) for row, _ in named) / len(named) if named else None),
    }
    out.update(accuracy=rate(out["correct"], n), contract_valid_rate=rate(out["contract_valid"], n),
               answer_valid_rate=rate(out["answer_valid"], n),
               strict_format_valid_rate=rate(out["strict_format_valid"], n),
               accuracy_when_picked_a_collaborator=rate(out["correct_when_picked_a_collaborator"], len(named)),
               accuracy_when_picked_none=rate(out["correct_when_picked_none"], len(none)),
               picked_official_partner_rate_given_pick=rate(hits, len(named)))
    return out


def from_trajectories(rows):
    return {row["episode_id"]: {"correct": correct(row["extra"]),
                                "contract_valid": bool(row["extra"].get("contract_valid")),
                                "answer_valid": bool(row["extra"].get("answer_valid")),
                                "strict": bool(row["extra"].get("strict_format_valid")),
                                "pick": _choice(row)} for row in rows}


def report(manifest, outcomes):
    by_id = {row["episode_id"]: row for row in manifest}
    if set(outcomes) != set(by_id):
        raise ValueError(f"pass covers {len(outcomes)} cases, manifest {len(by_id)}")
    result = {"all": stratum([(by_id[e], o) for e, o in outcomes.items()])}
    for name, flag in STRATA:
        result[name] = stratum([(by_id[e], o) for e, o in outcomes.items()
                                if _needs_collaboration(by_id[e]) is flag])
    return result


def one_pass(path):
    logged = json.loads(path.read_text())
    manifest = [row for p in logged["manifest"] for row in read_canonical_manifest(p)]
    rows = [json.loads(line) for attempt in logged["attempts"]
            for line in (Path(attempt) / "trajectories.jsonl").read_text().splitlines() if line.strip()]
    strata = report(manifest, from_trajectories(rows))
    sentinel = collaborator_sentinel(manifest, rows)["metrics"]
    same = lambda a, b: (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isclose(a, b)) \
        or (a != a and b != b)
    mismatch = [k for k, v in logged["collaborator_sentinel"]["metrics"].items() if not same(v, sentinel[k])]
    if strata["all"]["correct"] != logged["correct"] or mismatch:
        raise ValueError(f"step {logged['global_step']}: recomputed totals differ from the trainer's log "
                         f"(correct {strata['all']['correct']} vs {logged['correct']}; sentinel {mismatch})")
    baselines = {k: (None if isinstance(v, float) and v != v else v) for k, v in sentinel.items()
                 if k.startswith("example_collaborator")}
    return {"global_step": logged["global_step"], "source": str(path), "validation_seconds": logged["seconds"],
            "official_accuracy": logged["accuracy"], **strata, "collaboration_baselines": baselines}


CSV_FIELDS = ["global_step", "validation_seconds",
              "all_n", "all_correct", "all_accuracy",
              "local_n", "local_correct", "local_accuracy",
              "collaboration_n", "collaboration_correct", "collaboration_accuracy",
              "local_contract_valid_rate", "local_answer_valid_rate", "local_strict_format_valid_rate",
              "collaboration_contract_valid_rate", "collaboration_answer_valid_rate",
              "collaboration_strict_format_valid_rate",
              "local_picked_a_collaborator", "local_picked_none", "local_invalid_contract",
              "collaboration_picked_a_collaborator", "collaboration_picked_none", "collaboration_invalid_contract",
              "collaboration_picked_official_partner", "collaboration_picked_official_partner_rate_given_pick",
              "collaboration_partner_chance_uniform_menu_given_pick",
              "collaboration_accuracy_when_picked_a_collaborator", "collaboration_accuracy_when_picked_none",
              "example_collaborator_rate", "example_collaborator_label_base_rate",
              "example_collaborator_menu_base_rate", "example_collaborator_offered_rate"]


def flat(entry):
    row = {"global_step": entry["global_step"], "validation_seconds": round(entry["validation_seconds"], 1)}
    for name in ("all", "local", "collaboration"):
        row.update({f"{name}_{k}": v for k, v in entry[name].items()})
    row.update(entry["collaboration_baselines"])
    return {k: ("" if row.get(k) is None else round(row[k], 4) if isinstance(row[k], float) else row[k])
            for k in CSV_FIELDS}


def replace(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def records_check(root, step):
    """Can official-validation-records/STEP.jsonl alone reproduce the report?"""
    logged = json.loads((root / "validation" / f"step-{step:06d}.json").read_text())
    manifest = [row for p in logged["manifest"] for row in read_canonical_manifest(p)]
    records = [json.loads(l) for l in (root / "official-validation-records" / f"{step}.jsonl").open()]
    keys = lambda q, v, menu: (q, v, tuple(menu))
    index = {}
    for row in manifest:              # the prompt prints each collaborator's id and description
        index.setdefault(keys(row["question"], row["annotations"]["local_view_id"],
                              [(c["id"], c["description"]) for c in row["collaborators"]]), []).append(row["episode_id"])
    by_id = {row["episode_id"]: row for row in manifest}
    labels = lambda e: (_needs_collaboration(by_id[e]), by_id[e]["annotations"].get("official_partner"))
    decoder, outcomes, problems, ambiguous = json.JSONDecoder(), {}, [], 0
    for record in records:
        prompt = record["input"].split("CURRENT_EPISODE_DATA_JSON:\n", 1)[1]
        episode = decoder.raw_decode(prompt)[0]
        match = [e for e in index.get(keys(episode["question"], episode["local_view_id"],
                                           [(c["id"], c["description"]) for c in episode["collaborators"]]), [])
                 if e not in outcomes]
        if len(match) > 1:
            # identical prompt for several episodes: attributable to a stratum only if they agree
            ambiguous += 1
            if len({labels(e) for e in match}) != 1:
                problems.append(f"{record['coview_trajectory_id']}: {len(match)} matches with different labels")
                continue
        elif not match:
            problems.append(f"{record['coview_trajectory_id']}: no manifest match")
            continue
        pick = None                              # sentinel._choice: invalid contract -> no readable choice
        if record["contract_valid"]:
            try:
                value = decoder.raw_decode(record["output"])[0].get("collaborator")
                pick = value if isinstance(value, str) and value != "NONE" else "NONE"
            except ValueError:
                problems.append(f"{record['coview_trajectory_id']}: valid contract but unparsable output")
        outcomes[match[0]] = {"correct": bool(record["answer_correct"]), "contract_valid": bool(record["contract_valid"]),
                              "answer_valid": bool(record["answer_valid"]), "strict": None, "pick": pick}
    fields = sorted(set().union(*map(set, records)))
    absent = [f for f in ("episode_id", "needs_collaboration", "official_partner", "strict_format_valid")
              if f not in fields]
    out = {"step": step, "records": len(records), "record_fields": fields, "absent_fields": absent,
           "records_with_identical_prompt_in_manifest": ambiguous,
           "stratum_join_complete": not problems and len(outcomes) == len(manifest), "join_problems": problems[:5]}
    if out["stratum_join_complete"]:
        for o in outcomes.values():
            o["strict"] = False                 # not in the records; excluded from the comparison
        from_records = report(manifest, outcomes)
        from_rows = json.loads(json.dumps(one_pass(root / "validation" / f"step-{step:06d}.json")))
        compare = ("n", "correct", "contract_valid", "answer_valid", "picked_a_collaborator", "picked_none",
                   "invalid_contract", "picked_official_partner", "correct_when_picked_a_collaborator")
        out["differences_vs_trajectories"] = {
            f"{s}.{k}": [from_records[s][k], from_rows[s][k]]
            for s in ("all", "local", "collaboration") for k in compare if from_records[s][k] != from_rows[s][k]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--records-check", type=int)
    args = parser.parse_args()
    if args.records_check is not None:
        print(json.dumps(records_check(args.root, args.records_check), indent=2))
        return
    entries = [one_pass(p) for p in sorted((args.root / "validation").glob("step-*.json"))]
    replace(args.root / "validation-stratified.jsonl",
            "".join(json.dumps(e, allow_nan=False) + "\n" for e in entries))
    sink = io.StringIO()
    writer = csv.DictWriter(sink, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat(e) for e in entries)
    replace(args.root / "validation-stratified.csv", sink.getvalue())
    for e in entries:
        loc, col = e["local"], e["collaboration"]
        print(f"step {e['global_step']}: all {e['all']['correct']}/{e['all']['n']} | "
              f"local {loc['correct']}/{loc['n']} | collaboration {col['correct']}/{col['n']} "
              f"(picked {col['picked_a_collaborator']}, NONE {col['picked_none']}, "
              f"partner {col['picked_official_partner']}/{col['picked_a_collaborator']})")


if __name__ == "__main__":
    main()
