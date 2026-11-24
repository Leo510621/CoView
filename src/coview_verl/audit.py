"""Read-only, CPU-only evidence gate for the first two actual verl updates.

Run ``python -m coview_verl.audit --run-root RUN`` on the artifact host. This
module reads JSON/JSONL and file metadata only: no torch, model loading, API,
network, optimizer, writes or content hashes. Missing evidence means pending;
contradictory completed evidence means fail. stdout is one JSON document.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path


from collab_vlm.research_plan.protocol import SIGNED_CONTRAST_METRICS, collaboration_contrast


class MissingEvidence(ValueError):
    pass


class InvalidEvidence(ValueError):
    pass


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidEvidence(f"{name} is not a finite recorded number")
    return float(value)


def equal(actual, expected, name, *, tolerance=1e-8):
    actual = number(actual, name)
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise InvalidEvidence(f"{name}: recorded {actual}, recomputed {expected}")


def timestamp(row):
    try:
        value = datetime.fromisoformat(row["at"])
        if value.tzinfo is None:
            raise ValueError("timezone missing")
        return value.timestamp()
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidEvidence("receipt has no valid timezone-aware timestamp") from error


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise MissingEvidence(f"missing receipt: {path}")
    result = []
    with path.open() as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                if not line.endswith("\n"):
                    raise MissingEvidence(
                        f"incomplete last JSONL record: {path}:{index}"
                    ) from error
                raise InvalidEvidence(f"malformed complete JSONL record: {path}:{index}") from error
            if not isinstance(row, dict):
                raise InvalidEvidence(f"receipt is not an object: {path}:{index}")
            row = dict(row, _source=str(path), _line=index)
            row["_time"] = timestamp(row)
            result.append(row)
    return result


def reference(row):
    return {"file": row["_source"], "line": row["_line"], "at": row["at"]}


def standardize(values, floor):
    if len(values) < 2:
        raise InvalidEvidence("same-question group has fewer than two trajectories")
    mean = math.fsum(values) / len(values)
    if all(value == values[0] for value in values):
        return [0.0] * len(values)
    centered = [value - mean for value in values]
    std = math.sqrt(math.fsum(value * value for value in centered) / (len(values) - 1))
    return [value / max(std, floor) for value in centered]


def generation_audit(row):
    extra = row.get("extra", {})
    generation = extra.get("generation")
    if not isinstance(generation, dict) or not isinstance(generation.get("contract"), dict):
        raise MissingEvidence("actual contract generation record missing")
    spans = [extra.get(key) for key in ("contract_tokens", "tool_tokens", "answer_tokens")]
    if any(type(value) is not int or value < 0 for value in spans) or spans[0] < 1:
        raise InvalidEvidence("invalid action span lengths")
    c, t, a = spans
    response, mask, behavior = (
        row.get(key) for key in ("response_ids", "action_mask", "behavior_logprobs")
    )
    if not all(isinstance(value, list) for value in (response, mask, behavior)):
        raise MissingEvidence("sampled action IDs, mask or behavior probabilities absent")
    if (
        len(response) != c + t + a
        or len(behavior) != len(response)
        or mask != [1] * c + [0] * t + [1] * a
    ):
        raise InvalidEvidence("action span/mask/token alignment changed")
    if any(type(token) is not int or token < 0 for token in response):
        raise InvalidEvidence("sampled token IDs are not actual integers")
    for lp in behavior:
        if number(lp, "sampled behavior log probability") > 0:
            raise InvalidEvidence("sampled behavior log probability is positive")
    if any(lp != 0 for lp in behavior[c : c + t]):
        raise InvalidEvidence("tool/context span has nonzero behavior action probability")
    stages = [("contract", 0, c)] + ([("answer", c + t, a)] if a else [])
    for stage, begin, length in stages:
        generated = generation.get(stage)
        if not isinstance(generated, dict):
            raise MissingEvidence(f"actual {stage} generation missing")
        if generated.get("backend") != "vllm" or generated.get("actor_version") != row.get(
            "actor_version"
        ):
            raise InvalidEvidence(f"{stage} lacks matching actual vLLM policy provenance")
        if generated.get("token_ids") != response[begin : begin + length]:
            raise InvalidEvidence(f"{stage} actual sampled IDs differ from the trained action")
        lps = generated.get("logprobs")
        if not isinstance(lps, list) or len(lps) != length:
            raise MissingEvidence(f"{stage} actual sampled log probabilities missing")
        for actual, recorded in zip(lps, behavior[begin : begin + length]):
            equal(actual, recorded, f"{stage} behavior log probability")
        if not generated.get("adapter_route") or not generated.get("generation_batch_id"):
            raise MissingEvidence(f"{stage} actual adapter route/generation receipt missing")
        if (
            not isinstance(generated.get("prompt_token_ids"), list)
            or not generated["prompt_token_ids"]
        ):
            raise MissingEvidence(f"{stage} actual prompt IDs missing")
    provenance = extra.get("generation_provenance", {})
    fresh = (
        provenance.get("generation_reused") is False and provenance.get("fresh_generation") is True
    )
    reused = (
        provenance.get("generation_reused") is True
        and provenance.get("fresh_generation") is False
        and provenance.get("reuse_kind") == "complete_unupdated_batch"
        and provenance.get("source_actor_version") == 0
        and row.get("actor_version") == 0
    )
    if not fresh and not reused:
        raise MissingEvidence(
            "live generation or explicit unupdated complete-batch provenance not established"
        )
    return {
        "backend": "vllm",
        "actor_version": row["actor_version"],
        "contract_action_tokens": c,
        "answer_action_tokens": a,
        "masked_context_tokens": t,
        "actual_stages": [stage for stage, _, _ in stages],
        "generation_mode": "fresh" if fresh else "reused_complete_batch",
    }


def reused_batch_audit(batch, rows, path_maps):
    """Bind a reused initial batch to its untouched measured source records."""
    if batch.get("generation_mode") != "reused_complete_batch":
        if any(
            row.get("extra", {}).get("generation_provenance", {}).get("generation_reused") is True
            for row in rows
        ):
            raise InvalidEvidence("reused trajectories lack an explicit reused-batch receipt")
        return {"generation_mode": "fresh"}
    if batch.get("global_step") != 1 or batch.get("actor_version") != 0:
        raise InvalidEvidence("saved batch reuse is limited to the initial unupdated policy")
    receipt_path = resolve_path(batch.get("reuse_receipt", ""), path_maps)
    if not receipt_path.is_file():
        raise MissingEvidence("complete-batch reuse validation receipt missing")
    receipt = json.loads(receipt_path.read_text())
    required_receipt = {
        "schema": "coview-complete-unupdated-batch-reuse-v1",
        "global_step": 1,
        "actor_version": 0,
        "trajectories": 8,
        "questions": 2,
        "source_has_optimizer_updates": False,
        "original_packets_unchanged": True,
        "prompt_ids_and_planner_pixels_equal": True,
        "new_generation_calls": 0,
        "new_api_calls": 0,
        "training_dropout_zero": True,
        "hf_anchor": "recomputed_by_official_compute_log_prob",
    }
    if not isinstance(receipt, dict) or any(
        type(receipt.get(key)) is not type(value) or receipt.get(key) != value
        for key, value in required_receipt.items()
    ):
        raise InvalidEvidence(
            "complete-batch reuse receipt lacks the required explicit recovery facts"
        )
    rng = receipt.get("rng", {})
    if (
        not isinstance(rng, dict)
        or rng.get("restored") != "official_checkpoint_zero"
        or any(
            rng.get(key) is not False
            for key in (
                "post_rollout_rng_available",
                "post_rollout_rng_restored",
                "rng_manually_changed",
            )
        )
    ):
        raise InvalidEvidence("reuse receipt must explicitly deny a post-rollout RNG restore")
    source_attempts, source_runs, originals_by_attempt = set(), set(), {}
    for row in rows:
        extra = row.get("extra", {})
        provenance = extra.get("generation_provenance", {})
        if (
            provenance.get("reuse_kind") != "complete_unupdated_batch"
            or provenance.get("fresh_generation") is not False
            or provenance.get("generation_reused") is not True
            or provenance.get("source_actor_version") != 0
        ):
            raise InvalidEvidence("cached batch mixed fresh or unsupported provenance")
        source_attempt = resolve_path(provenance["source_attempt"], path_maps).resolve()
        source_run = resolve_path(provenance["source_run"], path_maps).resolve()
        source_attempts.add(str(source_attempt))
        source_runs.add(str(source_run))
        if source_attempt not in originals_by_attempt:
            originals_by_attempt[source_attempt] = read_jsonl(source_attempt / "trajectories.jsonl")
        originals = originals_by_attempt[source_attempt]
        index = provenance.get("source_row")
        if type(index) is not int or index != row.get("row") or not 0 <= index < len(originals):
            raise InvalidEvidence("cached trajectory reordered its original batch")
        original = originals[index]
        original_provenance = original.get("extra", {}).get("generation_provenance", {})
        if (
            original_provenance.get("fresh_generation") is not True
            or original_provenance.get("generation_reused") is not False
        ):
            raise InvalidEvidence("cached batch source is not an original live trajectory")
        if provenance.get("source_trajectory_id") != original["extra"].get("rollout_id"):
            raise InvalidEvidence("cached trajectory is not bound to its original rollout ID")
        for key in (
            "episode_id",
            "actor_version",
            "response_ids",
            "action_mask",
            "behavior_logprobs",
            "reward",
        ):
            if row.get(key) != original.get(key):
                raise InvalidEvidence(f"cached trajectory changed original {key}")
        for key in (
            "generation",
            "reward",
            "rollout_id",
            "selected_answer",
            "target",
            "contract_valid",
            "answer_valid",
            "probabilities",
            "option_log_likelihoods",
            "option_score_audits",
        ):
            if extra.get(key) != original["extra"].get(key):
                raise InvalidEvidence(f"cached trajectory changed measured {key}")
    if len(source_attempts) != 1 or len(source_runs) != 1 or len(rows) != 8:
        raise InvalidEvidence("reused initial batch is not one complete 8-trajectory source")
    source_run = Path(next(iter(source_runs)))
    source_attempt = Path(next(iter(source_attempts)))
    current_run = Path(batch["_source"]).parent.resolve()
    if (
        source_attempt.parent.name != "rollouts"
        or source_attempt.parent.parent != source_run
        or source_run == current_run
    ):
        raise InvalidEvidence("reuse source attempt is not bound to its distinct preserved run")
    for key, expected in (("source_run", source_run), ("source_attempt", source_attempt)):
        if (
            not isinstance(receipt.get(key), str)
            or resolve_path(receipt[key], path_maps).resolve() != expected
        ):
            raise InvalidEvidence(f"reuse receipt {key} differs from the raw trajectory provenance")
    originals = originals_by_attempt[source_attempt]
    if len(originals) != 8 or [row.get("row") for row in originals] != list(range(8)):
        raise InvalidEvidence("source raw trajectory denominator/order is not exactly eight")
    mappings = [
        {
            "row": row["row"],
            "source_uid": original.get("uid"),
            "current_uid": row.get("uid"),
            "episode_id": row["episode_id"],
            "trajectory_id": row["extra"]["rollout_id"],
        }
        for row, original in zip(rows, originals)
    ]
    if receipt.get("group_mapping") != mappings:
        raise InvalidEvidence(
            "reuse receipt group mapping differs from the original/current raw rows"
        )
    for records in (originals, rows):
        uids = [row.get("uid") for row in records]
        episodes = [row.get("episode_id") for row in records]
        if (
            not all(isinstance(value, str) and value for value in uids + episodes)
            or len(set(uids)) != 2
            or len(set(episodes)) != 2
            or uids[:4] != [uids[0]] * 4
            or uids[4:] != [uids[4]] * 4
            or episodes[:4] != [episodes[0]] * 4
            or episodes[4:] != [episodes[4]] * 4
        ):
            raise InvalidEvidence("reused batch is not two ordered complete same-question groups")
    methods = []
    for run in (source_run, current_run):
        path = run / "method-config.json"
        if not path.is_file():
            raise MissingEvidence("source/current saved-batch scientific method snapshot missing")
        method = json.loads(path.read_text())
        if not isinstance(method, dict):
            raise InvalidEvidence("saved-batch scientific method snapshot is not an object")
        method.pop("output_root", None)
        methods.append(method)
    if methods[0] != methods[1]:
        raise InvalidEvidence("saved-batch scientific method changed beyond output_root")

    def worker_events(path):
        events, current_pid = read_jsonl(path), None
        for event in events:
            if event.get("event") == "worker_initialized":
                current_pid = event.get("pid")
            event["_worker_pid"] = event.get("pid", current_pid)
        return events

    source_events = worker_events(source_run / "framework.jsonl")
    complete = [
        event
        for event in source_events
        if event.get("event") == "complete_rollout_batch"
        and resolve_path(event.get("evidence", ""), path_maps).resolve() == source_attempt
        and event.get("global_step") == 1
        and event.get("trajectories") == 8
        and event.get("questions") == 2
        and event.get("actor_version") == 0
    ]
    if len(complete) != 1 or any(
        event.get("event") == "actual_optimizer_update" for event in source_events
    ):
        raise InvalidEvidence("source batch lacks a unique completed, unupdated initial run")
    raw_complete = {key: value for key, value in complete[0].items() if not key.startswith("_")}
    if receipt.get("complete_receipt") != raw_complete:
        raise InvalidEvidence("reuse receipt is not bound to the actual source batch completion")
    current_events = worker_events(current_run / "framework.jsonl")

    def restored_parent(events, completed):
        before = completed["_time"]
        pid = completed.get("pid", completed.get("_worker_pid"))
        if pid is None:
            initialized = [
                event
                for event in events
                if event.get("event") == "worker_initialized" and event["_time"] <= before
            ]
            pid = initialized[-1].get("pid") if initialized else None
        if type(pid) is not int:
            raise MissingEvidence("saved-batch worker PID cannot be established")
        initialized = [
            event
            for event in events
            if event.get("event") == "worker_initialized"
            and event.get("pid") == pid
            and event["_time"] <= before
        ]
        if not initialized:
            raise MissingEvidence("saved-batch worker initialization evidence missing")
        initialized_at = initialized[-1]["_time"]
        loaded = [
            event
            for event in events
            if event.get("event") in ("official_checkpoint_loaded", "official_fresh_model_ready")
            and event.get("_worker_pid") == pid
            and initialized_at <= event["_time"] < before
        ]
        if not loaded:
            raise MissingEvidence(
                "saved-batch source/current worker lacks initial checkpoint restore evidence"
            )
        last = loaded[-1]
        if last.get("event") != "official_checkpoint_loaded" or last.get("optimizer_steps") != 0:
            raise InvalidEvidence(
                "saved-batch worker's last restore is not its initial checkpoint zero"
            )
        path = resolve_path(last["path"], path_maps).resolve()
        parent = path.parent if path.name == "actor" else path
        if parent.name != "global_step_0":
            raise InvalidEvidence("saved batch restore does not name global_step_0")
        return parent, last, pid

    source_parent, source_loaded, source_pid = restored_parent(source_events, complete[0])
    current_parent, current_loaded, current_pid = restored_parent(current_events, batch)
    if source_parent != current_parent:
        raise InvalidEvidence(
            "cached batch was not resumed from its original exact initial checkpoint"
        )
    for key in ("checkpoint", "actual_restored_checkpoint"):
        if (
            not isinstance(receipt.get(key), str)
            or resolve_path(receipt[key], path_maps).resolve() != current_parent
        ):
            raise InvalidEvidence(f"reuse receipt {key} differs from the actual worker restore")
    for records, loaded, completed in (
        (originals, source_loaded, complete[0]),
        (rows, current_loaded, batch),
    ):
        if any(not loaded["_time"] <= timestamp(row) <= completed["_time"] for row in records):
            raise InvalidEvidence(
                "saved-batch trajectory timestamps lie outside their worker restore/completion"
            )
    restores = read_jsonl(source_run / "trainer-events.jsonl")
    raw_restore = receipt.get("restore_receipt")
    matching_restores = [
        event
        for event in restores
        if {key: value for key, value in event.items() if not key.startswith("_")} == raw_restore
    ]
    if (
        len(matching_restores) != 1
        or not isinstance(raw_restore, dict)
        or raw_restore.get("event") != "official_restore_complete"
        or raw_restore.get("global_step") != 0
        or raw_restore.get("official_trainloader_restore") is not True
        or resolve_path(raw_restore.get("restored_from", ""), path_maps).resolve() != source_parent
        or not source_loaded["_time"]
        <= matching_restores[0]["_time"]
        <= min(timestamp(row) for row in originals)
    ):
        raise InvalidEvidence("reuse receipt lacks its exact source checkpoint/data-cursor restore")
    return {
        "generation_mode": "reused_complete_batch",
        "source_run": str(source_run),
        "source_attempt": str(source_attempt),
        "validation_receipt": str(receipt_path),
        "source_completed_batch": reference(complete[0]),
        "source_worker_pid": source_pid,
        "current_worker_pid": current_pid,
        "source_checkpoint_restore": reference(source_loaded),
        "current_checkpoint_restore": reference(current_loaded),
        "scientific_method_unchanged": True,
        "post_rollout_rng_restore_claimed": False,
        "note": "Original live GPU trajectories reused; HF anchor recomputed; not fresh generation.",
    }


def trajectory_audit(row, *, collaboration_weight=2.0, expected_metric=None, expected_credit=None):
    extra, reward = row.get("extra", {}), row.get("extra", {}).get("reward")
    if (
        extra.get("execution_mode") != "training_rollout"
        or extra.get("training_eligible") is not True
    ):
        raise InvalidEvidence("completed training batch contains ineligible/evaluation trajectory")
    if not isinstance(reward, dict) or reward.get("reward") is None:
        raise MissingEvidence("trajectory has no measured training reward")
    weights = reward.get("weights")
    expected_weights = {
        "answer": 1.0,
        "format": 0.1,
        "communication": 0.05,
        "collaboration": collaboration_weight,
    }
    if not isinstance(weights, dict):
        raise MissingEvidence("actual reward weights missing")
    for key, value in expected_weights.items():
        equal(weights.get(key), value, f"weight.{key}")
    n, correct = reward.get("needs_collaboration"), reward.get("answer_correct")
    if type(n) not in (bool, int) or n not in (0, 1) or type(correct) is not bool:
        raise InvalidEvidence("necessity/correctness labels missing or malformed")
    if extra.get("contract_valid") is True:
        selected = extra.get("selected_answer")
        if "target" not in extra or "answer_valid" not in extra:
            raise MissingEvidence("answer/target outcome missing")
        if correct != (extra["answer_valid"] is True and selected == extra["target"]):
            raise InvalidEvidence(
                "recorded answer correctness disagrees with actual selected answer"
            )
    elif extra.get("contract_valid") is not False or correct:
        raise InvalidEvidence("invalid contract cannot have a correct final answer")
    violations, blocks = reward.get("format_violations"), reward.get("remote_blocks")
    if type(violations) is not int or violations < 0 or type(blocks) is not int or blocks < 0:
        raise MissingEvidence("actual format violations/remote area missing")
    answer = float(correct)
    format_penalty, cost = 0.1 * violations, 0.05 * blocks / 256.0
    equal(reward.get("answer_reward"), answer, "answer reward")
    equal(reward.get("format_penalty"), format_penalty, "format penalty")
    equal(reward.get("communication_penalty"), cost, "communication penalty")
    no_remote = reward.get("no_collaboration") is True or extra.get("no_collaboration") is True
    if no_remote and blocks != 0:
        raise InvalidEvidence("NONE has nonzero remote area")
    task = math.fsum((answer, -format_penalty, -cost))
    j = reward.get("Jswap")
    measured = j is not None
    credit_source = reward.get("planner_credit", "replacement")
    use_decision = credit_source == "no_remote" and n and correct and not no_remote
    decision_delta = None
    if measured:
        j = number(j, "J")
        selected = extra.get("selected_answer")
        probabilities = extra.get("probabilities")
        likelihoods = extra.get("option_log_likelihoods")
        score_audits = extra.get("option_score_audits")
        metric = reward.get("contrast_metric")
        if metric not in SIGNED_CONTRAST_METRICS or (
            expected_metric is not None and metric != expected_metric
        ):
            raise InvalidEvidence("measured contrast differs from configured signed linear metric")
        if credit_source not in ("replacement", "no_remote") or (
            expected_credit is not None and credit_source != expected_credit
        ):
            raise InvalidEvidence("measured planner credit differs from method configuration")
        replacements = ("local", "cross", "same")
        names = ("original", *replacements) + (("no_remote",) if use_decision else ())
        if any(
            not isinstance(value, dict) or set(value) != set(names)
            for value in (probabilities, likelihoods, score_audits)
        ):
            raise MissingEvidence(
                "measured J lacks complete actual four-condition candidate scores"
            )
        selected_scores, label_set = {}, None
        for name in names:
            probs, lls, audit = probabilities[name], likelihoods[name], score_audits[name]
            if (
                not isinstance(probs, dict)
                or not isinstance(lls, dict)
                or len(probs) < 2
                or set(probs) != set(lls)
            ):
                raise InvalidEvidence("candidate maps do not have identical complete label sets")
            if label_set is not None and set(probs) != label_set:
                raise InvalidEvidence("labels changed between image conditions")
            label_set = set(probs)
            if selected not in probs or audit.get("fixed_selected_answer") != selected:
                raise InvalidEvidence("four conditions did not retain the fixed V0 selected answer")
            if (
                audit.get("actor_version") != row["actor_version"]
                or audit.get("status") != "measured"
            ):
                raise InvalidEvidence("condition score lacks same-policy measured provenance")
            finite_lls = {
                key: number(value, "candidate log likelihood") for key, value in lls.items()
            }
            offset = max(finite_lls.values())
            denominator = math.fsum(math.exp(value - offset) for value in finite_lls.values())
            for label, ll in finite_lls.items():
                equal(
                    probs[label],
                    math.exp(ll - offset) / denominator,
                    f"{name} normalized P({label})",
                )
            selected_scores[name] = number(probs[selected], "selected answer probability")
        expected_j = collaboration_contrast(
            selected_scores["original"],
            {name: selected_scores[name] for name in replacements},
            metric=metric,
        )["value"]
        equal(j, expected_j, "replacement contrast")
        for key, name in zip(("S0", "S1", "S2", "S3"), names):
            if key in reward:
                equal(reward[key], selected_scores[name], key)
        if use_decision:
            equal(reward.get("S_no_remote"), selected_scores["no_remote"], "S_no_remote")
            decision_delta = selected_scores["original"] - selected_scores["no_remote"]
            equal(reward.get("D_no_remote"), decision_delta, "no-remote decision contrast")
    elif n and correct and not no_remote:
        raise InvalidEvidence("active collaboration channel has missing J")
    expected_partner = reward.get("official_partner")
    actual_partner = (extra.get("contract") or {}).get("collaborator")
    match = actual_partner == expected_partner if expected_partner is not None else None
    if reward.get("partner_matches") is not match:
        raise InvalidEvidence("recorded partner match disagrees with the executed contract")
    credit = decision_delta if use_decision else j
    collaboration = float(credit) if n and correct and not no_remote else 0.0
    if match is False and collaboration > 0.0:
        collaboration = 0.0
    bonus = collaboration_weight * collaboration
    total = math.fsum((task, bonus))
    equal(reward.get("collaboration_reward"), bonus, "weighted collaboration reward")
    equal(reward.get("reward"), total, "raw reward")
    equal(row.get("reward"), total, "trajectory scalar reward")
    if "total" in reward:
        equal(reward["total"], total, "reward.total")
    generation = generation_audit(row)
    return {
        "trajectory_id": extra.get("rollout_id"),
        "question_group_id": row.get("uid"),
        "episode_id": row.get("episode_id"),
        "R": total,
        "T": task,
        "C": collaboration,
        "J": j,
        "needs_collaboration": bool(n),
        "answer_correct": correct,
        "partner_matches": match,
        "contract_valid": extra["contract_valid"],
        "no_remote": no_remote,
        "four_condition_scored": measured,
        **({"D_no_remote": decision_delta} if use_decision else {}),
        "generation": generation,
        "source": reference(row),
    }


def batch_advantages(
    trajectories,
    *,
    group_size=4,
    questions_per_update=2,
    task_weight=1.0,
    collaboration_weight=2.0,
    variance_floor=1e-4,
    mode="gdpo_two_channel",
    stage_credit=False,
    collaboration_range_floor=None,
):
    groups = defaultdict(list)
    for row in trajectories:
        groups[row["question_group_id"]].append(row)
    if len(groups) != questions_per_update or any(
        len(group) != group_size for group in groups.values()
    ):
        raise InvalidEvidence(
            "completed batch is not the configured number of complete same-question groups"
        )
    ids, combined, task_only = [], [], []
    range_records, filtered_ids = [], set()
    if collaboration_range_floor is not None:
        floor = number(collaboration_range_floor, "collaboration range threshold")
        if floor < 0 or not stage_credit:
            raise InvalidEvidence(
                "collaboration range filter requires a nonnegative threshold and planner-only credit"
            )
    for group_id, group in groups.items():
        ids.extend(row["trajectory_id"] for row in group)
        filtered = False
        if collaboration_range_floor is not None:
            effective = [number(row["C"], "effective collaboration channel") for row in group]
            spread = max(effective) - min(effective)
            filtered = spread < floor
            range_records.append({"uid": str(group_id), "range": spread, "filtered": filtered})
            if filtered:
                filtered_ids.update(row["trajectory_id"] for row in group)
        if mode == "mean_only":
            for key, output in (("R", combined), ("T", task_only)):
                mean = math.fsum(row[key] for row in group) / group_size
                output.extend(row[key] - mean for row in group)
        elif mode == "gdpo_two_channel":
            tz = standardize([row["T"] for row in group], variance_floor)
            cz = (
                [0.0] * group_size
                if filtered
                else standardize([row["C"] for row in group], variance_floor)
            )
            combined.extend(task_weight * t + collaboration_weight * c for t, c in zip(tz, cz))
            task_only.extend(task_weight * t for t in tz)
        else:
            raise InvalidEvidence("unsupported CoView advantage mode")
    if len(set(ids)) != len(ids) or any(not isinstance(tid, str) or not tid for tid in ids):
        raise InvalidEvidence("logical trajectory IDs missing or duplicated")
    if mode == "gdpo_two_channel":
        combined = standardize(combined, variance_floor)
        task_only = standardize(task_only, variance_floor)
    plans, tasks = dict(zip(ids, combined)), dict(zip(ids, task_only))
    if stage_credit:
        for row in trajectories:
            tid = row["trajectory_id"]
            if tid in filtered_ids:
                plans[tid] = tasks[tid]
            elif row["partner_matches"] is False:
                plans[tid] = min(plans[tid], tasks[tid])
    answers = {
        row["trajectory_id"]: (
            tasks[row["trajectory_id"]] if stage_credit else plans[row["trajectory_id"]]
        )
        for row in trajectories
        if row["generation"]["answer_action_tokens"]
    }
    delta = {tid: plans[tid] - tasks[tid] for tid in ids}
    diagnostic = {
        "normalization_unit": "logical_trajectory",
        "estimator": mode,
        "credit_scope": "planner_only" if stage_credit else "historical_uniform",
        "answer_advantages": answers,
        "collaboration_changes_advantages": any(abs(value) > 1e-12 for value in delta.values()),
        "max_advantage_delta_without_collaboration": max(abs(value) for value in delta.values()),
        "usable_signal": any(value != 0 for value in (*plans.values(), *answers.values())),
    }
    if collaboration_range_floor is not None:
        diagnostic["collaboration_range_filter"] = {"threshold": floor, "groups": range_records}
    return plans, diagnostic


def recorded_collaboration_floor(actor_diagnostic, training):
    """Historical runs have neither a configured floor nor a filter receipt."""
    if "collaboration_range_filter" not in actor_diagnostic:
        if "collaboration_range_floor" in training:
            raise MissingEvidence("configured collaboration range filter has no actor receipt")
        return None
    receipt = actor_diagnostic["collaboration_range_filter"]
    if not isinstance(receipt, dict):
        raise InvalidEvidence("collaboration range receipt must be an object")
    floor = number(receipt.get("threshold"), "recorded collaboration range threshold")
    if "collaboration_range_floor" in training:
        expected = number(
            training["collaboration_range_floor"], "configured collaboration range threshold"
        )
        equal(floor, expected, "recorded collaboration range threshold", tolerance=0.0)
    return floor


def check_collaboration_filter(receipt, expected):
    """Verify the actor's group decisions independently of packet ordering."""
    recorded = receipt.get("groups")
    recomputed = {group["uid"]: group for group in expected["groups"]}
    if not isinstance(recorded, list) or len(recorded) != len(recomputed):
        raise InvalidEvidence("collaboration range receipt does not cover the complete batch")
    for entry in recorded:
        if not isinstance(entry, dict) or not isinstance(entry.get("uid"), str):
            raise InvalidEvidence("collaboration range receipt lacks a question-group ID")
        group = recomputed.pop(entry["uid"], None)
        if group is None:
            raise InvalidEvidence("duplicate or unknown collaboration range question-group ID")
        equal(
            entry.get("range"),
            group["range"],
            "effective within-question collaboration range",
            tolerance=1e-12,
        )
        if entry.get("filtered") is not group["filtered"]:
            raise InvalidEvidence(
                "collaboration range decision contradicts the observed group spread"
            )


def resolve_path(value, path_maps):
    value = str(value)
    for source, target in path_maps:
        if value == source or value.startswith(source.rstrip("/") + "/"):
            return Path(target + value[len(source) :])
    return Path(value)


def checkpoint_audit(record, path_maps):
    folder = resolve_path(record.get("checkpoint", ""), path_maps)
    files = record.get("files")
    if not folder.is_dir() or not isinstance(files, list):
        raise MissingEvidence(f"checkpoint directory/inventory missing: {folder}")
    required = {"model": [], "optimizer": [], "rng_scheduler": [], "data_cursor": []}
    for name in files:
        file = folder / name
        if not file.is_file() or file.stat().st_size <= 0:
            raise MissingEvidence(f"checkpoint recorded payload missing/empty: {file}")
        basename = file.name
        category = (
            "model"
            if basename.startswith("model_world_size_")
            else "optimizer"
            if basename.startswith("optim_world_size_")
            else "rng_scheduler"
            if basename.startswith("extra_state_world_size_")
            else "data_cursor"
            if name == "data.pt"
            else None
        )
        if category:
            required[category].append({"file": name, "bytes": file.stat().st_size})
    if any(not values for values in required.values()):
        raise MissingEvidence("checkpoint lacks model/optimizer/extra-state/data-cursor payloads")
    return {
        "checkpoint": str(folder),
        "global_step": record.get("global_step"),
        "payloads": required,
        "source": reference(record),
        "verification_scope": "nonempty files and official completion receipt; no tensor payload load",
    }


def audit_run(
    run_roots,
    *,
    path_maps=(),
    group_size=4,
    questions_per_update=2,
    collaboration_weight=2.0,
    variance_floor=1e-4,
):
    result = {
        "schema": "coview-verl-two-actual-update-gate-v1",
        "checked_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "read_only": True,
        "run_roots": [str(Path(root).resolve()) for root in run_roots],
        "decision": "pending",
        "failures": [],
        "pending": [],
        "updates": [],
        "limits": [
            "No API/GPU calls or optimizer execution",
            "No accuracy-gain claim",
            "Pixel equality and loaded RNG tensor equality are not independently checked here",
            "Token-probability replay is not rerun; sampled LPs/masks and recorded IS diagnostics are audited",
        ],
    }
    framework, trainer = [], []

    def attempt(fn):
        try:
            return fn()
        except MissingEvidence as error:
            result["pending"].append(str(error))
        except OSError as error:
            result["pending"].append(f"artifact access failed: {error}")
        except (InvalidEvidence, KeyError, TypeError, ValueError) as error:
            result["failures"].append(str(error))
        return None

    for root in run_roots:
        for name, target in (("framework.jsonl", framework), ("trainer-events.jsonl", trainer)):
            rows = attempt(lambda root=root, name=name: read_jsonl(Path(root) / name))
            if rows is not None:
                current_pid = None
                for row in rows:
                    if row.get("event") == "worker_initialized":
                        current_pid = row.get("pid")
                    row["_worker_pid"] = row.get("pid", current_pid)
                target.extend(rows)
    framework.sort(key=lambda row: (row["_time"], row["_source"], row["_line"]))
    trainer.sort(key=lambda row: (row["_time"], row["_source"], row["_line"]))
    actual = [row for row in framework if row.get("event") == "actual_optimizer_update"]
    result["actual_optimizer_update_receipts"] = len(actual)
    result["zero_variance_skips"] = sum(
        row.get("event") == "zero_variance_batch_skipped" for row in framework
    )
    checkpoints = [row for row in trainer if row.get("event") == "official_checkpoint_complete"]
    selected, completed_batches = [], []
    for step in (1, 2):
        candidates = [row for row in actual if row.get("optimizer_steps") == step]
        if not candidates:
            result["pending"].append(f"actual optimizer update {step} not recorded")
            continue
        if len(candidates) != 1:
            result["pending"].append(
                f"optimizer step {step} has multiple receipts; lineage requires review"
            )
            continue
        update = candidates[0]
        selected.append(update)

        def review_update():
            if (
                update.get("finite_parameters") is not True
                or update.get("changed_elements", 0) <= 0
                or update.get("official_update_policy") is not True
                or update.get("official_optimizer_step") is not True
            ):
                raise InvalidEvidence(
                    f"update {step} lacks a finite nonzero official optimizer change"
                )
            if update.get("gradient_norm") is None:
                raise MissingEvidence(f"update {step} finite gradient receipt missing")
            gradients = (
                update["gradient_norm"]
                if isinstance(update["gradient_norm"], list)
                else [update["gradient_norm"]]
            )
            if len(gradients) != 1:
                raise InvalidEvidence(
                    "one actual optimizer update must have exactly one gradient-norm reading"
                )
            if number(gradients[0], "gradient norm") < 0:
                raise InvalidEvidence("negative gradient norm")
            preceding = [
                row
                for row in framework
                if row["_time"] <= update["_time"]
                and row.get("event") == "complete_rollout_batch"
                and row.get("actor_version") == step - 1
                and row.get("_worker_pid") == update.get("_worker_pid")
            ]
            if not preceding:
                raise MissingEvidence(f"update {step} has no completed rollout batch")
            batch = preceding[-1]
            if (
                batch.get("trajectories") != group_size * questions_per_update
                or batch.get("questions") != questions_per_update
            ):
                raise InvalidEvidence("completed rollout receipt has wrong batch denominator")
            rows = read_jsonl(resolve_path(batch["evidence"], path_maps) / "trajectories.jsonl")
            if len(rows) != group_size * questions_per_update or sorted(
                row.get("row") for row in rows
            ) != list(range(len(rows))):
                raise InvalidEvidence(
                    "complete batch raw trajectory denominator does not match receipt"
                )
            if any(row.get("actor_version") != step - 1 for row in rows):
                raise InvalidEvidence("rollout batch mixed actor versions")
            reuse = reused_batch_audit(batch, rows, path_maps)
            if step == 2 and reuse["generation_mode"] != "fresh":
                raise InvalidEvidence("post-restore second batch must use fresh live generation")
            probes = [
                row
                for row in framework
                if row.get("event") == "pre_update_probability_audit"
                and row.get("optimizer_steps") == step - 1
                and batch["_time"] <= row["_time"] <= update["_time"]
            ]
            if not probes:
                raise MissingEvidence(
                    f"update {step} pre-update probability/advantage audit missing"
                )
            probe = probes[-1]
            method_path = Path(batch["_source"]).parent / "method-config.json"
            method = json.loads(method_path.read_text()) if method_path.is_file() else {}
            training = method.get("training", {})
            mode = training.get("advantage_mode", "gdpo_two_channel")
            weight = method.get("reward", {}).get("collaboration", collaboration_weight)
            actor_diagnostic = probe.get("advantage_diagnostic") or {}
            stage_credit = actor_diagnostic.get("collaboration_credit") == "planner_only"
            if stage_credit != ("planner_advantages" in probe or "answer_advantages" in probe):
                raise InvalidEvidence("stage-specific actor receipt and credit scope disagree")
            floor = recorded_collaboration_floor(actor_diagnostic, training)
            reward_config = method.get("reward", {})
            checked = [
                trajectory_audit(
                    row,
                    collaboration_weight=weight,
                    expected_metric=reward_config.get("contrast_metric"),
                    expected_credit=reward_config.get("planner_credit", "replacement"),
                )
                for row in rows
            ]
            advantages, diagnostic = batch_advantages(
                checked,
                group_size=group_size,
                questions_per_update=questions_per_update,
                collaboration_weight=weight,
                variance_floor=variance_floor,
                mode=mode,
                stage_credit=stage_credit,
                collaboration_range_floor=floor,
            )
            if floor is not None:
                check_collaboration_filter(
                    actor_diagnostic["collaboration_range_filter"],
                    diagnostic["collaboration_range_filter"],
                )
            if not diagnostic["usable_signal"]:
                raise InvalidEvidence(
                    "a zero-advantage batch was counted as an actual optimizer update"
                )
            tids, recorded_advantages = probe.get("trajectory_ids"), probe.get("advantages")
            if not isinstance(tids, list) or not isinstance(recorded_advantages, list):
                raise MissingEvidence(
                    "pre-update advantage order is not bound to actual trajectory IDs"
                )
            if (
                len(tids) != len(advantages)
                or set(tids) != set(advantages)
                or len(recorded_advantages) != len(tids)
            ):
                raise InvalidEvidence(
                    "pre-update trajectory IDs/advantages do not match complete rollout"
                )
            for tid, value in zip(tids, recorded_advantages):
                equal(value, advantages[tid], "actual training advantage", tolerance=2e-6)
            if stage_credit:
                if probe.get("advantages_field") != "planner_advantages":
                    raise InvalidEvidence(
                        "scalar advantage compatibility alias lacks its planner scope"
                    )
                spans = {row["trajectory_id"]: row["generation"] for row in checked}
                for field, component in (
                    ("planner_tokens", "contract_action_tokens"),
                    ("answer_tokens", "answer_action_tokens"),
                ):
                    if probe.get(field) != [spans[tid][component] for tid in tids]:
                        raise InvalidEvidence(f"actor {field} differ from sampled action spans")
                equal(probe.get("context_padding_advantage"), 0.0, "context and padding advantage")
                for field in ("planner_advantages", "answer_advantages"):
                    if len(probe.get(field, [])) != len(tids):
                        raise MissingEvidence(f"per-turn {field} do not cover the complete batch")
                for tid, plan, answer in zip(
                    tids, probe["planner_advantages"], probe["answer_advantages"]
                ):
                    equal(plan, advantages[tid], "planner advantage", tolerance=2e-6)
                    if tid in diagnostic["answer_advantages"]:
                        equal(
                            answer,
                            diagnostic["answer_advantages"][tid],
                            "answer advantage",
                            tolerance=2e-6,
                        )
                    elif answer is not None:
                        raise InvalidEvidence("an unexecuted answer stage was assigned credit")
            action_counts = probe.get("response_action_tokens")
            expected_counts = {
                row["trajectory_id"]: row["generation"]["contract_action_tokens"]
                + row["generation"]["answer_action_tokens"]
                for row in checked
            }
            if not isinstance(action_counts, list) or len(action_counts) != len(tids):
                raise MissingEvidence("pre-update actual action-token counts missing")
            for tid, count in zip(tids, action_counts):
                equal(count, expected_counts[tid], "trained action-token count")
            if probe.get("importance_clipped") is not False:
                raise InvalidEvidence("importance correction was silently clipped")
            log_is = probe.get("trajectory_log_importance")
            if not isinstance(log_is, list) or len(log_is) != len(tids):
                raise MissingEvidence("actual trajectory importance diagnostics missing")
            if any(abs(number(value, "log importance")) >= 20 for value in log_is):
                raise InvalidEvidence("importance correction exceeds the declared numeric range")
            saves = [
                row
                for row in checkpoints
                if row["_time"] >= update["_time"]
                and row.get("global_step") == batch.get("global_step")
            ]
            if not saves:
                raise MissingEvidence(f"update {step} complete checkpoint receipt missing")
            checkpoint = checkpoint_audit(saves[0], path_maps)
            completed_batches.append((step, batch, rows, checkpoint))
            return {
                "optimizer_steps": step,
                "global_step": batch.get("global_step"),
                "changed_elements": update["changed_elements"],
                "gradient_norm": update["gradient_norm"],
                "worker_pid": update.get("_worker_pid"),
                "source": reference(update),
                "batch_source": reference(batch),
                "trajectories": checked,
                "generation_provenance": reuse,
                "advantages": advantages,
                "collaboration_signal": diagnostic,
                "probability_audit_source": reference(probe),
                "checkpoint": checkpoint,
            }

        reviewed = attempt(review_update)
        if reviewed is not None:
            result["updates"].append(reviewed)
    if len(completed_batches) == 2 and len(selected) == 2:

        def review_restore():
            first, second = selected
            first_batch, second_batch = completed_batches[0], completed_batches[1]
            checkpoints_one = Path(first_batch[3]["checkpoint"]).resolve()
            loads = [
                row
                for row in framework
                if row.get("event") == "official_checkpoint_loaded"
                and row.get("optimizer_steps") == 1
                and first["_time"] < row["_time"] < second_batch[1]["_time"]
            ]
            if not loads:
                raise MissingEvidence("new-worker restore of optimizer step 1 is not recorded")
            loaded = loads[-1]
            pid = loaded.get("pid")
            if (
                not isinstance(pid, int)
                or pid == first.get("_worker_pid")
                or pid != second.get("_worker_pid")
            ):
                raise InvalidEvidence(
                    "second update was not performed by a distinct restored worker PID"
                )
            inits = [
                row
                for row in framework
                if row.get("event") == "worker_initialized"
                and row.get("pid") == pid
                and first["_time"] < row["_time"] <= loaded["_time"]
            ]
            if not inits:
                raise MissingEvidence("new worker initialization receipt missing before restore")
            loaded_path = resolve_path(loaded.get("path", ""), path_maps).resolve()
            if loaded_path not in (checkpoints_one, checkpoints_one / "actor"):
                raise InvalidEvidence("restored path is not the verified first-update checkpoint")
            cursor = [
                row
                for row in trainer
                if row.get("event") == "official_restore_complete"
                and row.get("global_step") == first_batch[1]["global_step"]
                and loaded["_time"] <= row["_time"] <= second_batch[1]["_time"]
                and row.get("official_trainloader_restore") is True
            ]
            if not cursor:
                raise MissingEvidence("official training dataloader restore receipt missing")
            if any(row["_time"] < loaded["_time"] for row in second_batch[2]):
                raise InvalidEvidence("second batch trajectories precede the new-worker restore")
            return {
                "new_worker_pid": pid,
                "prior_worker_pid": first.get("_worker_pid"),
                "loaded_optimizer_steps": 1,
                "loaded_checkpoint": str(loaded_path),
                "load_source": reference(loaded),
                "dataloader_source": reference(cursor[-1]),
                "fresh_post_restore_vllm_actor_version": 1,
                "fresh_post_restore_trajectories": len(second_batch[2]),
                "sync_evidence_scope": "actual vLLM generations at actor 1 with registered adapter route after official restore",
            }

        restored = attempt(review_restore)
        if restored is not None:
            result["restore_and_generation"] = restored
    if len(result["updates"]) == 2:
        measured = sum(
            row["four_condition_scored"]
            for update in result["updates"]
            for row in update["trajectories"]
        )
        result["four_condition_trajectory_count"] = measured
        if measured == 0:
            result["pending"].append(
                "no live four-condition-scored trajectory: method scoring path remains uncovered"
            )
    result["decision"] = (
        "fail"
        if result["failures"]
        else "pending"
        if result["pending"]
        or len(result["updates"]) != 2
        or "restore_and_generation" not in result
        else "pass"
    )
    return result


def audit(root):
    """Supervisor entry point: first two actual updates, never global-step count."""
    return audit_run([root])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True)
    parser.add_argument("--path-map", action="append", default=[], metavar="ORIGINAL=LOCAL")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--questions-per-update", type=int, default=2)
    args = parser.parse_args()
    maps = []
    for pair in args.path_map:
        source, separator, target = pair.partition("=")
        if not separator or not source or not target:
            parser.error("--path-map requires ORIGINAL=LOCAL")
        maps.append((source, target))
    report = audit_run(
        args.run_root,
        path_maps=maps,
        group_size=args.group_size,
        questions_per_update=args.questions_per_update,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
