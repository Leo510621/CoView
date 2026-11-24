"""Per-sample response-trace logging and verifier back-audit index.

This module is additive. It records what the existing GRPO and verifiable-reward
pipeline already computed; it never recomputes a reward, re-runs a verifier, or
influences training. Every hook is called for its side effect only and returns
None, so removing the calls restores the previous behaviour exactly.

Three files are written under a run directory:

``samples.jsonl``
    One complete row per rollout: prompt, full untruncated reasoning trace,
    final answer, verifier output, reward breakdown, verification status, split
    and the generation parameters actually used for that rollout.
``samples-index.jsonl``
    One compact row per rollout for fast filtering without parsing full traces.
``audit-queue.jsonl``
    The subset flagged as high reward with questionable answer quality, which is
    where verifier loopholes show up. Writing a row here asserts nothing about
    the sample being wrong; it marks it for human inspection.

A note on the response trace. The planner emits a JSON contract containing its
observation, evidence selection and collaboration request. The tagged answer
stage emits a brief visible-evidence summary in ``<think>`` followed by
``<answer>``. These are sampled output text, not a separate hidden reasoning
channel. Raw contract and answer text are retained, including malformed output.

Image bytes are never written here; only paths and sanitized message structure.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time


SCHEMA = "coview-sample-trace-v1"
_LOCK = threading.Lock()

# Quality is a heuristic audit aid, not ground truth. Each flag costs weight;
# the score is only used to rank candidates for human review.
NEGLIGIBLE_JSWAP = 0.05  # Heuristic audit threshold, not an established noise floor.
SATURATION_PROBABILITY = 0.9999  # reliability caution: logit amplifies scoring noise

FLAG_WEIGHTS = {
    "counterfactuals_unmeasured": 0.25,
    "correct_but_evidence_independent": 0.35,
    "negligible_evidence_contrast": 0.30,
    "saturated_confidence": 0.10,
    "positive_bonus_with_contested_control": 0.35,
    "low_confidence_correct": 0.25,
    "jswap_sign_unstable": 0.25,
    "unmeasured_jswap_rewarded": 0.50,
    "rewarded_despite_format_violation": 0.20,
    "budget_inflation": 0.15,
    "degenerate_local_evidence": 0.15,
    "replay_error_above_tolerance": 0.30,
}
FLAG_REASONS = {
    "counterfactuals_unmeasured": "replacement controls were not validly measured; the observed answer remains "
    "recorded and J is unavailable. Training reward eligibility depends on the "
    "collaboration gate; an inactive gate can leave the task reward defined",
    "correct_but_evidence_independent": "answer correct and scored, but J_swap <= 0: the retrieved evidence did not "
    "support the chosen answer more than its replacements",
    "negligible_evidence_contrast": "answer correct and J_swap is positive but below the configured heuristic audit "
    "threshold. This is not an established noise floor, does not make the bonus "
    "zero and does not determine its effect on normalized training advantages",
    "saturated_confidence": "the original and binding control probabilities are near saturation, where logit "
    "transforms amplify probability perturbations. For linear J=S0-max(S1,S2,S3), "
    "the bounds are S0-1 <= J <= S0; high S0 alone does not force a small contrast",
    "positive_bonus_with_contested_control": "collaboration bonus is positive while the selector's own review left a control "
    "contradicted or uncertain, so the probability gap may come from a bad control",
    "low_confidence_correct": "correct answer whose normalized probability is near chance: plausibly a lucky "
    "guess receiving a full answer reward",
    "jswap_sign_unstable": "repeat scoring of the identical input changed the sign of J_swap, so the "
    "collaboration term is numerically fragile here",
    "unmeasured_jswap_rewarded": "collaboration reward is positive while J_swap was never measured; this should "
    "be impossible and indicates a reward-assembly defect",
    "rewarded_despite_format_violation": "total reward stayed positive although the contract carried format violations",
    "budget_inflation": "a large retrieval budget was paid and the measured planner contrast was nonpositive",
    "degenerate_local_evidence": "the policy's own local evidence region is near-trivial or near-whole-frame, "
    "which avoids committing to a real localization",
    "replay_error_above_tolerance": "sampled and recomputed log-probabilities disagree beyond tolerance, so the "
    "logged reward may not belong to the sampling policy",
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _observed_correct(extra, options=None):
    """New-protocol answer correctness is observed even if controls are invalid."""
    reward = extra.get("reward") or {}
    if extra.get("protocol") != "multi_v2":
        return bool(reward.get("answer_correct"))
    answer, target = extra.get("answer"), extra.get("target")
    if answer is None or target is None:
        return bool(reward.get("answer_correct"))
    return bool(answer == target and (not options or answer in options))


def _multi_review_roles(retrieval):
    reviews = retrieval.get("semantic_reviews") or {}
    return (
        [name for name, row in reviews.items() if row.get("role_consistency") == "contradiction"],
        list(retrieval.get("semantic_uncertainty_roles") or ()),
    )


def _sanitize(value, _depth=0):
    """JSON-safe copy with image payloads and tensors replaced by descriptors."""
    if _depth > 12:
        return "[depth-limited]"
    if isinstance(value, dict):
        return {str(key): _sanitize(item, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, _depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {"omitted": type(value).__name__, "shape": list(shape)}
    return str(value)


def _sanitize_messages(messages, local_image):
    """Keep the exact prompt text; replace image objects with their source path."""
    rows = []
    for message in messages or ():
        content = message.get("content")
        if isinstance(content, str):
            rows.append({"role": message.get("role"), "content": content})
            continue
        parts = []
        for part in content or ():
            if isinstance(part, dict) and part.get("type") == "image":
                parts.append(
                    {"type": "image", "source_path": str(local_image), "bytes_logged": False}
                )
            else:
                parts.append(_sanitize(part))
        rows.append({"role": message.get("role"), "content": parts})
    return rows


def assess_quality(extra, episode_options=None):
    """Derive audit flags from values the pipeline already produced.

    No model call, no re-verification. Returns the flags, a heuristic quality
    score in [0,1] and the evidence each flag was raised from.
    """
    flags, evidence = [], {}
    reward = extra.get("reward") or {}
    retrieval = extra.get("retrieval") or {}
    repeat = extra.get("frozen_score_repeat") or {}
    probabilities = extra.get("probabilities") or {}
    original = probabilities.get("original") or {}
    multi = extra.get("protocol") == "multi_v2"
    correct = _observed_correct(extra, episode_options)
    jswap = reward.get("Jswap")
    use_decision = reward.get("planner_credit") == "no_remote"
    planner_signal = reward.get("D_no_remote") if use_decision else jswap
    status = extra.get("replacement_status", reward.get("counterfactual_status"))
    collaboration = reward.get("collaboration_reward") or 0.0
    violations = reward.get("format_violations") or 0
    total = reward.get("reward")

    if (
        multi
        and extra.get("contract_valid")
        and not extra.get("no_collaboration")
        and retrieval.get("controls_valid") is False
    ):
        flags.append("counterfactuals_unmeasured")
        evidence["controls_status"] = retrieval.get("controls_status")
        evidence["training_reward_measured"] = _finite(total)

    if correct and status == "computed" and _finite(jswap):
        evidence["Jswap"] = jswap
        _c = reward.get("collaboration_contrast") or {}
        if _c:
            evidence["delta_logit"] = _c.get("delta_logit")
            evidence["odds_ratio"] = _c.get("odds_ratio")
            evidence["binding_condition"] = _c.get("binding_condition")
            evidence["linear_difference"] = _c.get("linear_difference")
        if jswap <= 0:
            flags.append("correct_but_evidence_independent")
        elif jswap < NEGLIGIBLE_JSWAP:
            # Flag a small measured contrast for human inspection. Neither
            # a single example nor this threshold establishes a noise floor
            # or the collaboration channel's effect on group advantages.
            flags.append("negligible_evidence_contrast")
            evidence["negligible_threshold"] = NEGLIGIBLE_JSWAP
    contradictions, uncertain = (
        _multi_review_roles(retrieval)
        if multi
        else (
            retrieval.get("unresolved_control_contradictions"),
            retrieval.get("control_semantic_uncertainty_roles"),
        )
    )
    contested = bool(contradictions) or bool(uncertain)
    if not use_decision and collaboration > 0 and contested:
        flags.append("positive_bonus_with_contested_control")
        evidence["contested_controls"] = uncertain
        evidence["unresolved_contradictions"] = contradictions
    selected = extra.get("answer")
    if original and selected in original:
        # Both readings pinned at the boundary: the logit transform amplifies
        # scoring noise by ~1/(p(1-p)), so the contrast may be numerical rather
        # than visual. This is a reliability caution, not a cap.
        competitor = (reward.get("collaboration_contrast") or {}).get("binding_probability")
        logit_metric = (reward.get("collaboration_contrast") or {}).get(
            "metric_selected"
        ) == "tanh_logit"
        if (
            competitor is not None
            and (not multi or logit_metric)
            and min(original[selected], competitor) >= SATURATION_PROBABILITY
        ):
            flags.append("saturated_confidence")
            evidence["noise_amplification"] = round(
                1.0 / max(original[selected] * (1.0 - original[selected]), 1e-12), 1
            )
    if correct and original and selected in original:
        count = len(original) or 1
        rest = sorted((v for k, v in original.items() if k != selected), reverse=True)
        margin = original[selected] - (rest[0] if rest else 0.0)
        evidence["selected_probability"] = original[selected]
        evidence["margin_over_runner_up"] = margin
        if original[selected] < (1.0 / count) * 1.25 or margin < 0.05:
            flags.append("low_confidence_correct")
    if repeat.get("Jswap_sign_changed") or repeat.get("Jswap_positive_gate_changed"):
        flags.append("jswap_sign_unstable")
        evidence["repeat_max_probability_difference"] = repeat.get("max_probability_difference")
    if collaboration > 0 and status != "computed":
        flags.append("unmeasured_jswap_rewarded")
        evidence["counterfactual_status"] = status
    if violations and _finite(total) and total > 0:
        flags.append("rewarded_despite_format_violation")
        evidence["format_violations"] = violations
    budget = reward.get("budget")
    if correct and budget in ("3/8", "1/2") and _finite(planner_signal) and planner_signal <= 0:
        flags.append("budget_inflation")
        evidence["budget"] = budget
        evidence["remote_blocks"] = reward.get("remote_blocks")
    contract = extra.get("contract") or {}
    region = contract.get("local_evidence")
    if isinstance(region, dict):
        blocks = int(region.get("w", 0)) * int(region.get("h", 0))
        evidence["local_evidence_blocks"] = blocks
        if blocks <= 1 or blocks >= 192:
            flags.append("degenerate_local_evidence")
    elif multi and isinstance(region, list):
        evidence["local_evidence_ids"] = list(region)
        evidence["local_evidence_blocks"] = retrieval.get("local_cells")
        evidence["local_crop_count"] = extra.get("local_crop_count")
    replay = extra.get("replay") or {}
    if replay.get("strict_gate_passed") is False:
        flags.append("replay_error_above_tolerance")
        evidence["replay_max_error"] = replay.get("max_error")

    score = 1.0
    for flag in flags:
        score -= FLAG_WEIGHTS.get(flag, 0.1)
    reasons = [FLAG_REASONS[flag] for flag in flags]
    if multi:
        reasons = [
            "positive evidence contrast below the configured heuristic audit threshold; "
            "this threshold is not an established noise floor and does not measure GRPO influence"
            if flag == "negligible_evidence_contrast"
            else reason
            for flag, reason in zip(flags, reasons)
        ]
    return {
        "flags": flags,
        "quality_score": round(max(0.0, score), 4),
        "reasons": reasons,
        "evidence": _sanitize(evidence),
        "heuristic": True,
        "human_verified": False,
    }


def build_record(
    episode,
    extra,
    *,
    run_id,
    sample_id,
    group_id,
    actor_version,
    trajectory_reward=None,
    messages=None,
    optimizer_step=None,
    group_context=None,
    stage=None,
):
    """Assemble one complete sample row from already-computed pipeline values."""
    reward = extra.get("reward") or {}
    contract = extra.get("contract")
    valid = bool(extra.get("contract_valid"))
    options = dict(getattr(episode, "options", {}) or {})
    multi = extra.get("protocol") == "multi_v2"
    observed_correct = _observed_correct(extra, options)
    components = {
        "answer_reward": reward.get("answer_reward"),
        "collaboration_reward": reward.get("collaboration_reward"),
        "communication_penalty": -(reward.get("communication_penalty") or 0.0),
        "format_penalty": -(reward.get("format_penalty") or 0.0),
    }
    if multi:
        # Missing counterfactuals are unavailable observations, not zero terms.
        components = {
            name: (
                None
                if reward.get(name) is None
                else (-reward[name] if name.endswith("penalty") else reward[name])
            )
            for name in components
        }
    quality = assess_quality(extra, options)
    verifier = {
        "contract_format": {
            "name": "contract_schema_validator",
            "passed": valid,
            "violation_count": reward.get("format_violations"),
            "violations": extra.get("error") if not valid else None,
        },
        "answer_match": {
            "name": "gold_label_exact_match",
            "passed": observed_correct,
            "predicted": extra.get("answer"),
            "expected": extra.get("target"),
            "predicted_is_legal_option": extra.get("answer") in options if options else None,
        },
        "evidence_contrast": {
            "name": "four_condition_probability_contrast",
            "status": extra.get("replacement_status", reward.get("counterfactual_status")),
            "executed": _finite(reward.get("Jswap")),
            "Jswap": reward.get("Jswap"),
            "passed": (None if not _finite(reward.get("Jswap")) else bool(reward.get("Jswap") > 0)),
            "skip_reason": extra.get("replacement_status"),
        },
        **(
            {
                "no_remote_decision_contrast": {
                    "executed": _finite(reward.get("D_no_remote")),
                    "S_no_remote": reward.get("S_no_remote"),
                    "D_no_remote": reward.get("D_no_remote"),
                }
            }
            if reward.get("planner_credit") == "no_remote"
            else {}
        ),
        "necessity_gate": {
            "name": "human_needs_collaboration_label",
            "needs_collaboration": reward.get("needs_collaboration"),
            "bonus_eligible": reward.get("collaboration_bonus_eligible"),
        },
        "selector_review": {
            "name": "answer_blind_control_review",
            "unresolved_contradictions": (extra.get("retrieval") or {}).get(
                "unresolved_control_contradictions"
            ),
            "uncertain_roles": (extra.get("retrieval") or {}).get(
                "control_semantic_uncertainty_roles"
            ),
            "semantic_certificate": False,
        },
    }
    passed = bool(valid and observed_correct)
    record = {
        "schema": SCHEMA,
        "logged_at": time.time(),
        "run_id": run_id,
        "sample_id": sample_id,
        "group_id": group_id,
        "episode_id": getattr(episode, "episode_id", None),
        "source_group": getattr(episode, "source_group", None),
        "split": getattr(episode, "split", None),
        "stage": stage,
        "policy_version": actor_version,
        "optimizer_step": optimizer_step,
        "prompt": {
            "question": getattr(episode, "question", None),
            "options": options,
            "local_image": str(getattr(episode, "local_image", "")),
            "collaborators": [
                {"id": view.id, "description": view.description}
                for view in getattr(episode, "collaborators", ()) or ()
            ],
            "messages": _sanitize_messages(messages, getattr(episode, "local_image", "")),
            "options_visible_at_request_time": False,
        },
        "reasoning_trace": {
            "format": "json_contract",
            "raw": extra.get("contract_text"),
            "truncated": False,
            "parsed": _sanitize(contract) if valid else None,
            "token_count": extra.get("contract_tokens"),
            "parse_error": None if valid else extra.get("error"),
        },
        "final_answer": {
            "raw": extra.get("raw_answer", extra.get("answer")),
            "parsed_label": extra.get("answer") if extra.get("answer") in options else None,
            "token_count": extra.get("answer_tokens"),
            "is_legal_option": extra.get("answer") in options if options else None,
        },
        "verifier": verifier,
        "verification": {
            "passed": passed,
            "result": (
                "correct"
                if passed
                else "malformed_contract"
                if not valid
                else "invalid_answer"
                if extra.get("answer") not in options
                else "incorrect"
            ),
            "gated_terms": {
                "correctness_gate": observed_correct,
                "necessity_gate": reward.get("collaboration_gate"),
            },
        },
        "reward": {
            "total": reward.get("reward", trajectory_reward),
            "components": components,
            "weights": reward.get("weights"),
            "Jswap": reward.get("Jswap"),
            "remote_blocks": reward.get("remote_blocks"),
            "budget": reward.get("budget"),
            "probabilities_selected_answer": _sanitize(reward.get("probabilities")),
            **(
                {
                    "planner_credit": "no_remote",
                    "D_no_remote": reward.get("D_no_remote"),
                    "S_no_remote": reward.get("S_no_remote"),
                }
                if reward.get("planner_credit") == "no_remote"
                else {}
            ),
            "counterfactual_status": reward.get("counterfactual_status"),
        },
        "generation": {
            "sampling": _sanitize(extra.get("sampling")),
            "contract_stage": _sanitize((extra.get("generation") or {}).get("contract")),
            "answer_stage": _sanitize((extra.get("generation") or {}).get("answer")),
            "repeat_score_reads": extra.get("repeat_score_reads"),
            "answer_scoring_protocol": extra.get("score_protocol"),
            "condition_answers": _sanitize(extra.get("condition_answers")),
            "option_score_audits": _sanitize(extra.get("option_score_audits")),
        },
        "group": _sanitize(group_context),
        "quality": quality,
        "audit": {"high_reward_low_quality": False, "flag_count": len(quality["flags"])},
        "artifacts": {"region_folder": (extra.get("retrieval") or {}).get("region_folder")},
        "cost": {
            "retrieval_calls": extra.get("retrieval_calls"),
            "score_calls": extra.get("score_calls"),
            "timings": _sanitize(extra.get("timings")),
        },
    }
    if multi:
        retrieval = extra.get("retrieval") or {}
        contradictions, uncertain = _multi_review_roles(retrieval)
        record["protocol"] = extra.get("protocol", "multi_v2")
        record["training"] = {
            "eligible": bool(extra.get("training_eligible")),
            "reward_measured": _finite(reward.get("reward")),
            "unavailable_reason": None
            if _finite(reward.get("reward"))
            else extra.get("replacement_status"),
        }
        record["evidence"] = {
            "local_ids": retrieval.get("local_ids"),
            "raw_local_evidence": _sanitize(extra.get("raw_local_evidence")),
            "effective_local_evidence": _sanitize(extra.get("effective_local_evidence")),
            "local_evidence_truncation": _sanitize(extra.get("local_evidence_truncation")),
            "pixel_controls_valid": extra.get("pixel_controls_valid"),
            "scores_complete": extra.get("scores_complete"),
            "local_boxes": retrieval.get("local_boxes"),
            "local_cells": retrieval.get("local_cells"),
            "local_crop_count": extra.get("local_crop_count"),
            "answer_image_count": extra.get("answer_image_count"),
            "no_collaboration": extra.get("no_collaboration"),
            "original_local_paths": retrieval.get("original_local_paths"),
            "original_remote_path": retrieval.get("original_remote_path"),
            "condition_paths": _sanitize(retrieval.get("condition_paths")),
            "pixel_audit": _sanitize(retrieval.get("pixel_audit")),
        }
        record["verifier"]["selector_review"].update(
            unresolved_contradictions=contradictions,
            uncertain_roles=uncertain,
            controls_valid=retrieval.get("controls_valid"),
            reviews=_sanitize(retrieval.get("semantic_reviews")),
        )
    if extra.get("local_image_layout") is not None:
        record.setdefault("evidence", {}).update(
            local_crop_count=extra.get("local_crop_count"),
            local_image_count=extra.get("local_image_count"),
            local_image_layout=extra.get("local_image_layout"),
            answer_image_count=extra.get("answer_image_count"),
            answer_input_images=_sanitize(extra.get("answer_input_images")),
        )
    return record


def _index_row(record):
    reward = record["reward"]
    return {
        "sample_id": record["sample_id"],
        "run_id": record["run_id"],
        "episode_id": record["episode_id"],
        "group_id": record["group_id"],
        "split": record["split"],
        "policy_version": record["policy_version"],
        "optimizer_step": record["optimizer_step"],
        "reward_total": reward["total"],
        "Jswap": reward["Jswap"],
        "budget": reward["budget"],
        "remote_blocks": reward["remote_blocks"],
        "answer_correct": record["verifier"]["answer_match"]["passed"],
        "contract_valid": record["verifier"]["contract_format"]["passed"],
        "verification_passed": record["verification"]["passed"],
        "verification_result": record["verification"]["result"],
        "quality_score": record["quality"]["quality_score"],
        "flags": record["quality"]["flags"],
        "high_reward_low_quality": record["audit"]["high_reward_low_quality"],
    }


def _append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class SampleLogger:
    """Append-only writer. Construction is cheap; failures never reach training."""

    def __init__(self, root, run_id=None, *, high_reward=None, quality_threshold=0.75):
        self.root = Path(root)
        self.run_id = run_id or self.root.name
        self.high_reward = high_reward
        self.quality_threshold = quality_threshold
        self.counts = {"written": 0, "audit": 0, "errors": 0}

    def _is_audit(self, record):
        """High reward with questionable quality.

        "High reward" defaults to having earned the answer reward, which
        dominates the total, rather than to a fixed total. A correct answer can
        still finish below 1.0 once the communication penalty applies, and
        those are exactly the samples worth auditing. An explicit
        ``high_reward`` threshold overrides this and is compared to the total.
        """
        reward = record["reward"]["total"]
        if self.high_reward is None:
            high = bool(record["verifier"]["answer_match"]["passed"])
        else:
            high = _finite(reward) and reward >= self.high_reward
        return high and (
            bool(record["quality"]["flags"])
            or record["quality"]["quality_score"] < self.quality_threshold
        )

    def write(self, record):
        record["audit"]["high_reward_low_quality"] = self._is_audit(record)
        _append(self.root / "samples.jsonl", record)
        _append(self.root / "samples-index.jsonl", _index_row(record))
        self.counts["written"] += 1
        if record["audit"]["high_reward_low_quality"]:
            self.counts["audit"] += 1
            _append(
                self.root / "audit-queue.jsonl",
                {
                    **_index_row(record),
                    "reasons": record["quality"]["reasons"],
                    "evidence": record["quality"]["evidence"],
                    "question": record["prompt"]["question"],
                    "reasoning_trace": record["reasoning_trace"]["raw"],
                    "final_answer": record["final_answer"]["raw"],
                    "reward_components": record["reward"]["components"],
                    "review_status": "pending_human_audit",
                },
            )
        return record

    def log_rollout(self, episode, extra, **fields):
        try:
            return self.write(build_record(episode, extra, run_id=self.run_id, **fields))
        except Exception as error:  # logging must not stop training
            self.counts["errors"] += 1
            _append(
                self.root / "sample-log-errors.jsonl",
                {
                    "logged_at": time.time(),
                    "sample_id": fields.get("sample_id"),
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            return None

    def log_group(self, group_id, episode_id, rewards, advantages, std, selected, **fields):
        try:
            _append(
                self.root / "groups.jsonl",
                {
                    "schema": SCHEMA,
                    "logged_at": time.time(),
                    "run_id": self.run_id,
                    "group_id": group_id,
                    "episode_id": episode_id,
                    "rewards": list(rewards),
                    "advantages": list(advantages),
                    "sample_reward_std": std,
                    "selected_for_update": bool(selected),
                    "zero_variance_skipped": not selected,
                    **_sanitize(fields),
                },
            )
        except Exception:
            self.counts["errors"] += 1

    def summary(self):
        row = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "counts": dict(self.counts),
            "high_reward_threshold": self.high_reward,
            "quality_threshold": self.quality_threshold,
            "files": {
                "samples": "samples.jsonl",
                "index": "samples-index.jsonl",
                "audit_queue": "audit-queue.jsonl",
                "groups": "groups.jsonl",
            },
        }
        (self.root / "sample-log-summary.json").write_text(
            json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return row


_ACTIVE = {}


def install(root, run_id=None, **options):
    """Register the logger for a run root; safe to call more than once."""
    with _LOCK:
        key = str(Path(root))
        if key not in _ACTIVE:
            _ACTIVE[key] = SampleLogger(root, run_id, **options)
        return _ACTIVE[key]


def active(root=None):
    """Return the logger for this run root, or None when logging is not on."""
    with _LOCK:
        if root is not None:
            return _ACTIVE.get(str(Path(root)))
        return next(iter(_ACTIVE.values()), None)


def _load(run, name):
    path = Path(run) / name
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def query(
    run,
    *,
    split=None,
    min_reward=None,
    max_reward=None,
    max_quality=None,
    flag=None,
    episode=None,
    result=None,
    audit_only=False,
    correct=None,
):
    rows = _load(run, "samples-index.jsonl")

    def keep(row):
        if split and row.get("split") != split:
            return False
        if min_reward is not None and not (
            _finite(row.get("reward_total")) and row["reward_total"] >= min_reward
        ):
            return False
        if max_reward is not None and not (
            _finite(row.get("reward_total")) and row["reward_total"] <= max_reward
        ):
            return False
        if max_quality is not None and row.get("quality_score", 1.0) > max_quality:
            return False
        if flag and flag not in (row.get("flags") or ()):
            return False
        if episode and row.get("episode_id") != episode:
            return False
        if result and row.get("verification_result") != result:
            return False
        if correct is not None and bool(row.get("answer_correct")) is not correct:
            return False
        if audit_only and not row.get("high_reward_low_quality"):
            return False
        return True

    return [row for row in rows if keep(row)]


def fetch(run, sample_ids):
    wanted = set(sample_ids)
    return [row for row in _load(run, "samples.jsonl") if row.get("sample_id") in wanted]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search CoView sample traces and the audit queue.")
    parser.add_argument("run", help="run directory containing samples.jsonl")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--min-reward", type=float)
    parser.add_argument("--max-reward", type=float)
    parser.add_argument("--max-quality", type=float)
    parser.add_argument("--flag", choices=sorted(FLAG_WEIGHTS))
    parser.add_argument("--episode")
    parser.add_argument(
        "--result", choices=("correct", "incorrect", "invalid_answer", "malformed_contract")
    )
    parser.add_argument("--correct", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="only samples marked high reward with low answer quality",
    )
    parser.add_argument("--full", action="store_true", help="print complete traces, not the index")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--flag-counts", action="store_true")
    args = parser.parse_args(argv)
    rows = query(
        args.run,
        split=args.split,
        min_reward=args.min_reward,
        max_reward=args.max_reward,
        max_quality=args.max_quality,
        flag=args.flag,
        episode=args.episode,
        result=args.result,
        audit_only=args.audit,
        correct=args.correct,
    )
    if args.flag_counts:
        counts = {}
        for row in rows:
            for name in row.get("flags") or ():
                counts[name] = counts.get(name, 0) + 1
        print(
            json.dumps(
                {
                    "matched": len(rows),
                    "flag_counts": counts,
                    "reasons": {k: FLAG_REASONS[k] for k in counts},
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    rows.sort(key=lambda row: (-(row.get("reward_total") or 0), row.get("quality_score", 1.0)))
    rows = rows[: args.limit]
    if args.full:
        for record in fetch(args.run, [row["sample_id"] for row in rows]):
            print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
