"""Explicit trajectory likelihood correction between rollout and training engines.

The behavior readings are never replaced.  A frozen training-policy reference
defines the PPO anchor; a detached sequence likelihood ratio corrects the
rollout/reference discrepancy.  This is a decoupled PPO engineering option,
not a claim that two numerical engines are identical.  Tool tokens contribute
neither likelihood nor loss.  No importance-weight clipping is hidden here.

Primary reference for the distinction between the two ratios:
https://github.com/verl-project/verl/blob/main/docs/algo/rollout_corr.md
The current project is a custom HF trainer; no external VERL flags are assumed.
"""

from __future__ import annotations

import math


def trajectory_importance(reference, behavior, mask):
    if not reference or len(reference) != len(behavior) or len(reference) != len(mask):
        raise ValueError("reference, sampled behavior and action mask must align")
    if any(type(value) is not int or value not in (0, 1) for value in mask) or not any(mask):
        raise ValueError("a binary, nonempty action mask is required")
    differences = []
    for target, sampled, active in zip(reference, behavior, mask):
        if not math.isfinite(target) or not math.isfinite(sampled) or target > 0 or sampled > 0:
            raise ValueError("likelihood correction requires finite nonpositive log probabilities")
        if not active and (target != 0 or sampled != 0):
            raise ValueError("tool context must not carry an action probability")
        if active:
            differences.append(float(target) - float(sampled))
    log_weight = math.fsum(differences)
    try:
        weight = math.exp(log_weight)
    except OverflowError as error:
        raise ValueError(
            "trajectory importance weight overflow; diagnose the engine/policy mismatch"
        ) from error
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("trajectory importance weight underflow/nonfinite; no update is allowed")
    return {
        "policy": "trajectory_importance",
        "log_importance_weight": log_weight,
        "importance_weight": weight,
        "action_tokens": len(differences),
        "max_behavior_reference_error": max(abs(value) for value in differences),
        "mean_behavior_reference_error": math.fsum(abs(value) for value in differences)
        / len(differences),
        "behavior_denominator_source": "actual_rollout_engine_sampled_token_logprobs",
        "ppo_anchor_source": "frozen_pre_update_training_policy_replay",
        "importance_weight_clipped": False,
        "engine_probability_equality_claimed": False,
    }
