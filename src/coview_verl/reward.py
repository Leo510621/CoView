"""Expose measured CoView rollout rewards through verl's reward-manager API.

This module never asks a second judge, repairs a failed reward, or normalizes
the scalar reward. Four-condition scoring already happened in the rollout.
Call ``register_with_verl()`` before constructing the official reward manager.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math

from .advantages import _finite, channels_from_reward


def validate_evaluation_rows(metadata: Mapping, row_count: int):
    """Return accuracy observations, explicitly NOT training rewards or J.

    Model-invalid contracts/answers are completed observations worth zero.
    Operational failures are missing observations and invalidate the batch.
    """
    required = ("coview_evaluation", "coview_trajectory_id")
    if row_count < 1 or any(key not in metadata for key in required):
        raise ValueError("accuracy-only packet requires explicit evaluation outcomes")
    if any(len(metadata[key]) != row_count for key in required):
        raise ValueError("accuracy-only outcome rows are not aligned")
    ids = list(metadata["coview_trajectory_id"])
    if len(set(ids)) != row_count:
        raise ValueError("evaluation packets require one row per logical trajectory")
    if "coview_training_eligible" in metadata and (
        len(metadata["coview_training_eligible"]) != row_count
        or any(value is not False for value in metadata["coview_training_eligible"])
    ):
        raise ValueError("accuracy-only observations must not be training eligible")
    scores = []
    extra = {
        key: []
        for key in (
            "score",
            "acc",
            "answer_correct",
            "contract_valid",
            "answer_valid",
            "coview_trajectory_id",
            "coview_metric_kind",
            "coview_collaboration_status",
            "coview_Jswap_record",
            "coview_selected_answer_record",
            "coview_target_answer_record",
        )
    }
    for tid, result in zip(ids, metadata["coview_evaluation"]):
        if (
            not isinstance(result, Mapping)
            or result.get("execution_mode") != "accuracy_only_evaluation"
        ):
            raise ValueError(f"trajectory {tid} lacks an explicit accuracy-only outcome")
        if result.get("operational_status") != "complete":
            raise ValueError(
                f"trajectory {tid} evaluation is incomplete; failure cannot count as incorrect"
            )
        contract_valid, answer_valid, recorded_correct = (
            result.get("contract_valid"),
            result.get("answer_valid"),
            result.get("answer_correct"),
        )
        if any(
            type(value) is not bool for value in (contract_valid, answer_valid, recorded_correct)
        ):
            raise ValueError(
                f"trajectory {tid} evaluation validity/correctness must be explicit booleans"
            )
        if "selected_answer" not in result:
            raise ValueError(f"trajectory {tid} is missing its actual selected-answer record")
        selected, target = result["selected_answer"], result.get("target_answer")
        if (
            not isinstance(target, str)
            or not target
            or (selected is not None and not isinstance(selected, str))
        ):
            raise ValueError(f"trajectory {tid} evaluation answer records are malformed")
        if (not contract_valid and (answer_valid or selected is not None)) or (
            answer_valid and not selected
        ):
            raise ValueError(f"trajectory {tid} evaluation stages contradict their validity flags")
        correct = contract_valid and answer_valid and selected == target
        if recorded_correct != correct:
            raise ValueError(f"trajectory {tid} recorded accuracy differs from the selected answer")
        score = float(correct)
        scores.append(score)
        row = {
            "score": score,
            "acc": score,
            "answer_correct": score,
            "contract_valid": float(contract_valid),
            "answer_valid": float(answer_valid),
            "coview_trajectory_id": str(tid),
            "coview_metric_kind": "accuracy_only_not_training_reward",
            "coview_collaboration_status": "not_measured_evaluation",
            "coview_Jswap_record": "null",
            "coview_selected_answer_record": json.dumps(selected),
            "coview_target_answer_record": json.dumps(target),
        }
        for key, value in row.items():
            extra[key].append(value)
    return scores, extra


def validate_reward_rows(metadata: Mapping, row_count: int):
    """Validate the complete batch before producing any reward tensor.

    Missing API/control outcomes cannot pass this adapter as zero. A known
    zero gate or NONE remains distinct and may legitimately have no J reading.
    """
    required = (
        "coview_reward",
        "coview_trajectory_id",
        "coview_task_channel",
        "coview_collaboration_channel",
        "coview_collaboration_status",
    )
    if row_count < 1 or any(key not in metadata for key in required):
        raise ValueError("CoView reward packet lacks actual reward/channel/status metadata")
    if any(len(metadata[key]) != row_count for key in required):
        raise ValueError("CoView reward metadata rows are not aligned")
    for optional in ("coview_training_eligible", "coview_contract_valid", "coview_answer_valid"):
        if optional in metadata and len(metadata[optional]) != row_count:
            raise ValueError(f"{optional} rows are not aligned")
    ids = list(metadata["coview_trajectory_id"])
    if len(set(ids)) != row_count:
        raise ValueError("reward packets require one row per logical trajectory")
    values = []
    extra = {
        key: []
        for key in (
            "coview_trajectory_id",
            "coview_task_channel",
            "coview_collaboration_channel",
            "coview_collaboration_status",
            "score",
            "acc",
            "answer_correct",
            "needs_collaboration",
            "answer_reward",
            "format_penalty",
            "communication_penalty",
            "collaboration_reward",
            "coview_Jswap_record",
        )
    }
    for index, tid in enumerate(ids):
        reward = metadata["coview_reward"][index]
        if not isinstance(reward, Mapping) or reward.get("reward_defined") is False:
            raise ValueError(f"trajectory {tid} has no measured reward")
        eligible = metadata.get("coview_training_eligible", [True] * row_count)[index]
        task, collaboration, status = channels_from_reward(reward, training_eligible=eligible)
        recorded_task = _finite(metadata["coview_task_channel"][index], "recorded T")
        recorded_collaboration = _finite(
            metadata["coview_collaboration_channel"][index], "recorded C"
        )
        if (
            not math.isclose(task, recorded_task, rel_tol=1e-12, abs_tol=1e-12)
            or not math.isclose(collaboration, recorded_collaboration, rel_tol=1e-12, abs_tol=1e-12)
            or metadata["coview_collaboration_status"][index] != status
        ):
            raise ValueError(f"trajectory {tid} reward and channel/status metadata disagree")
        total = _finite(reward.get("reward"), "raw reward")
        bonus = _finite(reward.get("collaboration_reward"), "recorded collaboration reward")
        if not math.isclose(total, task + bonus, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"trajectory {tid} raw reward arithmetic disagrees")
        if "total" in reward and not math.isclose(
            total, _finite(reward["total"], "total"), rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError(f"trajectory {tid} total disagrees with raw reward")
        weights = reward.get("weights")
        if isinstance(weights, Mapping) and "collaboration" in weights:
            expected_bonus = (
                _finite(weights["collaboration"], "collaboration weight") * collaboration
            )
            if not math.isclose(bonus, expected_bonus, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"trajectory {tid} weighted collaboration reward disagrees")
        elif collaboration == 0.0 and bonus != 0.0:
            raise ValueError(f"trajectory {tid} gated channel has a nonzero bonus")
        values.append(total)
        record = {
            "coview_trajectory_id": str(tid),
            "coview_task_channel": task,
            "coview_collaboration_channel": collaboration,
            "coview_collaboration_status": status,
            "score": total,
            "acc": float(reward["answer_correct"]),
            "answer_correct": float(reward["answer_correct"]),
            "needs_collaboration": int(reward["needs_collaboration"]),
            "answer_reward": float(reward["answer_reward"]),
            "format_penalty": float(reward["format_penalty"]),
            "communication_penalty": float(reward["communication_penalty"]),
            "collaboration_reward": bonus,
            # Official validation averages every non-string extra. Preserve
            # null J honestly as serialized evidence, never as numeric zero.
            "coview_Jswap_record": json.dumps(reward.get("Jswap"), allow_nan=False),
        }
        for key, value in record.items():
            extra[key].append(value)
    for source, metric in (
        ("coview_contract_valid", "contract_valid"),
        ("coview_answer_valid", "answer_valid"),
    ):
        if source in metadata:
            observed = list(metadata[source])
            if all(type(value) is bool for value in observed):
                extra[metric] = [float(value) for value in observed]
            else:
                # No invented 0 for a stage never executed; retain the mixed
                # status as text so official validation cannot average None.
                extra[source + "_record"] = [json.dumps(value) for value in observed]
    return values, extra


def build_reward_result(data, return_dict=False):
    import torch

    responses = data.batch["responses"]
    mask = data.batch.get("response_mask")
    if mask is None or responses.ndim != 2 or mask.shape != responses.shape:
        raise ValueError("CoView requires the exact [rows,tokens] action mask for reward placement")
    if (
        not torch.isfinite(mask).all()
        or not ((mask == 0) | (mask == 1)).all()
        or not (mask.sum(-1) > 0).all()
    ):
        raise ValueError(
            "CoView reward mask must be finite, binary, and contain actions in every row"
        )
    meta = getattr(data, "meta_info", {})
    mode = meta.get("coview_execution_mode", "training_rollout")
    if mode == "accuracy_only_evaluation":
        values, extra = validate_evaluation_rows(data.non_tensor_batch, responses.shape[0])
    elif mode == "training_rollout":
        if meta.get("validate") is True or "coview_evaluation" in data.non_tensor_batch:
            raise ValueError(
                "evaluation packet requires explicit coview_execution_mode; it is not a training reward"
            )
        values, extra = validate_reward_rows(data.non_tensor_batch, responses.shape[0])
    else:
        raise ValueError("unsupported CoView reward execution mode")
    reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
    for index, reward in enumerate(values):
        # Context spans can make masks noncontiguous: sum(mask)-1 is wrong.
        last_action = torch.nonzero(mask[index], as_tuple=False)[-1, 0]
        reward_tensor[index, last_action] = reward
    if return_dict:
        return {"reward_tensor": reward_tensor, "reward_extra_info": extra}
    return reward_tensor


_manager_class = None


def register_with_verl():
    """Create/register the actual official subclass; no local fallback base."""
    global _manager_class
    if _manager_class is not None:
        return _manager_class
    from verl.workers.reward_manager import register
    from verl.workers.reward_manager.abstract import AbstractRewardManager

    @register("coview")
    class CoViewRewardManager(AbstractRewardManager):
        def __init__(
            self,
            tokenizer,
            num_examine=0,
            compute_score=None,
            reward_fn_key="data_source",
            **kwargs,
        ):
            self.tokenizer = tokenizer
            self.num_examine = num_examine
            self.reward_fn_key = reward_fn_key
            # rollout is the only source of measured rewards; deliberately no
            # fallback to arbitrary compute_score or cached rm_scores.

        def __call__(self, data, return_dict=False):
            return build_reward_result(data, return_dict=return_dict)

    CoViewRewardManager.__qualname__ = "CoViewRewardManager"
    globals()["CoViewRewardManager"] = CoViewRewardManager
    _manager_class = CoViewRewardManager
    return CoViewRewardManager
