"""Shared rollout, evidence-selection, tensor and policy-loss helpers.

The Bash pipeline owns execution. Qwen optimizer steps live in qwen_runtime;
this module retains the exact original-stage inputs for contract/answer replay.
Only RegionHelper uses the frozen local evidence-selector worker.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .debug import current_scope, emit, require
from collab_vlm.research_plan.protocol import partner_gated_contrast


# <think>...</think><answer>LABEL</answer>: the tags alone cost roughly a
# dozen tokens, so the old bare-label budget of 8 cannot express it. This
# applies ONLY to the tagged protocol; the legacy bare-label path keeps 8.
MINIMUM_TAGGED_ANSWER_TOKENS = 64


def check_tagged_answer_budget(limits):
    """Fail closed before generating answers that must truncate.

    Scoped to the tagged <think>/<answer> protocol. The generic Limits object
    is shared with legacy bare-label rollouts, where 8 remains meaningful, so
    this is called from the tiled rollout rather than from __post_init__.
    """
    if limits.answer_tokens < MINIMUM_TAGGED_ANSWER_TOKENS:
        raise ValueError(
            "answer_tokens=%d is too small for the <think>/<answer> protocol; "
            "use at least %d. A config pinned to the old bare-label budget of 8 "
            "must be updated before running the tagged protocol."
            % (limits.answer_tokens, MINIMUM_TAGGED_ANSWER_TOKENS)
        )
    return limits.answer_tokens


@dataclass(frozen=True)
class Limits:
    profile: str = "qwen7b-grpo"
    sft_steps: int = 0
    group_size: int = 2
    max_groups: int = 4
    planner_tokens: int = 256
    # <think> one-to-two sentences plus <answer>LABEL</answer> and the tags.
    # 8 sufficed for a bare label; 128 is a finite bound that fits a short
    # summary without licensing long repetitive output.
    answer_tokens: int = 128
    max_context: int = 16384
    max_response: int = 8192
    max_helper_calls: int | None = 32
    sft_learning_rate: float = 2e-5
    grpo_learning_rate: float = 1e-5
    replay_tolerance: float = 1e-3
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    clip_range: float = 0.2
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    reward_collaboration_weight: float = 1.0
    reward_cost_weight: float = 0.05
    reward_format_weight: float = 0.1
    repeat_score_reads: bool = False
    contrast_metric: str = "linear"  # "tanh_logit" selects the named D-1 candidate
    replay_policy: str = "strict"

    def __post_init__(self):
        if self.profile != "qwen7b-grpo":
            raise ValueError("unknown training profile")
        if type(self.sft_steps) is not int or self.sft_steps < 0:
            raise ValueError("sft_steps must be a nonnegative integer")
        for name in (
            "group_size",
            "max_groups",
            "planner_tokens",
            "answer_tokens",
            "max_context",
            "max_response",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if self.max_helper_calls is not None and (
            type(self.max_helper_calls) is not int or self.max_helper_calls < 1
        ):
            raise ValueError("max_helper_calls must be a positive integer or None")
        if not 2 <= self.group_size <= 64:
            raise ValueError("qwen7b-grpo group_size must be between 2 and 64")
        # The token budget is checked per PROTOCOL, not globally: legacy
        # bare-label rollouts still run meaningfully at 8. See
        # check_tagged_answer_budget(), called from the tiled rollout path.
        for name in (
            "sft_learning_rate",
            "grpo_learning_rate",
            "replay_tolerance",
            "temperature",
            "clip_range",
            "max_grad_norm",
            "adam_eps",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(name + " must be finite and positive")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if (
            type(self.top_p) not in (int, float)
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be finite and in (0, 1]")
        for name in ("adam_beta1", "adam_beta2"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(name + " must be finite and in [0, 1)")
        for name in (
            "weight_decay",
            "reward_collaboration_weight",
            "reward_cost_weight",
            "reward_format_weight",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
        if type(self.repeat_score_reads) is not bool:
            raise ValueError("repeat_score_reads must be a boolean")
        if self.contrast_metric not in (
            "linear",
            "tanh_logit",
            "linear_mean",
            "signed_linear",
            "signed_linear_mean",
        ):
            raise ValueError("contrast_metric must be linear, linear_mean, or tanh_logit")
        if self.replay_policy not in {"strict", "trajectory_importance"}:
            raise ValueError("unsupported generation/replay correction policy")


def normalize_messages(messages):
    result = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        elif isinstance(content, (list, tuple)):
            content = [dict(part) for part in content]
        else:
            raise TypeError("message content must be text or multimodal parts")
        result.append({**message, "content": content})
    return result


def tensor_inputs(inputs: Mapping[str, Any], device):
    return {
        key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()
    }


def retain_inputs(inputs: Mapping[str, Any]):
    return {
        key: value.detach().cpu().clone() if hasattr(value, "detach") else value
        for key, value in inputs.items()
    }


def log_inputs(tag, inputs, **fields):
    emit(
        tag,
        input={
            key: value.detach().cpu().numpy() if hasattr(value, "detach") else value
            for key, value in inputs.items()
        },
        **fields,
    )


def gradients(model):
    import torch

    rows, sample, norms = [], None, []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float()
        finite = bool(torch.isfinite(value).all())
        norm = float(value.norm())
        norms.append(norm)
        rows.append(
            {
                "name": name,
                "shape": list(value.shape),
                "norm": norm,
                "finite": finite,
                "nonzero_elements": int(torch.count_nonzero(value)),
            }
        )
        if sample is None and value.numel():
            sample = {
                "parameter": name,
                "scope": "first up to 1024 real gradient elements",
                "values": value.reshape(-1)[:1024].cpu().numpy(),
            }
    return {
        "norm": math.sqrt(math.fsum(value * value for value in norms)),
        "finite": all(row["finite"] for row in rows),
        "tensors": rows,
        "sample": sample,
    }


def group_advantages(rewards):
    import torch

    # Rewards are Python doubles. Rounding before centering can erase a real
    # group's variance or bias its advantages; token policy losses stay FP32.
    values = torch.tensor(rewards, dtype=torch.float64, device="cpu")
    if len(rewards) < 2 or not bool(torch.isfinite(values).all()):
        raise ValueError("GRPO requires at least two finite same-question rewards")
    std = values.std(unbiased=True)
    mean = values.mean()
    advantages = (values - mean) / (std + 1e-6)
    emit(
        "debug_grpo_group_advantages",
        input={"rewards": values.tolist(), "epsilon": 1e-6, "standard_deviation_correction": 1},
        output={
            "mean": float(mean),
            "sample_std": float(std),
            "advantages": advantages.tolist(),
            "dtype": str(values.dtype),
            "device": str(values.device),
        },
    )
    return advantages, float(std)


def _standardize_channel(values, variance_floor):
    """FP64 arithmetic; a constant channel contributes exactly zero.

    The denominator floor is an engineering bound on amplification, not a
    measured noise threshold. Values below it remain proportional to their
    magnitude instead of being promoted to a unit-variance signal.
    """
    if (
        type(variance_floor) not in (int, float)
        or not math.isfinite(variance_floor)
        or variance_floor <= 0
    ):
        raise ValueError("variance_floor must be finite and positive")
    values = [float(value) for value in values]
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("advantage normalization requires at least two finite values")
    mean = math.fsum(values) / len(values)
    centered = [value - mean for value in values]
    std = math.sqrt(math.fsum(value * value for value in centered) / (len(values) - 1))
    # Equality is checked before centering: fsum/len can introduce roundoff for
    # a constant decimal channel, which must never invent a learning signal.
    constant = all(value == values[0] for value in values)
    if constant:
        std = 0.0
    normalized = (
        [0.0] * len(values)
        if constant
        else [value / max(std, variance_floor) for value in centered]
    )
    return normalized, {
        "mean": mean,
        "sample_std": std,
        "zero_variance": constant,
        "denominator": max(std, variance_floor),
        "floor_active": std < variance_floor,
        "standard_deviation_correction": 1,
    }


def gdpo_group_components(group, *, variance_floor=1e-4, task_weight=1.0, collaboration_weight=1.0):
    """Keep raw rewards intact; independently normalize two same-question channels.

    Task = answer reward - communication penalty - format penalty.
    Collaboration = n * correct * signed linear J. NONE is an explicit
    not-applicable zero action, while an active but unmeasured J is an error.
    Weights are applied AFTER per-channel normalization (GDPO Eq. 4/5/7).
    """
    for name, value in (
        ("variance_floor", variance_floor),
        ("task_weight", task_weight),
        ("collaboration_weight", collaboration_weight),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be finite and positive")
    if len(group) < 2 or len({item.episode_id for item in group}) != 1:
        raise ValueError("GDPO channels require one complete same-question group")
    tasks, collaborations, statuses = [], [], []
    for item in group:
        if item.reward is None or item.extra.get("training_eligible") is False:
            raise ValueError("unmeasured trajectories cannot be imputed as zero reward")
        reward = item.extra["reward"]
        numbers = [
            reward[key] for key in ("answer_reward", "communication_penalty", "format_penalty")
        ]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            raise ValueError("task reward components must be explicitly finite")
        task = math.fsum((numbers[0], -numbers[1], -numbers[2]))
        n, correct = reward.get("needs_collaboration"), reward.get("answer_correct")
        if type(n) not in (bool, int) or n not in (0, 1) or type(correct) is not bool:
            raise ValueError("GDPO requires explicit necessity and correctness labels")
        if reward.get("no_collaboration") is True or item.extra.get("no_collaboration") is True:
            collaboration, status = 0.0, "not_applicable_no_remote"
        elif not (n and correct):
            collaboration, status = 0.0, "known_zero_gate"
        else:
            j = reward.get("Jswap")
            if type(j) not in (int, float) or not math.isfinite(j):
                raise ValueError("active collaboration channel has unmeasured J")
            if reward.get("contrast_metric") not in ("signed_linear", "signed_linear_mean"):
                raise ValueError("GDPO collaboration requires a signed linear contrast")
            collaboration = partner_gated_contrast(float(j), reward.get("partner_matches"))
            status = "measured_signed_linear"
        recorded_bonus = reward.get("collaboration_reward")
        if type(recorded_bonus) not in (int, float) or not math.isfinite(recorded_bonus):
            raise ValueError("raw collaboration reward must be finite")
        if not math.isclose(
            float(item.reward), task + recorded_bonus, rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError("raw reward and its separate components disagree")
        tasks.append(task)
        collaborations.append(collaboration)
        statuses.append(status)
    task_z, task_stats = _standardize_channel(tasks, variance_floor)
    collaboration_z, collaboration_stats = _standardize_channel(collaborations, variance_floor)
    combined = [task_weight * t + collaboration_weight * c for t, c in zip(task_z, collaboration_z)]
    return {
        "episode_id": group[0].episode_id,
        "raw_rewards": [item.reward for item in group],
        "task_channel": tasks,
        "collaboration_channel": collaborations,
        "collaboration_status": statuses,
        "task_normalized": task_z,
        "collaboration_normalized": collaboration_z,
        "task_statistics": task_stats,
        "collaboration_statistics": collaboration_stats,
        "combined_before_batch": combined,
        "task_weight": task_weight,
        "collaboration_weight": collaboration_weight,
        "variance_floor": variance_floor,
        "floor_interpretation": "engineering amplification bound; not a measured noise floor",
        "zero_variance_channels": int(task_stats["zero_variance"])
        + int(collaboration_stats["zero_variance"]),
    }


def gdpo_batch_advantages(group_components, *, variance_floor=1e-4):
    """Normalize the weighted sum across complete distinct question groups.

    A bounded one-question diagnostic uses the same channel and final-batch
    formulas on its one complete group; full campaigns retain their configured
    number of questions per update.

    Removing collaboration below is diagnostic only. It independently applies
    the SAME final batch normalization, so scalar rescaling cannot masquerade
    as an altered policy-gradient direction.
    """
    import struct

    if not group_components or len({row["episode_id"] for row in group_components}) != len(
        group_components
    ):
        raise ValueError("GDPO updates require complete distinct question groups")
    if len({len(row["raw_rewards"]) for row in group_components}) != 1:
        raise ValueError("GDPO updates retain equal complete group sizes")
    combined = [value for row in group_components for value in row["combined_before_batch"]]
    without = [
        row["task_weight"] * value for row in group_components for value in row["task_normalized"]
    ]
    advantages, stats = _standardize_channel(combined, variance_floor)
    without_advantages, without_stats = _standardize_channel(without, variance_floor)
    delta = [a - b for a, b in zip(advantages, without_advantages)]
    diagnostic = {
        "mode": "gdpo_two_channel",
        "raw_reward_unchanged": True,
        "question_count": len(group_components),
        "trajectory_count": len(advantages),
        "episode_ids": [row["episode_id"] for row in group_components],
        "groups": group_components,
        "combined_before_batch": combined,
        "batch_statistics": stats,
        "advantages": advantages,
        "without_collaboration": {
            "diagnostic_only": True,
            "combined_before_batch": without,
            "batch_statistics": without_stats,
            "advantages": without_advantages,
        },
        "collaboration_advantage_delta": delta,
        "collaboration_advantage_delta_l2": math.sqrt(math.fsum(value * value for value in delta)),
        "collaboration_advantage_delta_max_abs": max(abs(value) for value in delta),
        "advantages_equal_without_collaboration_fp64": advantages == without_advantages,
        "advantages_equal_without_collaboration_fp32": all(
            struct.pack("f", a) == struct.pack("f", b)
            for a, b in zip(advantages, without_advantages)
        ),
        # Reporting only. usable_signal still keys on exact constancy: the
        # variance floor is an amplification bound, not a measured noise level,
        # so a small genuine signal must not be skipped.
        "max_abs_advantage": max(abs(value) for value in advantages),
        "max_abs_combined_before_batch": max(abs(value) for value in combined),
        "batch_floor_active": stats["floor_active"],
        "batch_sample_std": stats["sample_std"],
        "channel_floor_active": {
            "task": [row["task_statistics"]["floor_active"] for row in group_components],
            "collaboration": [
                row["collaboration_statistics"]["floor_active"] for row in group_components
            ],
        },
        "channel_zero_variance": {
            "task": [row["task_statistics"]["zero_variance"] for row in group_components],
            "collaboration": [
                row["collaboration_statistics"]["zero_variance"] for row in group_components
            ],
        },
        "usable_signal": not stats["zero_variance"],
        "variance_floor": variance_floor,
        "normalization_reference": "https://arxiv.org/html/2601.05242v1#S3",
    }
    emit("debug_gdpo_batch_advantages", output=diagnostic)
    return advantages, diagnostic


def response_logprobs(model, inputs, prompt_length, response_length, sampling=None):
    import torch

    output = model(**inputs, use_cache=False)
    rows = output.logits[0, prompt_length - 1 : prompt_length - 1 + response_length].float()
    labels = inputs["input_ids"][0, prompt_length : prompt_length + response_length].to(rows.device)
    if rows.shape[0] != response_length or len(labels) != response_length:
        raise ValueError("teacher forcing did not cover the exact response")
    from .action_constraints import apply_replay_constraint

    rows = apply_replay_constraint(rows, labels, model, sampling)
    if sampling is not None:
        if not isinstance(sampling, Mapping) or set(sampling) - {
            "temperature",
            "top_p",
            "top_k",
            "max_tokens",
            "constraint",
        }:
            raise ValueError(
                "replay sampling supports only temperature/top_p/top_k and an optional token bound"
            )
        temperature = sampling.get("temperature", 1.0)
        top_p = sampling.get("top_p", 1.0)
        top_k = sampling.get("top_k", 0)
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("sampled policy replay requires finite temperature > 0")
        if type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("sampled policy replay requires top_p in (0, 1]")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("sampled policy replay requires a nonnegative integer top_k")
        if temperature != 1 or top_k != 0 or top_p != 1:
            from transformers.generation.logits_process import (
                TemperatureLogitsWarper,
                TopKLogitsWarper,
                TopPLogitsWarper,
            )

            # GenerationMixin applies this exact order for one-beam sampling.
            # These three official warpers depend only on each vocabulary row,
            # so all shifted response rows can be processed in one batch.
            if temperature != 1:
                rows = TemperatureLogitsWarper(float(temperature))(None, rows)
            if top_k:
                rows = TopKLogitsWarper(top_k, min_tokens_to_keep=1)(None, rows)
            if top_p != 1:
                rows = TopPLogitsWarper(float(top_p), min_tokens_to_keep=1)(None, rows)
    return torch.log_softmax(rows, dim=-1).gather(1, labels[:, None]).squeeze(1)


def clipped_policy_loss(current, old, mask, advantage, clip=0.2):
    import torch

    if current.shape != old.shape or current.shape != mask.shape or not bool((mask.sum() > 0)):
        raise ValueError("GRPO probability/mask shape mismatch")
    ratio = (current - old).exp()
    return (
        -(
            torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage) * mask
        ).sum()
        / mask.sum()
    )


class RegionHelper:
    """Answer-blind live selector; expose actual packets in the production canvas."""

    def __init__(self, client, episodes, root):
        self.client, self.episodes, self.root = client, tuple(episodes), Path(root)
        self.cache = []
        self.original_cache = []
        self.selection_count = 0

    def retrieve_original(self, episode, contract):
        return self.retrieve(episode, contract, stage="original")

    def complete_replacements(self, episode, contract, conditions, metadata):
        """Extend the exact evidence already used for the sampled answer."""
        from copy import deepcopy

        if (
            not isinstance(conditions, Mapping)
            or set(conditions) != {"original"}
            or not isinstance(conditions["original"], (list, tuple))
            or len(conditions["original"]) != 2
            or not isinstance(metadata, Mapping)
        ):
            raise ValueError(
                "deferred replacements require exactly the original local and remote evidence"
            )
        frozen = next(
            (
                entry
                for entry in self.original_cache
                if entry[-1][1]["region_folder"] == metadata.get("region_folder")
            ),
            None,
        )
        if (
            frozen is None
            or metadata != frozen[-1][1]
            or any(
                not np.array_equal(actual, saved)
                for actual, saved in zip(conditions["original"], frozen[-1][0]["original"])
            )
        ):
            raise ValueError("deferred original evidence or metadata changed")
        bundle = self.retrieve(episode, contract, stage="replacements", frozen_original=frozen)
        if any(
            not np.array_equal(actual, saved)
            for actual, saved in zip(bundle[0]["original"], conditions["original"])
        ):
            raise ValueError("replacement selection changed the sampled original evidence")
        return deepcopy(bundle)

    def retrieve(self, episode, contract, *, stage="all", frozen_original=None):
        from copy import deepcopy
        from collab_vlm.research_plan.evidence import BlockPacket, load_image
        from .core import Contract as RegionContract, validate_plan, write_json
        from .run import resolve_regions

        if stage not in {"all", "original", "replacements"}:
            raise ValueError("unknown retrieval stage")
        # The policy's own local region is already inside contract.as_dict()
        # below, so the review mode records only the selector's control gate.
        review_mode = (getattr(self.client, "semantic_quality_gate", True),)
        geometry_profile = getattr(self.client, "geometry_profile", "legacy_rectangles_v1")
        selection_attempts = getattr(self.client, "region_max_attempts", 3)
        if any(type(value) is not bool for value in review_mode):
            raise ValueError("retrieval review modes must be explicit booleans")
        key = (
            episode.episode_id,
            episode.question,
            episode.source_group,
            episode.split,
            json.dumps(contract.as_dict(), sort_keys=True),
            tuple((view.id, str(Path(view.image).resolve())) for view in episode.collaborators),
            review_mode,
            geometry_profile,
            selection_attempts,
        )
        anchors = [
            (episode.local_image, load_image(episode.local_image)),
            *((view.image, load_image(view.image)) for view in episode.collaborators),
        ]
        # A cache hit must bind the donor as well as every anchor. Resolve the
        # current eligible donor before reuse so changed pixels or ownership
        # cannot silently retain an old cross-case control.
        donor = None
        for other in self.episodes:
            if (
                other.split != "train"
                or other.episode_id == episode.episode_id
                or other.source_group == episode.source_group
            ):
                continue
            for path in [view.image for view in other.collaborators]:
                pixels = load_image(path)
                if all(
                    Path(path).resolve() != Path(anchor_path).resolve()
                    and not np.array_equal(pixels, anchor)
                    for anchor_path, anchor in anchors
                ):
                    donor = (other, path, pixels)
                    break
            if donor is not None:
                break
        if donor is None:
            raise ValueError("no independent training-only cross-case source outside every anchor")
        other, cross_path, cross_pixels = donor
        donor_view = next(
            view
            for view in other.collaborators
            if Path(view.image).resolve() == Path(cross_path).resolve()
        )
        donor_binding = (
            other.episode_id,
            other.source_group,
            other.split,
            donor_view.id,
            str(Path(cross_path).resolve()),
        )

        def same_sources(entry):
            saved_key, saved_anchors, saved_donor, saved_cross, _ = entry
            return (
                saved_key == key
                and donor_binding == saved_donor
                and np.array_equal(cross_pixels, saved_cross)
                and len(anchors) == len(saved_anchors)
                and all(
                    Path(a[0]).resolve() == Path(b[0]).resolve() and np.array_equal(a[1], b[1])
                    for a, b in zip(anchors, saved_anchors)
                )
            )

        if stage == "replacements" and (
            frozen_original is None or not same_sources(frozen_original)
        ):
            raise ValueError("deferred source pixels, ownership, or committed request changed")
        candidates = self.original_cache if stage == "original" else self.cache
        for entry in candidates:
            saved_key, saved_anchors, saved_donor, saved_cross, bundle = entry
            if same_sources(entry):
                emit(
                    "debug_retrieval_cache",
                    output={
                        "scope": "exact same committed request, anchor and donor ownership, and direct source pixels",
                        "anchor_pixels_revalidated": True,
                        "cross_case_donor_pixels_revalidated": True,
                        "cross_case_donor_ownership_revalidated": True,
                        "local_selector_selection_reused": True,
                        "region_folder": bundle[1]["region_folder"],
                    },
                )
                # Keep the cache private from callers mutating returned arrays
                # or metadata between otherwise identical rollouts.
                return deepcopy(bundle)
        remote_view = next(
            view for view in episode.collaborators if view.id == contract.collaborator
        )
        local = anchors[0][1]
        remote = load_image(remote_view.image)
        if stage == "replacements":
            folder = Path(frozen_original[-1][1]["region_folder"])
        else:
            self.selection_count += 1
            folder = self.root / ("selection-" + str(self.selection_count))
            folder.mkdir(parents=True, exist_ok=False)
        sources = {"local": local, "remote": remote, "cross": cross_pixels}
        image_map = {}
        for name, pixels in sources.items():
            path = folder / (name + ".png")
            Image.fromarray(pixels).save(path)
            image_map[name] = {"image": str(path)}
        sample = {
            "question": episode.question,
            "local_view": "LOCAL",
            "collaborators": [contract.collaborator],
            "views": {"LOCAL": "local", contract.collaborator: "remote"},
            "source_group": episode.source_group,
            "cross_case_image": "cross",
            "cross_case_source_group": other.source_group,
        }
        region_contract = RegionContract.parse(
            json.dumps(contract.as_dict()), [contract.collaborator]
        )
        # The helper sees no options or target labels. Its saved crop conditions
        # are not used as model input: retain the original full-grid presentation.
        if stage == "all":
            crop_conditions, checks = resolve_regions(
                self.client, sample, region_contract, image_map, folder
            )
        else:
            crop_conditions, checks = resolve_regions(
                self.client, sample, region_contract, image_map, folder, phase=stage
            )
        plan = json.loads(
            (
                folder
                / ("region-original-plan.json" if stage == "original" else "region-plan.json")
            ).read_text()
        )
        if stage == "original":
            from .core import Rect, feasible_originals, local_donor_candidates, remote_candidates

            rects = {name: Rect.parse(plan[name]) for name in ("local_target", "remote")}
            # The local region is the policy's own contract rectangle at any
            # legal size; only the remote region answers to the budget.
            if rects["local_target"].public() != contract.local_evidence.as_dict():
                raise ValueError("retrieval changed the policy's committed local evidence region")
            local_donor_candidates(rects["local_target"])
            if (
                rects["remote"]
                not in feasible_originals(
                    remote_candidates(contract.budget, geometry_profile)
                ).values()
                or rects["remote"].blocks != contract.block_count
            ):
                raise ValueError("original evidence selection has the wrong block budget")
        else:
            rects = validate_plan(plan, contract.budget, geometry_profile=geometry_profile)

        def cells(rect):
            return tuple(
                row * 16 + column
                for row in range(rect.y, rect.y + rect.h)
                for column in range(rect.x, rect.x + rect.w)
            )

        selected = cells(rects["remote"])
        packet = BlockPacket.extract(remote, selected, {})
        metadata = {
            "region_folder": str(folder),
            "source_group": episode.source_group,
            "donor_episode": other.episode_id,
            "donor_source_group": other.source_group,
            "donor_original_image": str(Path(cross_path).resolve()),
            "donor_collaborator": donor_view.id,
            "local_original_image": str(Path(episode.local_image).resolve()),
            "selected_remote_original_image": str(Path(remote_view.image).resolve()),
            "selected_collaborator": remote_view.id,
            "donor_split": other.split,
            "actual_blocks": packet.block_count,
            "geometry_profile": geometry_profile,
            "semantic_contradictions_rejected": review_mode[0],
            "raw_transmitted_RGB_bytes": packet.raw_pixel_bytes,
            "all_anchor_sources_checked_by_direct_pixels": True,
            "helper_choices_or_label_visible": False,
            "selector_checks": checks,
        }
        if stage == "original":
            # Real crops, not the full local image beside a gray canvas.
            from collab_vlm.research_plan.newflow import crop_cells

            conditions = {
                "original": (
                    crop_cells(local, contract.local_evidence.as_dict()),
                    crop_cells(remote, rects["remote"].public()),
                )
            }
            metadata["replacement_status"] = "not_requested"
            require(
                "debug_original_retrieval",
                {
                    "actual_budget_blocks": packet.block_count == contract.block_count,
                    # Checkable: each crop's shape must equal the shape its source
                    # rectangle implies on the 16x16 grid. No hardcoded boolean.
                    "local_crop_matches_its_source_rect": list(conditions["original"][0].shape[:2])
                    == [
                        local.shape[0] // 16 * contract.local_evidence.as_dict()["h"],
                        local.shape[1] // 16 * contract.local_evidence.as_dict()["w"],
                    ],
                    "remote_crop_matches_its_source_rect": list(conditions["original"][1].shape[:2])
                    == [
                        remote.shape[0] // 16 * rects["remote"].h,
                        remote.shape[1] // 16 * rects["remote"].w,
                    ],
                },
                input={
                    "committed_contract": contract.as_dict(),
                    "local": local,
                    "selected_collaborator": remote,
                },
                output={
                    "conditions": conditions,
                    "packet": packet.metadata(),
                    "replacement_status": "not_requested",
                    # Values belong in output: a dict or list put in the
                    # checks mapping is truthy-coerced and records nothing.
                    "crop_geometry": {
                        "local_source_rect": contract.local_evidence.as_dict(),
                        "remote_source_rect": rects["remote"].public(),
                        "local_source_image_shape": list(local.shape),
                        "remote_source_image_shape": list(remote.shape),
                        "local_crop_shape": list(conditions["original"][0].shape),
                        "remote_crop_shape": list(conditions["original"][1].shape),
                    },
                },
            )
            write_json(folder / "masked-original-presentation.json", metadata)
            bundle = (conditions, metadata)
            self.original_cache.append(
                (key, deepcopy(anchors), donor_binding, cross_pixels.copy(), deepcopy(bundle))
            )
            return bundle
        same = BlockPacket.extract(remote, cells(rects["same_case"]), {}, display_cells=selected)
        cross = BlockPacket.extract(
            cross_pixels, cells(rects["cross_case"]), {}, display_cells=selected
        )
        from collab_vlm.research_plan.newflow import crop_cells

        # validate_plan already returned the selector's own local donor and has
        # checked that it matches the target shape and does not overlap it.
        local_box = contract.local_evidence.as_dict()
        if rects["local_target"].public() != local_box:
            raise ValueError("retrieval changed the policy's committed local evidence region")
        donor_local_box = rects["local_donor"].public()
        e_l = crop_cells(local, local_box)
        e_r = crop_cells(remote, rects["remote"].public())
        changed_local = crop_cells(local, donor_local_box)
        conditions = {
            "original": (e_l, e_r),
            "replace_local": (changed_local, e_r),
            "replace_cross_case": (e_l, crop_cells(cross_pixels, rects["cross_case"].public())),
            "replace_same_case": (e_l, crop_cells(remote, rects["same_case"].public())),
        }
        metadata["local_donor_box"] = donor_local_box
        require(
            "debug_retrieval",
            {
                "actual_budget_blocks": packet.block_count == contract.block_count,
                "same_case_disjoint_source_cells": set(selected).isdisjoint(same.cells),
                "local_crop_shapes_match": len({pair[0].shape for pair in conditions.values()})
                == 1,
                "remote_crop_shapes_match": len({pair[1].shape for pair in conditions.values()})
                == 1,
            },
            input={
                "committed_contract": contract.as_dict(),
                "local": local,
                "selected_collaborator": remote,
                "training_only_cross_source": cross_pixels,
            },
            output={
                "conditions": conditions,
                "packet": packet.metadata(),
                "same_case_packet": same.metadata(),
                "cross_case_packet": cross.metadata(),
                # Compare the SAME channel of the SAME condition pair.
                # Comparing the full local image against a small crop
                # differs by shape alone and would always read "changed".
                # An equal-content donor is legal, but then the control
                # applied no effective pixel intervention: record that
                # honestly instead of claiming the four conditions passed.
                "diagnostics": {
                    "V1_local_pixels_changed": not np.array_equal(
                        conditions["original"][0], conditions["replace_local"][0]
                    ),
                    "V1_remote_unchanged": np.array_equal(
                        conditions["original"][1], conditions["replace_local"][1]
                    ),
                    "V2_remote_pixels_changed": not np.array_equal(
                        conditions["original"][1], conditions["replace_cross_case"][1]
                    ),
                    "V2_local_unchanged": np.array_equal(
                        conditions["original"][0], conditions["replace_cross_case"][0]
                    ),
                    "V3_remote_pixels_changed": not np.array_equal(
                        conditions["original"][1], conditions["replace_same_case"][1]
                    ),
                    "V3_local_unchanged": np.array_equal(
                        conditions["original"][0], conditions["replace_same_case"][0]
                    ),
                    "effective_pixel_intervention": {
                        "V1": not np.array_equal(
                            conditions["original"][0], conditions["replace_local"][0]
                        ),
                        "V2": not np.array_equal(
                            conditions["original"][1], conditions["replace_cross_case"][1]
                        ),
                        "V3": not np.array_equal(
                            conditions["original"][1], conditions["replace_same_case"][1]
                        ),
                    },
                },
                "pixel_change_quality_is_not_a_process_pass_gate": True,
            },
        )
        metadata["replacement_status"] = "computed"
        write_json(folder / "masked-presentation.json", metadata)
        bundle = (conditions, metadata)
        self.cache.append(
            (key, deepcopy(anchors), donor_binding, cross_pixels.copy(), deepcopy(bundle))
        )
        return bundle


@dataclass
class Trajectory:
    episode_id: str
    prompt_ids: list[int]
    response_ids: list[int]
    mask: list[int]
    old_logprobs: list[float]
    inputs: dict
    reward: float
    actor_version: int
    extra: dict
    planner_inputs: dict | None = None


def _checked_condition_pixels(conditions, *, committed_original=None):
    """Enforce pixel-channel invariants independently of a helper's claims.

    Same text IDs do not establish the RP intervention: V1 may change only
    local pixels, while V2/V3 may change only remote pixels. Equal-content
    controls remain legal; this function does not certify donor semantics.
    """
    names = {"original", "replace_local", "replace_cross_case", "replace_same_case"}
    if (
        not isinstance(conditions, Mapping)
        or "original" not in conditions
        or set(conditions) - names
    ):
        raise ValueError("condition pixels require named original/replacement pairs")
    arrays = {}
    for name, pair in conditions.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("each visual condition requires exactly local and remote images")
        checked = tuple(np.asarray(image) for image in pair)
        if any(
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or min(image.shape[:2]) < 1
            for image in checked
        ):
            raise ValueError("condition pixels must be nonempty RGB uint8 crops")
        arrays[name] = checked
    # Crops replace the fixed full canvas, so the invariant is that every
    # condition presents the SAME two shapes: only pixels may differ.
    if (
        len({pair[0].shape for pair in arrays.values()}) != 1
        or len({pair[1].shape for pair in arrays.values()}) != 1
    ):
        raise ValueError("every condition must present the same local and remote crop shape")
    original = arrays["original"]
    if committed_original is not None and any(
        not np.array_equal(before, after) for before, after in zip(committed_original, original)
    ):
        raise ValueError("replacement completion changed the evidence used for the sampled answer")
    if "replace_local" in arrays and not np.array_equal(arrays["replace_local"][1], original[1]):
        raise ValueError("local replacement changed the fixed remote evidence")
    for name in ("replace_cross_case", "replace_same_case"):
        if name in arrays and not np.array_equal(arrays[name][0], original[0]):
            raise ValueError("remote replacement changed the fixed local evidence")
    return original


def _log_sample(episode, extra, messages=None):
    """Sample-trace logging hook. Side effect only; never alters the rollout.

    Returns None in every case, including when logging is disabled or fails,
    so the surrounding reward and trajectory logic is unchanged.
    """
    from .sample_log import active
    from .debug import current_scope

    logger = active()
    if logger is None:
        return None
    where = current_scope()
    logger.log_rollout(
        episode,
        extra,
        messages=messages,
        sample_id=where.get("rollout_id") or f"{episode.episode_id}-{id(extra):x}",
        group_id=where.get("group_id"),
        actor_version=where.get("actor_version"),
        stage=where.get("stage"),
    )
    return None


async def episode_rollout(
    backend, helper, episode, limits, *, greedy=False, diagnostic_scoring=False, accuracy_only=False
):
    """Explicit main-protocol rollout with direct tensor/pixel integrity checks.

    Valid wrong answers bypass replacement construction and scoring because
    the correctness gate already fixes their collaboration bonus at zero.
    Malformed answers retain the complete diagnostic path without repair.
    """
    if getattr(helper.client, "local_evidence_mode", "single_v1") == "tiles_v3":
        from .multi_rollout import episode_rollout as multi_episode_rollout

        return await multi_episode_rollout(
            backend,
            getattr(helper, "current", helper),
            episode,
            limits,
            greedy=greedy,
            diagnostic_scoring=diagnostic_scoring,
            accuracy_only=accuracy_only,
        )
    from collab_vlm.research_plan.agent_loop import _checked_generation, _conversation
    from collab_vlm.research_plan.collaboration_labels import (
        episode_needs_collaboration,
        unique_official_partner,
    )
    from collab_vlm.research_plan.evidence import load_image
    from collab_vlm.research_plan.protocol import (
        Contract,
        ContractValidationError,
        RewardWeights,
        calculate_reward,
        invalid_contract_reward,
        option_probabilities,
    )

    started = time.perf_counter()
    application_ids = current_scope()
    trajectory_identity = application_ids.get("rollout_id", episode.episode_id + "/standalone")
    timings = {
        "contract_generation_seconds": None,
        "retrieval_seconds": None,
        "answer_generation_seconds": None,
        "replacement_selector_seconds": None,
        "scoring_seconds": None,
    }
    needs_collaboration = episode_needs_collaboration(episode)
    emit(
        "debug_human_collaboration_gate",
        input={
            "episode_id": episode.episode_id,
            "label_field": "annotations.needs_collaboration",
            "needs_collaboration": needs_collaboration,
        },
        output={
            "collaboration_gate": int(needs_collaboration),
            "human_labels_visible_to_model": False,
            "scope": "collaboration bonus only; answer, communication and format terms unchanged",
        },
    )
    reward_weights = RewardWeights(
        collaboration=limits.reward_collaboration_weight,
        communication=limits.reward_cost_weight,
        format=limits.reward_format_weight,
    )
    local = load_image(episode.local_image)
    # The formal planner now uses the DISCLOSED legal candidate menu. The menu
    # is a real restriction of the action space and is reported as such: the
    # policy cannot express an arbitrary rectangle, only one of these IDs.
    from collab_vlm.research_plan import newflow
    from collab_vlm.research_plan.local_boxes import candidate_menu

    menu = candidate_menu()
    messages = newflow.planner_messages(episode, Image.fromarray(local), menu)
    initial = await backend.render(messages)
    if (
        len(initial.images) != 1
        or len(initial.token_ids) + limits.planner_tokens > limits.max_context
    ):
        raise ValueError(
            "planner needs exactly one local image and room for its complete generation budget"
        )
    sampling = {
        "temperature": 0.0 if greedy else float(limits.temperature),
        "top_p": float(limits.top_p),
        "top_k": limits.top_k,
    }
    log_inputs("debug_planner_processed_inputs", backend._inputs(initial))
    stage_started = time.perf_counter()
    planner = _checked_generation(
        await backend.generate(
            str(trajectory_identity) + "/contract",
            initial,
            {**sampling, "max_tokens": limits.planner_tokens},
        ),
        limits.planner_tokens,
    )
    timings["contract_generation_seconds"] = time.perf_counter() - stage_started
    version = planner.actor_version
    if version != backend.actor_version:
        raise ValueError("planner actor version differs from the active backend policy")
    # Retain the exact one-image planner tensors before later renderings evict
    # its cache entry. Planner replay must never include the remote image.
    planner_inputs = retain_inputs(backend._inputs(initial, initial.token_ids + planner.token_ids))
    log_inputs(
        "debug_planner_replay_inputs",
        planner_inputs,
        planner_image_count=len(initial.images),
        planner_prompt_length=len(initial.token_ids),
        contract_tokens=len(planner.token_ids),
    )
    raw = backend.decode(planner.token_ids)
    emit(
        "debug_request",
        input={
            "messages": messages,
            "input_ids": np.asarray(initial.token_ids),
            "remote_pixels_visible": False,
            "choices_visible": False,
            "sampling": {**sampling, "max_tokens": limits.planner_tokens},
        },
        output={
            "text": raw,
            "sampled_ids": np.asarray(planner.token_ids),
            "sampled_logprobs": np.asarray(planner.logprobs),
            "actor_version": version,
        },
    )
    try:
        # Strict candidate-ID parse first: an unknown ID is a violation and is
        # never mapped onto a nearby or default box. The sampled text `raw`
        # stays the policy action; the bridge below only resolves the ID into
        # the coordinates the downstream retrieval machinery already speaks.
        collaborator_ids = [view.id for view in episode.collaborators]
        parsed, violations = newflow.parse_contract(raw, collaborator_ids, menu)
        emit(
            "debug_candidate_id_contract",
            input={"menu_size": len(menu), "action_space": "disclosed_legal_candidate_ids"},
            output={
                "violations": violations,
                "resolved_local_box": parsed.get("local_box"),
                "local_cells": parsed.get("local_cells"),
            },
        )
        if violations:
            raise ContractValidationError(violations)
        bridged = {
            k: parsed[k]
            for k in (
                "local_observation",
                "missing_information",
                "request",
                "collaborator",
                "budget",
            )
        }
        bridged["local_evidence"] = parsed["local_box"]
        contract = Contract.parse(json.dumps(bridged), collaborator_ids)
    except (ValueError, TypeError) as error:
        reward = invalid_contract_reward(
            error.count if isinstance(error, ContractValidationError) else 1,
            weights=reward_weights,
            needs_collaboration=needs_collaboration,
        )
        inputs = retain_inputs(backend._inputs(initial, initial.token_ids + planner.token_ids))
        extra = {
            "contract_valid": False,
            "contract_text": raw,
            "error": str(error),
            "reward": reward,
            "contract_tokens": len(planner.token_ids),
            "tool_tokens": 0,
            "answer_tokens": 0,
            "retrieval_calls": 0,
            "score_calls": 0,
            "sampling": sampling,
            "repeat_score_reads": limits.repeat_score_reads,
            "generation": {"contract": asdict(planner), "answer": None},
            "timings": {**timings, "total_seconds": time.perf_counter() - started},
        }
        emit(
            "debug_joint_mask",
            input={
                "prompt_ids": np.asarray(initial.token_ids),
                "response_ids": np.asarray(planner.token_ids),
            },
            output={
                "mask": np.ones(len(planner.token_ids), dtype=np.int64),
                "behavior_logprobs": np.asarray(planner.logprobs),
                "contract_tokens": len(planner.token_ids),
                "context_tokens": 0,
                "answer_tokens": 0,
                "contract_valid": False,
            },
        )
        emit("debug_reward", output=extra)
        emit("debug_rollout_complete", output=extra)
        _log_sample(episode, extra, messages)  # SAMPLE-LOG HOOK 1: malformed contract
        return Trajectory(
            episode.episode_id,
            list(initial.token_ids),
            list(planner.token_ids),
            [1] * len(planner.token_ids),
            list(planner.logprobs),
            inputs,
            reward["reward"],
            version,
            extra,
            planner_inputs,
        )
    deferred = callable(getattr(helper, "retrieve_original", None))
    if deferred and not callable(getattr(helper, "complete_replacements", None)):
        raise ValueError("staged retrieval requires a replacement completion method")
    stage_started = time.perf_counter()
    conditions, retrieval = (
        helper.retrieve_original(episode, contract)
        if deferred
        else helper.retrieve(episode, contract)
    )
    timings["retrieval_seconds"] = time.perf_counter() - stage_started
    actual_blocks = retrieval.get("actual_blocks")
    if type(actual_blocks) is not int or actual_blocks != contract.block_count:
        raise ValueError("actual returned block count differs from the committed contract budget")
    expected_conditions = (
        {"original"}
        if deferred
        else {"original", "replace_local", "replace_cross_case", "replace_same_case"}
    )
    if set(conditions) != expected_conditions:
        raise ValueError("retrieval returned conditions from the wrong stage")
    original = _checked_condition_pixels(conditions)
    from collab_vlm.research_plan.newflow import crop_cells as _crop

    if not np.array_equal(_crop(local, contract.local_evidence.as_dict()), original[0]):
        raise ValueError("retrieval changed the policy's committed local evidence crop")
    # Keep the answered V0 independent of mutable helper arrays. Bytes-backed
    # snapshots cannot be made writeable through an ndarray flag change.
    committed_original = tuple(
        np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.shape) for image in original
    )
    answer_prompt = await backend.render(_conversation(episode, contract, raw, *committed_original))
    # The answer context is INDEPENDENT. It must NOT carry the planner prefix:
    # that is the whole point of the two-context protocol, so a shared prefix is
    # now a violation rather than a requirement.
    prefix = initial.token_ids + planner.token_ids
    if answer_prompt.token_ids[: len(prefix)] == prefix:
        raise ValueError("the answer context still carries the planner prefix")
    if (
        len(answer_prompt.images) != 2
        or len(answer_prompt.token_ids) + limits.answer_tokens > limits.max_context
    ):
        raise ValueError(
            "answer requires local+remote once each and room for its complete generation budget"
        )
    # The whole answer prompt is tool/context: it is replayed, but it is never
    # a policy action, so it stays masked out of the action loss.
    tool = tuple(answer_prompt.token_ids)
    if not tool or len(planner.token_ids) + len(tool) + limits.answer_tokens > limits.max_response:
        raise ValueError("joint response exceeds the declared response bound")
    log_inputs("debug_answer_processed_inputs", backend._inputs(answer_prompt))
    stage_started = time.perf_counter()
    answer = _checked_generation(
        await backend.generate(
            str(trajectory_identity) + "/answer",
            answer_prompt,
            {**sampling, "max_tokens": limits.answer_tokens},
        ),
        limits.answer_tokens,
    )
    timings["answer_generation_seconds"] = time.perf_counter() - stage_started
    if answer.actor_version != version or backend.actor_version != version:
        raise ValueError("planner and answer actors differ")
    selected = backend.decode(answer.token_ids)
    response = planner.token_ids + tool + answer.token_ids
    inputs = retain_inputs(
        backend._inputs(answer_prompt, answer_prompt.token_ids + answer.token_ids)
    )
    likelihoods, probabilities, repeated_likelihoods, repeated_probabilities = {}, {}, {}, {}
    emit(
        "debug_answer",
        input={
            "messages": _conversation(episode, contract, raw, *conditions["original"]),
            "input_ids": np.asarray(answer_prompt.token_ids),
            "sampling": {**sampling, "max_tokens": limits.answer_tokens},
        },
        output={
            "text": selected,
            "sampled_ids": np.asarray(answer.token_ids),
            "sampled_logprobs": np.asarray(answer.logprobs),
            "actor_version": version,
        },
    )
    if accuracy_only:
        # Accuracy is an evaluation outcome, not a partially measured training
        # reward. Correct answers need no counterfactual reads in this mode.
        from types import SimpleNamespace

        extra = {
            "kind": "accuracy_only_evaluation",
            "contract_valid": True,
            "contract": contract.as_dict(),
            "contract_text": raw,
            "answer": selected,
            "answer_valid": selected in episode.options,
            "target": episode.answer,
            "retrieval": retrieval,
            "replacement_status": "skipped_accuracy_only",
            "contract_tokens": len(planner.token_ids),
            "tool_tokens": len(tool),
            "answer_tokens": len(answer.token_ids),
            "retrieval_calls": 1,
            "score_calls": 0,
            "generation": {"contract": asdict(planner), "answer": asdict(answer)},
            "timings": {**timings, "total_seconds": time.perf_counter() - started},
            "reward": {
                "kind": "accuracy_only_not_training_reward",
                "remote_blocks": actual_blocks,
                "Jswap": None,
                "collaboration_reward": None,
                "scored": False,
            },
        }
        emit("debug_accuracy_result", output=extra)
        return SimpleNamespace(extra=extra)

    # Accuracy-only evaluation never builds replacements or reads the four
    # conditions: it measures answers under the same prompts, retrieval and
    # budget as training, at roughly one selector call per question.
    skip_replacements = accuracy_only or (
        selected in episode.options and selected != episode.answer
    )
    collect_conditions = not skip_replacements or diagnostic_scoring
    repeat_enabled = limits.repeat_score_reads and not skip_replacements
    replacement_status = (
        "skipped_accuracy_only"
        if accuracy_only
        else "skipped_wrong_answer"
        if skip_replacements
        else "computed"
    )
    emit(
        "debug_replacement_decision",
        input={
            "predicted_answer": selected,
            "target_answer": episode.answer,
            "answer_correct": selected == episode.answer,
            "require_correct": True,
        },
        output={
            "replacement_status": replacement_status,
            "reason": "wrong_answer"
            if skip_replacements
            else ("correct_answer" if selected == episode.answer else "invalid_answer_diagnostics"),
            "Jswap": None,
            "collaboration_reward": 0.0 if skip_replacements else None,
        },
    )
    if deferred and collect_conditions:
        stage_started = time.perf_counter()
        conditions, retrieval = helper.complete_replacements(
            episode, contract, conditions, retrieval
        )
        if (
            type(retrieval.get("actual_blocks")) is not int
            or retrieval["actual_blocks"] != actual_blocks
        ):
            raise ValueError("replacement completion changed the original actual block count")
        if set(conditions) != {
            "original",
            "replace_local",
            "replace_cross_case",
            "replace_same_case",
        }:
            raise ValueError("exactly four named conditions required after replacement completion")
        timings["replacement_selector_seconds"] = time.perf_counter() - stage_started
    if collect_conditions:
        _checked_condition_pixels(conditions, committed_original=committed_original)
    stage_started = time.perf_counter()
    for name, pair in conditions.items() if collect_conditions else ():
        prompt = (
            answer_prompt
            if name == "original"
            else await backend.render(_conversation(episode, contract, raw, *pair))
        )
        if (
            prompt.token_ids != answer_prompt.token_ids
            or len(prompt.images) != 2
            or dict(prompt.mm_processor_kwargs) != dict(answer_prompt.mm_processor_kwargs)
        ):
            raise ValueError("counterfactual changed fixed text or image token geometry")
        if not all(
            np.array_equal(np.asarray(image), expected)
            for image, expected in zip(prompt.images, pair)
        ):
            raise ValueError("counterfactual failed to rebuild the exact image history")
        likelihoods[name] = {}
        repeated_likelihoods[name] = {}
        for label in episode.options:
            if getattr(backend, "tokenizer", None) is not None:
                from collab_vlm.training.scoring import contextual_suffix_token_ids

                suffix = contextual_suffix_token_ids(backend.tokenizer, prompt.token_ids, label)
                if len(prompt.token_ids) + len(suffix) > limits.max_context:
                    raise ValueError(
                        "candidate label exceeds the complete declared scoring context"
                    )
                log_inputs(
                    "debug_option_processed_inputs",
                    backend._inputs(prompt, prompt.token_ids + suffix),
                    condition=name,
                    option=label,
                    contextual_label_suffix_ids=list(suffix),
                )
            reading = await backend.option_likelihood(episode.episode_id, prompt, label)
            if (
                reading.actor_version != version
                or backend.actor_version != version
                or not math.isfinite(reading.log_likelihood)
            ):
                raise ValueError("option scores must be finite readings from the same frozen actor")
            likelihoods[name][label] = reading.log_likelihood
            if repeat_enabled:
                repeated = await backend.option_likelihood(episode.episode_id, prompt, label)
                if (
                    repeated.actor_version != version
                    or backend.actor_version != version
                    or not math.isfinite(repeated.log_likelihood)
                ):
                    raise ValueError("repeated option scores must use the same frozen actor")
                repeated_likelihoods[name][label] = repeated.log_likelihood
        probabilities[name] = option_probabilities(likelihoods[name])
        if repeat_enabled:
            repeated_probabilities[name] = option_probabilities(repeated_likelihoods[name])
        emit(
            "debug_option_scores",
            condition=name,
            input={
                "input_ids": np.asarray(prompt.token_ids),
                "local": pair[0],
                "remote": pair[1],
                "frozen_contract_text": raw,
                "frozen_answer_text": selected,
                "option_labels": list(episode.options),
            },
            output={
                "log_likelihoods": likelihoods[name],
                "probabilities": probabilities[name],
                "actor_version": version,
            },
        )
    timings["scoring_seconds"] = time.perf_counter() - stage_started if collect_conditions else None
    reward = calculate_reward(
        selected,
        episode.answer,
        probabilities if selected in episode.options and not skip_replacements else None,
        contract,
        weights=reward_weights,
        needs_collaboration=needs_collaboration,
        actual_remote_blocks=actual_blocks,
        official_partner=unique_official_partner(episode),
        contrast_metric=limits.contrast_metric,
        counterfactual_status=None
        if accuracy_only or not skip_replacements
        else "skipped_wrong_answer",
    )
    repeat_diagnostic = None
    if repeat_enabled:
        repeated_reward = calculate_reward(
            selected,
            episode.answer,
            repeated_probabilities if selected in episode.options else None,
            contract,
            weights=reward_weights,
            needs_collaboration=needs_collaboration,
            actual_remote_blocks=actual_blocks,
            official_partner=unique_official_partner(episode),
        )
        repeat_diagnostic = {
            "max_log_likelihood_difference": max(
                abs(likelihoods[name][label] - repeated_likelihoods[name][label])
                for name in conditions
                for label in episode.options
            ),
            "max_probability_difference": max(
                abs(probabilities[name][label] - repeated_probabilities[name][label])
                for name in conditions
                for label in episode.options
            ),
            "first_Jswap": reward["Jswap"],
            "repeated_Jswap": repeated_reward["Jswap"],
            "Jswap_sign_changed": (
                None
                if reward["Jswap"] is None
                else ((reward["Jswap"] > 0) - (reward["Jswap"] < 0))
                != ((repeated_reward["Jswap"] > 0) - (repeated_reward["Jswap"] < 0))
            ),
            "Jswap_positive_gate_changed": (
                None
                if reward["Jswap"] is None
                else (reward["Jswap"] > 0) != (repeated_reward["Jswap"] > 0)
            ),
            "additional_frozen_score_calls": 4 * len(episode.options),
        }
        emit(
            "debug_frozen_score_repeat",
            input={"fixed_contract_text": raw, "fixed_answer_text": selected},
            output={
                **repeat_diagnostic,
                "repeated_log_likelihoods": repeated_likelihoods,
                "repeated_probabilities": repeated_probabilities,
            },
        )
    else:
        emit(
            "debug_frozen_score_repeat_skipped",
            output={
                "enabled": limits.repeat_score_reads,
                "reason": "wrong_answer" if skip_replacements else "disabled",
                "additional_frozen_score_calls": 0,
            },
        )
    mask = [1] * len(planner.token_ids) + [0] * len(tool) + [1] * len(answer.token_ids)
    old = list(planner.logprobs) + [0.0] * len(tool) + list(answer.logprobs)
    diagnostic = None
    if diagnostic_scoring and skip_replacements:
        from collab_vlm.research_plan.protocol import collaboration_contrast

        selected_scores = {
            name: distribution[selected] for name, distribution in probabilities.items()
        }
        _diagnostic_contrast = collaboration_contrast(
            selected_scores["original"],
            {
                name: selected_scores[name]
                for name in ("replace_local", "replace_cross_case", "replace_same_case")
            },
            metric=limits.contrast_metric,
        )
        diagnostic = {
            "enabled": True,
            "purpose": "exercise controls for the same sampled valid-wrong answer",
            "selected_answer": selected,
            "probabilities": probabilities,
            "S": selected_scores,
            # Must use the same contrast definition as the reward, or the audit
            # metric and the training signal would diverge (deviation D-1).
            "Jswap": _diagnostic_contrast["value"],
            "collaboration_contrast": _diagnostic_contrast,
            "actual_reward_unchanged": True,
            "actor_version": version,
        }
        emit("debug_phase1_diagnostic_scoring", output=diagnostic)
    extra = {
        "contract_valid": True,
        "contract": contract.as_dict(),
        "contract_text": raw,
        "answer": selected,
        "target": episode.answer,
        "reward": reward,
        "probabilities": {} if skip_replacements else probabilities,
        "option_log_likelihoods": likelihoods,
        "contract_tokens": len(planner.token_ids),
        "tool_tokens": len(tool),
        "answer_tokens": len(answer.token_ids),
        "retrieval_calls": 1,
        "score_calls": 4 * len(episode.options) if collect_conditions else 0,
        "retrieval": retrieval,
        "replacement_status": replacement_status,
        "replacement_construction_deferred": deferred,
        "frozen_score_repeat": repeat_diagnostic,
        "sampling": sampling,
        "repeat_score_reads": limits.repeat_score_reads,
        "repeat_scoring_executed": repeat_enabled,
        "diagnostic_scores_even_if_answer_invalid": selected not in episode.options,
        "diagnostic_scoring": diagnostic,
        "generation": {"contract": asdict(planner), "answer": asdict(answer)},
        "timings": {**timings, "total_seconds": time.perf_counter() - started},
    }
    emit(
        "debug_joint_mask",
        input={"prompt_ids": np.asarray(initial.token_ids), "response_ids": np.asarray(response)},
        output={
            "mask": np.asarray(mask),
            "behavior_logprobs": np.asarray(old),
            "contract_tokens": len(planner.token_ids),
            "context_tokens": len(tool),
            "answer_tokens": len(answer.token_ids),
        },
    )
    emit(
        "debug_reward",
        input={
            "selected_answer": selected,
            "target": episode.answer,
            "needs_collaboration": needs_collaboration,
            "collaboration_gate": int(needs_collaboration),
            "four_distributions": probabilities,
            "actual_blocks": contract.block_count,
        },
        output=reward,
    )
    emit("debug_rollout_complete", output=extra)
    _log_sample(episode, extra, messages)  # SAMPLE-LOG HOOK 2: completed rollout
    return Trajectory(
        episode.episode_id,
        list(initial.token_ids),
        list(response),
        mask,
        old,
        inputs,
        reward["reward"],
        version,
        extra,
        planner_inputs,
    )
