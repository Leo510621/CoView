"""CoView's trajectory-weighted, two-channel estimator for verl's registry.

One rollout packet normally holds one logical trajectory, with both contract
and answer action spans. Optional repeated ``trajectory_ids`` identify staged
rows; those rows share ONE normalization observation. This estimator does not
make a staged actor loss trajectory-weighted: that remains the actor adapter's
responsibility. It never averages token rewards to reconstruct T or C.

Call ``install_verl_advantage_bridge()`` in the trainer process before selecting
``algorithm.adv_estimator=coview_gdpo``. The v0.6.1 generic trainer does not pass
custom channel fields: the thin bridge reads explicit non-tensor batch fields.
CoView GRPO uses the upstream estimator for both the full and task-only
returns. Only the planner receives the full return; the answer receives task credit.
"""

from __future__ import annotations

from collections import OrderedDict, Counter
from collections.abc import Mapping, Sequence
import math
from numbers import Real

from collab_vlm.research_plan.protocol import partner_gated_contrast


DEFAULT_COLLABORATION_RANGE_FLOOR = 0.0125


class ZeroVarianceBatch(RuntimeError):
    """Optional strict diagnostic; production skips a signal-free update."""


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be an explicitly measured finite number")
    return float(value)


def channels_from_reward(reward: Mapping, *, training_eligible=True):
    """Preserve existing gate/NONE/missing semantics, without inventing J=0."""
    if not training_eligible:
        raise ValueError("unmeasured trajectories cannot participate in an update")
    task = math.fsum(
        (
            _finite(reward.get("answer_reward"), "answer_reward"),
            -_finite(reward.get("format_penalty"), "format_penalty"),
            -_finite(reward.get("communication_penalty"), "communication_penalty"),
        )
    )
    n, correct = reward.get("needs_collaboration"), reward.get("answer_correct")
    if type(n) not in (bool, int) or n not in (0, 1) or type(correct) is not bool:
        raise ValueError("explicit necessity and correctness labels are required")
    if reward.get("no_collaboration") is True:
        return task, 0.0, "not_applicable_no_remote"
    if not (n and correct):
        return task, 0.0, "known_zero_gate"
    if reward.get("contrast_metric") not in ("signed_linear", "signed_linear_mean"):
        raise ValueError("active collaboration requires a signed linear contrast")
    measured = _finite(reward.get("Jswap"), "active J")
    return (
        task,
        partner_gated_contrast(measured, reward.get("partner_matches")),
        "measured_signed_linear",
    )


def trajectory_advantages(
    task_channel: Sequence,
    collaboration_channel: Sequence,
    group_ids: Sequence,
    *,
    trajectory_ids: Sequence | None = None,
    variance_floor=1e-4,
    task_weight=1.0,
    collaboration_weight=2.0,
    expected_group_size: int | None = None,
):
    """Return row-aligned advantages and original helper diagnostics.

    Each question group is normalized separately in T and C. Their weighted
    sum is then normalized over UNIQUE trajectories, never over tokens or
    stage rows. Repeated stage rows must agree exactly on their channels/group.
    """
    from api_pipeline.live_training import _standardize_channel, gdpo_batch_advantages

    for name, value in (
        ("variance_floor", variance_floor),
        ("task_weight", task_weight),
        ("collaboration_weight", collaboration_weight),
    ):
        if _finite(value, name) <= 0:
            raise ValueError(f"{name} must be positive")
    count = len(task_channel)
    if not count or len(collaboration_channel) != count or len(group_ids) != count:
        raise ValueError("channel and group rows must be nonempty and aligned")
    ids = list(range(count)) if trajectory_ids is None else list(trajectory_ids)
    if len(ids) != count:
        raise ValueError("trajectory IDs must align with channel rows")
    if expected_group_size is not None and (
        type(expected_group_size) is not int or expected_group_size < 2
    ):
        raise ValueError("expected_group_size must be at least two")
    unique, groups = OrderedDict(), OrderedDict()
    for tid, gid, task, collab in zip(ids, group_ids, task_channel, collaboration_channel):
        try:
            hash(tid), hash(gid)
        except TypeError as error:
            raise ValueError("trajectory and question-group IDs must be hashable") from error
        record = (gid, _finite(task, "task channel"), _finite(collab, "collaboration channel"))
        if tid in unique:
            if unique[tid] != record:
                raise ValueError("stages of one trajectory disagree on group or reward channels")
            continue
        unique[tid] = record
        groups.setdefault(gid, []).append(tid)
    sizes = {len(tids) for tids in groups.values()}
    if (
        len(sizes) != 1
        or min(sizes) < 2
        or (expected_group_size is not None and sizes != {expected_group_size})
    ):
        raise ValueError("update requires complete equally sized same-question groups")
    components, ordered_ids = [], []
    for gid, tids in groups.items():
        tasks = [unique[tid][1] for tid in tids]
        collaborations = [unique[tid][2] for tid in tids]
        tz, ts = _standardize_channel(tasks, variance_floor)
        cz, cs = _standardize_channel(collaborations, variance_floor)
        components.append(
            {
                "episode_id": gid,
                "raw_rewards": [
                    t + collaboration_weight * c for t, c in zip(tasks, collaborations)
                ],
                "task_channel": tasks,
                "collaboration_channel": collaborations,
                "task_normalized": tz,
                "collaboration_normalized": cz,
                "task_statistics": ts,
                "collaboration_statistics": cs,
                "combined_before_batch": [
                    task_weight * t + collaboration_weight * c for t, c in zip(tz, cz)
                ],
                "task_weight": task_weight,
                "collaboration_weight": collaboration_weight,
            }
        )
        ordered_ids.extend(tids)
    values, diagnostic = gdpo_batch_advantages(components, variance_floor=variance_floor)
    by_id = dict(zip(ordered_ids, values))
    diagnostic.update(
        unique_trajectory_count=len(unique),
        packet_row_count=count,
        trajectory_advantages=by_id,
        normalization_unit="logical_trajectory_not_token_or_stage",
    )
    return [by_id[tid] for tid in ids], diagnostic


def _get(container, key, default=None):
    if container is None:
        return default
    if isinstance(container, Mapping) or hasattr(container, "get"):
        return container.get(key, default)
    return getattr(container, key, default)


def compute_coview_gdpo_advantage(
    token_level_rewards,
    response_mask,
    index=None,
    config=None,
    *,
    task_channel=None,
    collaboration_channel=None,
    trajectory_ids=None,
    group_ids=None,
    precomputed_advantages=None,
    variance_floor=None,
    task_weight=None,
    collaboration_weight=None,
    expected_group_size=None,
    **unused,
):
    """Official estimator signature; broadcast scalar credit only to action tokens.

    ``precomputed_advantages`` is an explicit logical-ID -> scalar mapping. It
    is already normalized and is NOT whitened again here. The token reward
    tensor is accepted for verl compatibility; it cannot replace the channels.
    """
    import torch

    if response_mask.ndim != 2 or token_level_rewards.shape != response_mask.shape:
        raise ValueError("reward tensor and action mask must have the same [rows,tokens] shape")
    if (
        not torch.isfinite(response_mask).all()
        or not ((response_mask == 0) | (response_mask == 1)).all()
    ):
        raise ValueError("response mask must be binary and finite")
    if not (response_mask.sum(-1) > 0).all():
        raise ValueError("each packet row requires at least one actual action token")
    ids = trajectory_ids
    precomputed = precomputed_advantages
    rows = response_mask.shape[0]
    if precomputed is not None:
        if ids is None or len(ids) != rows or not isinstance(precomputed, Mapping):
            raise ValueError("precomputed advantages require a logical-ID mapping and aligned IDs")
        try:
            values = [_finite(precomputed[tid], "precomputed advantage") for tid in ids]
        except KeyError as error:
            raise ValueError("precomputed advantage is missing a logical trajectory") from error
    else:
        tasks = task_channel
        collaborations = collaboration_channel
        groups = group_ids if group_ids is not None else index
        if tasks is None or collaborations is None or groups is None:
            raise ValueError(
                "coview_gdpo requires explicit T/C channels and same-question group IDs"
            )
        if len(tasks) != rows:
            raise ValueError("channel rows and token rows differ")
        values, _ = trajectory_advantages(
            tasks,
            collaborations,
            groups,
            trajectory_ids=ids,
            variance_floor=variance_floor if variance_floor is not None else 1e-4,
            task_weight=task_weight if task_weight is not None else 1.0,
            collaboration_weight=collaboration_weight if collaboration_weight is not None else 2.0,
            expected_group_size=expected_group_size,
        )
    with torch.no_grad():
        # FP64 normalization above; policy credit follows the actor's floating
        # reward dtype. Integer masks must not truncate fractional advantages.
        dtype = (
            token_level_rewards.dtype if token_level_rewards.is_floating_point() else torch.float32
        )
        scalar = torch.tensor(values, dtype=dtype, device=response_mask.device)
        advantages = scalar.unsqueeze(-1) * response_mask.to(dtype)
    return advantages, advantages


def register_with_verl():
    """Register using the official extension point, not a replacement trainer."""
    from verl.trainer.ppo.core_algos import register_adv_est

    return register_adv_est("coview_gdpo")(compute_coview_gdpo_advantage)


def record_advantage_decision(
    data, *, zero_variance, row_count, group_ids, zero_variance_policy="skip_update"
):
    """Keep a complete zero-signal batch in the schedule without fake updates.

    The actor worker must honor ``coview_skip_optimizer_update`` and return
    skip metrics without calling the optimizer. Official fit can then save
    state and advance its normal data cursor. No replacement samples are drawn.
    """
    if zero_variance_policy not in {"skip_update", "raise"}:
        raise ValueError("coview_zero_variance must be skip_update or raise")
    if not hasattr(data, "meta_info"):
        data.meta_info = {}
    data.meta_info["coview_skip_optimizer_update"] = bool(zero_variance)
    data.meta_info["coview_advantage_diagnostic"] = {
        "reason": "zero_combined_advantage_variance" if zero_variance else "usable_signal",
        "zero_variance_policy": zero_variance_policy,
        "trajectory_count": row_count,
        "question_group_ids": [str(value) for value in dict.fromkeys(group_ids)],
        "optimizer_update_allowed": not bool(zero_variance),
        "resampling_allowed": False,
    }
    if zero_variance and zero_variance_policy == "raise":
        raise ZeroVarianceBatch(
            f"CoView complete batch has zero combined advantage variance; "
            f"no optimizer update permitted, no resampling: {row_count} trajectories, "
            f"question groups={list(dict.fromkeys(group_ids))}"
        )


def collaboration_range_floor(value):
    value = _finite(value, "collaboration range floor")
    if value < 0:
        raise ValueError("collaboration range floor must be nonnegative")
    return value


def _collaboration_range_filter(fields, floor):
    """Measure the unweighted, signed C range before any group normalization."""
    floor = collaboration_range_floor(floor)
    uids = fields["uid"]
    values = fields["coview_collaboration_channel"]
    statuses = fields["coview_collaboration_status"]
    if len(uids) != len(values) or len(values) != len(statuses):
        raise ValueError("CoView collaboration rows must align with question groups")
    groups = {}
    for uid, c, status in zip(uids, values, statuses):
        c = _finite(c, "collaboration channel")
        if status not in {"not_applicable_no_remote", "known_zero_gate", "measured_signed_linear"}:
            raise ValueError("unmeasured collaboration cannot enter an update")
        if status != "measured_signed_linear" and c != 0:
            raise ValueError("NONE/gated collaboration must explicitly be zero")
        groups.setdefault(uid, []).append(c)
    filtered, records = set(), []
    for uid, channels in groups.items():
        span = max(channels) - min(channels)
        if span < floor:
            filtered.add(uid)
        records.append({"uid": str(uid), "range": span, "filtered": uid in filtered})
    return [uid in filtered for uid in uids], {"threshold": floor, "groups": records}


def _stage_lengths(mask, packets):
    """Bind each advantage row to the same sampled spans used for actor replay."""
    import torch

    rows, width = mask.shape
    if len(packets) != rows:
        raise ValueError("one CoView trajectory packet is required per advantage row")
    lengths = []
    for i, packet in enumerate(packets):
        extra = _get(packet["coview_trajectory"], "extra")
        c, t, a = (extra[key] for key in ("contract_tokens", "tool_tokens", "answer_tokens"))
        if any(type(v) is not int or v < 0 for v in (c, t, a)) or c == 0 or c + t + a > width:
            raise ValueError("invalid CoView action span lengths")
        expected = mask.new_tensor([1] * c + [0] * t + [1] * a + [0] * (width - c - t - a))
        if not torch.equal(mask[i], expected):
            raise ValueError("CoView action spans disagree with the sampled response mask")
        lengths.append((c, t, a))
    return lengths


def _route_stage_advantages(full, task_only, lengths, rewards, filtered):
    """Keep task credit on both action turns and collaboration on planning only."""
    routed = full.new_zeros(full.shape)
    import torch

    for i, (c, t, a) in enumerate(lengths):
        plan = full[i, :c]
        # A wrong uniquely labelled partner can have zero raw bonus but gain
        # positive relative credit when other group members have negative J.
        if filtered[i]:
            plan = task_only[i, :c]
        elif rewards[i].get("partner_matches") is False:
            plan = torch.minimum(plan, task_only[i, :c])
        routed[i, :c] = plan
        routed[i, c + t : c + t + a] = task_only[i, c + t : c + t + a]
    return routed


def stage_advantage_receipt(advantages, mask, packets):
    """Read the values that go into verl's actor loss, preserving absent answers."""
    import torch

    planner, answer, planner_tokens, answer_tokens = [], [], [], []
    if bool(torch.count_nonzero(advantages[~mask.bool()])):
        raise ValueError("context or padding carries nonzero CoView advantage")
    for i, (c, t, a) in enumerate(_stage_lengths(mask, packets)):
        plan = advantages[i, :c]
        reply = advantages[i, c + t : c + t + a]
        if not torch.all(plan == plan[0]) or (a and not torch.all(reply == reply[0])):
            raise ValueError("advantage is not constant within its recorded action span")
        planner.append(float(plan[0]))
        answer.append(float(reply[0]) if a else None)
        planner_tokens.append(c)
        answer_tokens.append(a)
    return {
        "planner_advantages": planner,
        "answer_advantages": answer,
        "planner_tokens": planner_tokens,
        "answer_tokens": answer_tokens,
        "context_padding_advantage": 0.0,
    }


def make_advantage_bridge(official_compute_advantage):
    """Adapt batch metadata, while leaving RayPPOTrainer.fit unmodified.

    Required metadata columns: uid (question group), coview_trajectory_id,
    coview_task_channel, coview_collaboration_channel,
    coview_collaboration_status. There is exactly ONE row per trajectory.
    """

    def compute_advantage(
        data,
        adv_estimator,
        gamma=1.0,
        lam=1.0,
        num_repeat=1,
        norm_adv_by_std_in_grpo=True,
        config=None,
    ):
        name = getattr(adv_estimator, "value", adv_estimator)
        fields = getattr(data, "non_tensor_batch", {})
        upstream_args = dict(
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        if name == "grpo" and "coview_trajectory_id" in fields:
            import torch

            if set(Counter(fields["uid"]).values()) != {num_repeat} or num_repeat < 2:
                raise ValueError("CoView update requires complete configured question groups")
            filtered, filter_record = _collaboration_range_filter(
                fields,
                _get(config, "coview_collaboration_range_floor", DEFAULT_COLLABORATION_RANGE_FLOOR),
            )
            mask = data.batch["response_mask"]
            lengths = _stage_lengths(mask, fields["multi_modal_inputs"])
            full_rewards = data.batch["token_level_rewards"]
            task_rewards = torch.zeros_like(full_rewards)
            # The CoView reward manager places the complete outcome at the last
            # sampled action; use exactly the same placement for T alone.
            for i, (c, t, a) in enumerate(lengths):
                task_rewards[i, c + t + a - 1] = _finite(
                    fields["coview_task_channel"][i], "task channel"
                )
            data.batch["token_level_rewards"] = task_rewards
            try:
                task_only = official_compute_advantage(data, adv_estimator, **upstream_args).batch[
                    "advantages"
                ]
            finally:
                data.batch["token_level_rewards"] = full_rewards
            data = official_compute_advantage(data, adv_estimator, **upstream_args)
            adv = _route_stage_advantages(
                data.batch["advantages"], task_only, lengths, fields["coview_reward"], filtered
            )
            data.batch["advantages"] = data.batch["returns"] = adv
            record_advantage_decision(
                data,
                zero_variance=not bool((adv != 0).any()),
                row_count=len(lengths),
                group_ids=fields["uid"],
                zero_variance_policy=_get(config, "coview_zero_variance", "skip_update"),
            )
            data.meta_info["coview_advantage_diagnostic"].update(
                estimator="grpo",
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                collaboration_credit="planner_only",
                collaboration_range_filter=filter_record,
            )
            return data
        if name != "coview_gdpo":
            return official_compute_advantage(data, adv_estimator, **upstream_args)
        fields = data.non_tensor_batch
        required = (
            "uid",
            "coview_trajectory_id",
            "coview_task_channel",
            "coview_collaboration_channel",
            "coview_collaboration_status",
        )
        if any(key not in fields for key in required):
            raise ValueError("CoView advantage packet lacks explicit channels, status, or IDs")
        rows = data.batch["response_mask"].shape[0]
        if any(len(fields[key]) != rows for key in required):
            raise ValueError("CoView advantage metadata rows are not aligned")
        ids = list(fields["coview_trajectory_id"])
        if len(set(ids)) != rows:
            raise ValueError("production packets require one row per logical trajectory")
        if (
            type(num_repeat) is not int
            or num_repeat < 2
            or set(Counter(fields["uid"]).values()) != {num_repeat}
        ):
            raise ValueError("CoView update requires complete configured question groups")
        for value in fields["coview_task_channel"]:
            _finite(value, "task channel")
        filtered, filter_record = _collaboration_range_filter(
            fields,
            _get(config, "coview_collaboration_range_floor", DEFAULT_COLLABORATION_RANGE_FLOOR),
        )
        # GDPO also normalizes across groups. Suppress the weak component before
        # that calculation so it cannot change another question's credit.
        raw_channel = fields["coview_collaboration_channel"]
        actor_channel = [0.0 if skip else c for c, skip in zip(raw_channel, filtered)]
        precomputed = None
        if "coview_precomputed_advantage" in fields:
            if len(fields["coview_precomputed_advantage"]) != rows:
                raise ValueError("precomputed advantage rows do not align")
            # Unfiltered precomputed advantages cannot be reused after changing
            # the inputs to cross-group normalization.
            if not any(filtered):
                precomputed = dict(zip(ids, fields["coview_precomputed_advantage"]))
        zero_variance_policy = _get(config, "coview_zero_variance", "skip_update")
        if zero_variance_policy not in {"skip_update", "raise"}:
            raise ValueError("coview_zero_variance must be skip_update or raise")
        advantages, returns = compute_coview_gdpo_advantage(
            data.batch["token_level_rewards"],
            data.batch["response_mask"],
            index=fields["uid"],
            task_channel=fields["coview_task_channel"],
            collaboration_channel=actor_channel,
            trajectory_ids=ids,
            precomputed_advantages=precomputed,
            expected_group_size=num_repeat,
            variance_floor=_get(config, "coview_variance_floor", 1e-4),
            task_weight=_get(config, "coview_task_weight", 1.0),
            collaboration_weight=_get(config, "coview_collaboration_weight", 2.0),
        )
        if "multi_modal_inputs" in fields or any(filtered):
            task_only, _ = compute_coview_gdpo_advantage(
                data.batch["token_level_rewards"],
                data.batch["response_mask"],
                index=fields["uid"],
                task_channel=fields["coview_task_channel"],
                collaboration_channel=[0.0] * rows,
                trajectory_ids=ids,
                expected_group_size=num_repeat,
                variance_floor=_get(config, "coview_variance_floor", 1e-4),
                task_weight=_get(config, "coview_task_weight", 1.0),
                collaboration_weight=_get(config, "coview_collaboration_weight", 2.0),
            )
        if "multi_modal_inputs" in fields:
            advantages = returns = _route_stage_advantages(
                advantages,
                task_only,
                _stage_lengths(data.batch["response_mask"], fields["multi_modal_inputs"]),
                fields["coview_reward"],
                filtered,
            )
        elif any(filtered):
            # Scalar-only estimator packets have no separate planner/answer spans.
            advantages[filtered] = task_only[filtered]
            returns = advantages
        record_advantage_decision(
            data,
            zero_variance=not bool((advantages != 0).any()),
            row_count=rows,
            group_ids=fields["uid"],
            zero_variance_policy=zero_variance_policy,
        )
        data.meta_info["coview_advantage_diagnostic"]["collaboration_range_filter"] = filter_record
        if "multi_modal_inputs" in fields:
            data.meta_info["coview_advantage_diagnostic"].update(
                estimator="coview_gdpo", collaboration_credit="planner_only"
            )
        data.batch["advantages"], data.batch["returns"] = advantages, returns
        return data

    compute_advantage._coview_bridge = True
    compute_advantage._coview_official = official_compute_advantage
    return compute_advantage


def install_verl_advantage_bridge():
    """Register the estimator and install one local, auditable entry-point bridge."""
    from verl.trainer.ppo import ray_trainer

    register_with_verl()
    if not getattr(ray_trainer.compute_advantage, "_coview_bridge", False):
        ray_trainer.compute_advantage = make_advantage_bridge(ray_trainer.compute_advantage)
    return ray_trainer.compute_advantage
