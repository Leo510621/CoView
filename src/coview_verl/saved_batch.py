"""Validate reuse of one complete, never-updated initial rollout batch.

This is a recovery input, not a rollout cache. Only schedule step 1 / actor 0
from the same declared checkpoint is eligible. No model, API or torch import
is needed for receipt checks; the worker loads the preserved CPU packets.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import re


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def json_value(value):
    """Normalize tuple/list serialization exactly as the original raw receipt."""
    return json.loads(json.dumps(value, allow_nan=False))


def prepare_saved_batch(option, method, output_root):
    if not isinstance(option, dict) or set(option) != {"source_attempt", "checkpoint"}:
        raise ValueError("saved_complete_batch requires source_attempt and checkpoint")
    attempt = Path(option["source_attempt"]).resolve(strict=True)
    source = attempt.parent.parent
    if attempt.parent.name != "rollouts" or source == Path(output_root).resolve():
        raise ValueError("saved complete batch must belong to a distinct preserved run")
    checkpoint = Path(option["checkpoint"]).resolve(strict=True)
    if checkpoint.name != "global_step_0":
        raise ValueError("saved complete batch supports only the declared step-zero checkpoint")
    for name in (
        "data.pt",
        "actor/model_world_size_1_rank_0.pt",
        "actor/optim_world_size_1_rank_0.pt",
        "actor/extra_state_world_size_1_rank_0.pt",
    ):
        path = checkpoint / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("saved batch parent checkpoint is incomplete")
    source_method = json.loads((source / "method-config.json").read_text())
    expected, actual = deepcopy(source_method), deepcopy(method)
    expected.pop("output_root", None)
    actual.pop("output_root", None)
    if expected != actual:
        raise ValueError("saved batch scientific method or fixed dataset/schedule changed")
    framework = read_rows(source / "framework.jsonl")
    if any(row.get("event") == "actual_optimizer_update" for row in framework):
        raise ValueError("source batch belongs to a run with an actual optimizer update")
    complete = [
        row
        for row in framework
        if row.get("event") == "complete_rollout_batch"
        and Path(row.get("evidence", "")).resolve() == attempt
    ]
    if (
        len(complete) != 1
        or complete[0].get("global_step") != 1
        or complete[0].get("actor_version") != 0
        or complete[0].get("trajectories") != 8
        or complete[0].get("questions") != 2
    ):
        raise ValueError(
            "source must contain one complete initial batch of eight trajectories / two questions"
        )
    restores = [
        row
        for row in read_rows(source / "trainer-events.jsonl")
        if row.get("event") == "official_restore_complete"
        and row.get("global_step") == 0
        and row.get("official_trainloader_restore") is True
        and Path(row.get("restored_from") or "").resolve() == checkpoint
    ]
    if len(restores) != 1:
        raise ValueError("source did not restore the same declared complete checkpoint zero")
    rows = read_rows(attempt / "trajectories.jsonl")
    if len(rows) != 8 or [row.get("row") for row in rows] != list(range(8)):
        raise ValueError("source raw trajectory order or denominator is incomplete")
    uids = [row.get("uid") for row in rows]
    episodes = [row.get("episode_id") for row in rows]
    if (
        not all(isinstance(x, str) and x for x in uids + episodes)
        or len(set(uids)) != 2
        or uids[:4] != [uids[0]] * 4
        or uids[4:] != [uids[4]] * 4
        or episodes[:4] != [episodes[0]] * 4
        or episodes[4:] != [episodes[4]] * 4
    ):
        raise ValueError("source is not two ordered complete same-question groups")
    for i, row in enumerate(rows):
        packet = attempt / f"trajectory-{i:03d}.pt"
        if row.get("actor_version") != 0 or not packet.is_file() or not packet.stat().st_size:
            raise ValueError("source packet missing or sampled from a different policy")
        provenance = row.get("extra", {}).get("generation_provenance", {})
        if (
            provenance.get("fresh_generation") is not True
            or provenance.get("generation_reused") is not False
        ):
            raise ValueError("source batch itself must contain original live generations")
    return {
        "source_run": str(source),
        "source_attempt": str(attempt),
        "checkpoint": str(checkpoint),
        "rows": rows,
        "complete_receipt": complete[0],
        "restore_receipt": restores[0],
        "method_seed": int(method["seed"]),
    }


def validate_packet(item, row, *, expected_episode, prompt_ids, seed, official_partner=None):
    from api_pipeline.action_constraints import VERSION
    from collab_vlm.research_plan.multi_local import is_placeholder_remote_request
    from coview_verl.actor import validate_trajectory_packet

    validate_trajectory_packet(item)
    if item.episode_id != expected_episode or row["episode_id"] != expected_episode:
        raise ValueError("saved batch differs from the current fixed data cursor")
    if item.actor_version != 0 or item.prompt_ids != list(prompt_ids):
        raise ValueError("saved actor version or actual planner prompt IDs changed")
    bindings = {
        "response_ids": item.response_ids,
        "action_mask": item.mask,
        "behavior_logprobs": item.old_logprobs,
        "reward": item.reward,
        "extra": item.extra,
    }
    for name, value in bindings.items():
        if json_value(value) != row.get(name):
            raise ValueError("saved packet differs from its original raw " + name)
    if (
        item.extra.get("execution_mode") != "training_rollout"
        or item.extra.get("training_eligible") is not True
        or not isinstance(item.reward, (float, int))
        or not math.isfinite(item.reward)
    ):
        raise ValueError("saved packet has no complete eligible training reward")
    contract = item.extra.get("contract") or {}
    requested = contract.get("collaborator")
    if item.extra.get("contract_valid") and requested not in (None, "NONE"):
        if is_placeholder_remote_request(contract.get("request")):
            raise ValueError("saved remote placeholder was scored under an earlier request rule")
        if official_partner is not None:
            recorded_match = (item.extra.get("reward") or {}).get("partner_matches")
            if recorded_match is not (requested == official_partner):
                raise ValueError(
                    "saved partner match is missing or differs from the current episode"
                )
    for stage in ("contract", "answer"):
        generation = item.extra.get("generation", {}).get(stage)
        if generation is None and stage == "answer" and item.extra["answer_tokens"] == 0:
            continue
        if (
            not isinstance(generation, dict)
            or generation.get("backend") != "vllm"
            or generation.get("actor_version") != 0
        ):
            raise ValueError("saved sampled stage is not the original actor-zero vLLM generation")
        # Historical masks remain replayable, but these packets bring their old rewards
        # into a new optimizer update. Only reuse an on-protocol sampled contract.
        constraint = generation.get("sampling", {}).get("constraint") or {}
        if stage == "contract" and constraint.get("version") != VERSION:
            raise ValueError("saved rollout uses a different planner grammar and reward protocol")
        match = re.fullmatch(r"verl-v0-(\d+)", generation.get("generation_batch_id", ""))
        if (
            match is None
            or not 100000 < int(match.group(1)) < 200000
            or generation.get("sampling", {}).get("seed") != (seed + int(match.group(1))) % (2**31)
        ):
            raise ValueError("saved generation lacks its explicit original per-stage sampling seed")


def annotate_reuse(item, source, source_row):
    """Retain all original generations/rewards; change only provenance metadata."""
    original = deepcopy(item.extra["generation_provenance"])
    item.extra = deepcopy(item.extra)
    item.extra["generation_provenance"] = {
        "fresh_generation": False,
        "generation_reused": True,
        "reuse_kind": "complete_unupdated_batch",
        "source_run": source["source_run"],
        "source_attempt": source["source_attempt"],
        "source_row": source_row,
        "source_actor_version": 0,
        "source_trajectory_id": item.extra["rollout_id"],
        "original_generation_provenance": original,
    }
    return item
