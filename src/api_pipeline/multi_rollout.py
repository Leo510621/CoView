"""Native multi-local evidence rollouts, shared by evaluation and real GRPO.

The two policy turns have independent inputs. Unmeasured counterfactuals remain
unmeasured and make the entire GRPO group ineligible, never a fabricated zero.
"""

import asyncio
from dataclasses import asdict
from contextlib import AsyncExitStack, nullcontext
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .debug import current_scope, emit
from .stage_timing import RolloutTimings
from .tagged_scoring import SCORE_PROTOCOL, TaggedAnswerScoringError
from .answer_labels import parse_answer
from .live_training import Trajectory, retain_inputs, log_inputs, _log_sample
from collab_vlm.research_plan.agent_loop import _checked_generation
from collab_vlm.research_plan.collaboration_labels import (
    episode_needs_collaboration,
    unique_official_partner,
)
from collab_vlm.research_plan.evidence import load_image
from collab_vlm.research_plan import multi_local
from .action_constraints import planner_constraint, answer_constraint
from .multi_region_helper import call_stage_prefix
from collab_vlm.research_plan.protocol import (
    RewardWeights,
    invalid_contract_reward,
    option_probabilities,
    calculate_reward,
    collaboration_contrast,
)


def _retrieval_call_counts(records, retrieval):
    """Count this rollout's actual attempts, excluding adjacent concurrent work."""
    stage_prefix = call_stage_prefix(retrieval["region_folder"])
    owned = [row for row in records if str(row.get("stage", "")).startswith(stage_prefix)]
    http = [
        row
        for row in owned
        if row.get("backend") in {"temporary_api_diagnostic", "model_studio", "local_vllm"}
        and row.get("attempt", 0) > 0
        and row.get("status") != "deadline_before_http"
    ]
    by_stage = {}
    for row in http:
        by_stage[row["stage"]] = by_stage.get(row["stage"], 0) + 1
    audit = retrieval.get("final_crop_audit", {})
    logical = (
        sum(not row.get("provenance_only", False) for row in retrieval["selections"].values())
        + len(retrieval["semantic_reviews"])
        + int(audit.get("status") in {"recorded", "unavailable"})
    )
    return {
        "retrieval_calls": len(http),
        "retrieval_logical_calls": logical,
        "retrieval_http_retry_attempts": sum(count - 1 for count in by_stage.values()),
        "retrieval_reused_calls": sum(row.get("status") == "reused_exact_input" for row in owned),
        "retrieval_call_records": len(owned),
    }


# Public three-control names used by the frozen reward function.
_CONDITION_NAMES = {
    "original": "original",
    "local": "replace_local",
    "cross": "replace_cross_case",
    "same": "replace_same_case",
}


def _invalid_answer_reward(
    *, weights, retrieval, violation_count, needs_collaboration, parsed, status, limits
):
    """A wrapper fault costs communication plus format only; J stays unmeasured.

    Without a reliable label there is no correctness credit and no fixed y, so
    this is an invalid final answer, not a claim that the model was wrong.
    """
    communication = weights.communication * retrieval["remote_cells"] / 256.0
    format_penalty = weights.format * violation_count
    total = -communication - format_penalty
    return {
        "reward": total,
        "total": total,
        "answer_reward": 0.0,
        "collaboration_reward": 0.0,
        "communication_penalty": communication,
        "format_penalty": format_penalty,
        "format_violations": violation_count,
        "budget": "0" if parsed["no_collaboration"] else parsed["budget"],
        "remote_blocks": retrieval["remote_cells"],
        "needs_collaboration": needs_collaboration,
        "answer_correct": False,
        "selected_answer": None,
        "Jswap": None,
        "scored": False,
        "counterfactual_status": status,
        "collaboration_gate": 0,
        "collaboration_term_status": "known_zero_gate",
        "weights": weights.as_dict(),
        "contrast_metric": limits.contrast_metric,
        "no_collaboration": parsed["no_collaboration"],
        "answer_status": "invalid_final_answer",
        "answer_validity_rule": "no reliable top-level answer tag; correctness reward 0, J unmeasured",
        "reward_defined": True,
    }


def _no_collaboration_reward(
    *, weights, correct, violation_count, needs_collaboration, selected, status
):
    """The policy chose NONE: answer and format only, no remote communication."""
    total = weights.answer * float(correct) - weights.format * violation_count
    return {
        "reward": total,
        "total": total,
        "answer_reward": weights.answer * float(correct),
        "collaboration_reward": 0.0,
        "communication_penalty": 0.0,
        "format_penalty": weights.format * violation_count,
        "format_violations": violation_count,
        "budget": "0",
        "remote_blocks": 0,
        "needs_collaboration": needs_collaboration,
        "answer_correct": correct,
        "selected_answer": selected,
        "Jswap": None,
        "counterfactual_status": status,
        "scored": False,
        "collaboration_gate": int(needs_collaboration and correct),
        "weights": weights.as_dict(),
        "no_collaboration": True,
        "rule": "no remote action, no measured collaboration contrast",
    }


def _measured_collaboration_reward(
    *,
    selected,
    target,
    probabilities,
    parsed,
    violation_count,
    weights,
    needs_collaboration,
    retrieval,
    limits,
    official_partner,
):
    """Use the measured contrast and the private partner label only at reward time."""
    measured = {public: probabilities[name] for name, public in _CONDITION_NAMES.items()}
    return calculate_reward(
        selected,
        target,
        measured,
        parsed["budget"],
        format_violations=violation_count,
        weights=weights,
        needs_collaboration=needs_collaboration,
        actual_remote_blocks=retrieval["remote_cells"],
        contrast_metric=limits.contrast_metric,
        planner_credit=getattr(limits, "planner_credit", "replacement"),
        no_remote_probability=probabilities.get("no_remote", {}).get(selected),
        official_partner=official_partner,
        requested_partner=parsed.get("collaborator"),
    )


def _unmeasured_controls_reward(
    *,
    weights,
    correct,
    needs_collaboration,
    retrieval,
    violation_count,
    parsed,
    selected,
    status,
    limits,
):
    """Control construction failed, but n*correct already zeroed the coefficient.

    Unknown J is not an unknown reward here; a failed control is retained as
    such instead of being replaced by an invented J=0.
    """
    communication = weights.communication * retrieval["remote_cells"] / 256.0
    format_penalty = weights.format * violation_count
    total = weights.answer * float(correct) - communication - format_penalty
    return {
        "reward": total,
        "total": total,
        "answer_reward": weights.answer * float(correct),
        "collaboration_reward": 0.0,
        "communication_penalty": communication,
        "format_penalty": format_penalty,
        "format_violations": violation_count,
        "budget": parsed["budget"],
        "remote_blocks": retrieval["remote_cells"],
        "needs_collaboration": needs_collaboration,
        "answer_correct": correct,
        "selected_answer": selected,
        "Jswap": None,
        "scored": False,
        "counterfactual_status": status,
        "collaboration_gate": 0,
        "collaboration_term_status": "known_zero_gate",
        "weights": weights.as_dict(),
        "contrast_metric": limits.contrast_metric,
        "controls_valid": False,
        "reward_defined": True,
    }


def _finalize_reward(reward, *, needs_collaboration, correct, reliable, answer_reading, parsed):
    """Attach the shared gates and collaboration-term status, in place."""
    reward.setdefault("reward_defined", True)
    reward.update(
        necessity_gate=int(needs_collaboration),
        correctness_gate=int(correct),
        collaboration_gate=int(needs_collaboration and correct),
        reliable_answer=reliable,
        strict_format_valid=answer_reading["strict_format_valid"],
        format_penalty_is_additive_not_a_multiplier=True,
    )
    reward.setdefault(
        "collaboration_term_status",
        "not_applicable_no_remote"
        if parsed["no_collaboration"]
        else "measured_signed_contrast"
        if reward.get("Jswap") is not None
        else "known_zero_gate",
    )
    return reward


def _build_reward(
    *,
    accuracy_only,
    selected,
    target,
    probabilities,
    parsed,
    valid_controls,
    violation_count,
    weights,
    needs_collaboration,
    retrieval,
    limits,
    answer_reading,
    status,
    official_partner=None,
):
    """Compute the reward for this policy action and the available score readings."""
    reliable = selected is not None
    correct = reliable and selected == target
    reward = None
    if not accuracy_only and not reliable:
        reward = _invalid_answer_reward(
            weights=weights,
            retrieval=retrieval,
            violation_count=violation_count,
            needs_collaboration=needs_collaboration,
            parsed=parsed,
            status=status,
            limits=limits,
        )
    elif not accuracy_only and valid_controls:
        if parsed["no_collaboration"]:
            reward = _no_collaboration_reward(
                weights=weights,
                correct=correct,
                violation_count=violation_count,
                needs_collaboration=needs_collaboration,
                selected=selected,
                status=status,
            )
        else:
            reward = _measured_collaboration_reward(
                selected=selected,
                target=target,
                probabilities=probabilities,
                parsed=parsed,
                violation_count=violation_count,
                weights=weights,
                needs_collaboration=needs_collaboration,
                retrieval=retrieval,
                limits=limits,
                official_partner=official_partner,
            )
    # Unknown J is not an unknown reward when n*correct already fixes its
    # coefficient to zero. Retain failed controls, not an invented J=0.
    if (
        not accuracy_only
        and reliable
        and not valid_controls
        and not (needs_collaboration and correct)
    ):
        reward = _unmeasured_controls_reward(
            weights=weights,
            correct=correct,
            needs_collaboration=needs_collaboration,
            retrieval=retrieval,
            violation_count=violation_count,
            parsed=parsed,
            selected=selected,
            status=status,
            limits=limits,
        )
    if reward is not None:
        # Skipping counterfactual scoring leaves the named planner action observable.
        # Its partner match is still needed for the group-relative advantage cap.
        if official_partner is not None and not parsed["no_collaboration"]:
            requested = parsed["collaborator"]
            reward.update(
                official_partner=official_partner,
                requested_partner=requested,
                partner_matches=requested == official_partner,
            )
        _finalize_reward(
            reward,
            needs_collaboration=needs_collaboration,
            correct=correct,
            reliable=reliable,
            answer_reading=answer_reading,
            parsed=parsed,
        )
    return reward


async def episode_rollout(
    backend, helper, episode, limits, *, greedy=False, diagnostic_scoring=False, accuracy_only=False
):
    timing = RolloutTimings()
    try:
        return await _episode_rollout(
            backend,
            helper,
            episode,
            limits,
            timing=timing,
            greedy=greedy,
            diagnostic_scoring=diagnostic_scoring,
            accuracy_only=accuracy_only,
        )
    except BaseException as error:
        recorded = timing.snapshot("failed")
        error.rollout_timings = recorded
        emit(
            "debug_rollout_timings",
            status="error",
            output=recorded,
            error_type=type(error).__name__,
        )
        raise


async def _episode_rollout(
    backend,
    helper,
    episode,
    limits,
    *,
    timing,
    greedy=False,
    diagnostic_scoring=False,
    accuracy_only=False,
):
    # Tagged-answer protocol: refuse a bare-label token budget up front.
    from .live_training import check_tagged_answer_budget

    check_tagged_answer_budget(limits)
    identity = current_scope().get("rollout_id", episode.episode_id + "/standalone")
    n = episode_needs_collaboration(episode)
    weights = RewardWeights(
        collaboration=limits.reward_collaboration_weight,
        communication=limits.reward_cost_weight,
        format=limits.reward_format_weight,
    )
    sampling = {
        "temperature": 0.0 if greedy else float(limits.temperature),
        "top_p": float(limits.top_p),
        "top_k": limits.top_k,
    }
    archive = os.environ.get("COVIEW_REPLAY_REFERENCE_ROOT")
    reuse_saved = os.environ.get("COVIEW_REUSE_SAVED_GENERATIONS") == "1"
    if reuse_saved or archive:
        raise ValueError(
            "saved-generation reuse is not supported by the shared-answer scoring protocol; "
            "full checkpoint resume remains supported"
        )
    from collab_vlm.research_plan.view_identity import identity_record

    # NOTE: `identity` above is the trajectory ID string used for request IDs,
    # exact-replay matching and extra.rollout_id. The public view record is a
    # separate name; shadowing it corrupts all three.
    view_record = identity_record(episode)
    local_view = view_record["local_view_id"]
    menu = multi_local.candidate_menu()
    with timing.stage("planner_prepare_and_render"):
        local = load_image(episode.local_image)
        local_image = Image.fromarray(local)
        candidate_sheet, menu_preview = multi_local.candidate_contact_sheet(local_image, menu)
        messages = multi_local.planner_messages(
            episode, local_image, menu, candidate_sheet=candidate_sheet, local_view_id=local_view
        )
        initial = await backend.render(messages)
    if (
        len(initial.images) != 1
        or len(initial.token_ids) + limits.planner_tokens > limits.max_context
    ):
        raise ValueError("planner image/context bound violated")
    if not np.array_equal(np.asarray(initial.images[0]), np.asarray(candidate_sheet)):
        raise ValueError("planner image differs from the labelled tile sheet")
    log_inputs(
        "debug_planner_processed_inputs",
        backend._inputs(initial),
        actual_image_count=1,
        planner_input_layout=multi_local.PLANNER_INPUT_LAYOUT,
    )
    emit("debug_planner_candidate_menu", output=menu_preview)
    planner_sampling = {
        **sampling,
        "max_tokens": limits.planner_tokens,
        "constraint": planner_constraint(tuple(v.id for v in episode.collaborators)),
    }
    with timing.stage("planner_generate"):
        planner = _checked_generation(
            await backend.generate(str(identity) + "/contract", initial, planner_sampling),
            limits.planner_tokens,
        )
    timing.generation("planner", planner)
    version = planner.actor_version
    if version != backend.actor_version:
        raise ValueError("planner policy version differs")
    planner_inputs = retain_inputs(backend._inputs(initial, initial.token_ids + planner.token_ids))
    release = getattr(backend, "release_render", None)
    if callable(release):
        # The retained copy is the planner's only later use of its processed
        # pixels; free the render cache copy while other rows are in flight.
        release(initial)
    raw = backend.decode(planner.token_ids)
    emit(
        "debug_request",
        input={
            "messages": messages,
            "input_ids": np.asarray(initial.token_ids),
            "remote_pixels_visible": False,
            "choices_visible": False,
            "sampling": sampling,
        },
        output={
            "text": raw,
            "sampled_ids": np.asarray(planner.token_ids),
            "sampled_logprobs": np.asarray(planner.logprobs),
            "actor_version": version,
        },
    )
    with timing.stage("contract_parse"):
        parsed, violations = multi_local.parse_contract(
            raw, [v.id for v in episode.collaborators], menu
        )
    selection_provenance = {
        key: parsed.get(key)
        for key in ("raw_local_evidence", "effective_local_evidence", "local_evidence_truncation")
    }
    if violations:
        reward = invalid_contract_reward(len(violations), weights=weights, needs_collaboration=n)
        extra = {
            "protocol": multi_local.PROTOCOL_VERSION,
            "rollout_id": identity,
            "contract_valid": False,
            "contract_text": raw,
            **selection_provenance,
            "score_protocol": SCORE_PROTOCOL,
            "error": violations,
            "reward": reward,
            "training_eligible": not accuracy_only,
            "execution_mode": "accuracy_only_evaluation" if accuracy_only else "training_rollout",
            "contract_tokens": len(planner.token_ids),
            "tool_tokens": 0,
            "answer_tokens": 0,
            "planner_image_count": 1,
            "planner_input_layout": multi_local.PLANNER_INPUT_LAYOUT,
            "planner_candidate_preview": menu_preview,
            "view_identity": view_record,
            "retrieval_calls": 0,
            "retrieval_logical_calls": 0,
            "retrieval_http_retry_attempts": 0,
            "retrieval_reused_calls": 0,
            "retrieval_call_records": 0,
            "score_calls": 0,
            "sampling": sampling,
            "generation": {"contract": asdict(planner), "answer": None},
            "generation_provenance": {
                "generation_source": "fresh_vllm_or_hf",
                "generation_reused": False,
                "fresh_generation": True,
            },
            "timings": timing.snapshot(),
        }
        emit("debug_rollout_complete", output=extra)
        _log_sample(episode, extra, messages)
        return Trajectory(
            episode.episode_id,
            list(initial.token_ids),
            list(planner.token_ids),
            [1] * len(planner.token_ids),
            list(planner.logprobs),
            planner_inputs,
            reward["reward"],
            version,
            extra,
            planner_inputs,
        )
    call_start = len(helper.client.calls)
    with timing.stage("original_retrieval"):
        locals_, remote, retrieval = await asyncio.to_thread(
            helper.retrieve_original, episode, parsed
        )
    remote_view = parsed["collaborator"]

    def conversation(pair):
        return multi_local.answer_messages(
            episode, pair[0], pair[1], local_view, remote_view, local_boxes=parsed["local_boxes"]
        )

    def evidence_pixels(pair):
        merged = np.asarray(multi_local.compose_local_evidence(pair[0], parsed["local_boxes"]))
        return [merged] + ([] if pair[1] is None else [pair[1]])

    def save_answer_images(name, pair):
        # Save exactly the clean images rendered for this answer condition;
        # source tile crops remain separately available in retrieval records.
        folder = Path(retrieval["region_folder"]) / "answer-inputs" / name
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, pixels in enumerate(evidence_pixels(pair)):
            path = folder / ("local-merged.png" if index == 0 else "remote.png")
            Image.fromarray(np.asarray(pixels)).save(path)
            paths.append(str(path))
        return paths

    original = ([a.copy() for a in locals_], None if remote is None else remote.copy())
    with timing.stage("answer_prepare_and_render_original"):
        answer_messages = conversation(original)
        answer_prompt = await backend.render(answer_messages)
    expected_count = 1 + int(remote is not None)
    if len(answer_prompt.images) != expected_count:
        raise ValueError("answer image count differs from selected crops")
    expected_pixels = evidence_pixels(original)
    if not all(
        np.array_equal(np.asarray(a), b) for a, b in zip(answer_prompt.images, expected_pixels)
    ):
        raise ValueError("answer image pixels differ from committed evidence")
    if len(answer_prompt.token_ids) + limits.answer_tokens > limits.max_context:
        raise ValueError("answer context exceeds the declared bound")
    tool = tuple(answer_prompt.token_ids)
    if len(planner.token_ids) + len(tool) + limits.answer_tokens > limits.max_response:
        raise ValueError("joint response exceeds the declared bound")
    log_inputs(
        "debug_answer_processed_inputs",
        backend._inputs(answer_prompt),
        actual_image_count=expected_count,
        local_crop_count=len(locals_),
        local_image_layout="single_spatial_composite_unselected_pixels_black",
        no_collaboration=parsed["no_collaboration"],
    )
    answer_input_images = {"original": save_answer_images("original", original)}
    answer_sampling = {
        **sampling,
        "max_tokens": limits.answer_tokens,
        "constraint": answer_constraint(tuple(episode.options)),
    }
    with timing.stage("answer_generate_original"):
        answer = _checked_generation(
            await backend.generate(str(identity) + "/answer", answer_prompt, answer_sampling),
            limits.answer_tokens,
        )
    timing.generation("answer_original", answer)
    if answer.actor_version != version or backend.actor_version != version:
        raise ValueError("planner/answer policy versions differ")
    raw_answer = backend.decode(answer.token_ids)
    answer_reading = parse_answer(raw_answer, episode.options)
    selected = answer_reading["selected_label"]
    emit(
        "debug_answer",
        input={"messages": answer_messages, "input_ids": np.asarray(tool), "sampling": sampling},
        output={
            "text": raw_answer,
            "selected_label": selected,
            "answer_parsing": answer_reading,
            "sampled_ids": np.asarray(answer.token_ids),
            "sampled_logprobs": np.asarray(answer.logprobs),
            "actor_version": version,
        },
    )
    inputs = retain_inputs(
        backend._inputs(answer_prompt, answer_prompt.token_ids + answer.token_ids)
    )
    response = planner.token_ids + tool + answer.token_ids
    mask = [1] * len(planner.token_ids) + [0] * len(tool) + [1] * len(answer.token_ids)
    old = list(planner.logprobs) + [0.0] * len(tool) + list(answer.logprobs)
    conditions = {"original": original}
    answer_correct = selected is not None and selected == episode.answer
    status = (
        "accuracy_only_no_counterfactuals"
        if accuracy_only
        else "not_applicable_no_collaboration"
        if parsed["no_collaboration"]
        else "computed"
    )
    if not parsed["no_collaboration"] and not accuracy_only and answer_correct:
        with timing.stage("replacement_selection"):
            conditions, retrieval = await asyncio.to_thread(
                helper.complete_replacements, episode, parsed, locals_, remote, retrieval
            )
        status = retrieval["controls_status"]
    elif not parsed["no_collaboration"] and not accuracy_only:
        # The correctness gate already zeroes the collaboration term for a wrong
        # answer, so the three counterfactual selections cannot change this
        # reward. Skip them; the trajectory still pays format and communication.
        status = "skipped_wrong_answer"
    likelihoods, probabilities, score_audits = {}, {}, {}
    condition_answers = {
        "original": {
            "raw_answer": raw_answer,
            "answer_parsing": answer_reading,
            "generation": asdict(answer),
            "sampling": answer_sampling,
            "training_action": True,
        }
    }
    # A control failure leaves J unmeasured. Reward remains defined when its
    # necessity/correctness coefficient is zero; retain pixels for diagnosis.
    pixel_controls_valid = parsed["no_collaboration"] or retrieval.get("controls_valid") is True
    valid_controls = pixel_controls_valid and status != "skipped_wrong_answer"
    if (
        not accuracy_only
        and pixel_controls_valid
        and answer_correct
        and selected is not None
        and not parsed["no_collaboration"]
    ):
        if set(conditions) != {"original", "local", "cross", "same"}:
            raise ValueError(
                "four-condition scoring requires all four committed evidence conditions"
            )
        # Preserve generation order (and therefore explicit per-call seeds),
        # but finish every condition before switching the resident GPU engine.
        # Scores do not feed any generation in this frozen-policy rollout.
        scoring_inputs = []
        if limits.planner_credit == "no_remote" and n:
            # Use the same local composite. Its answer is a scoring prefix only.
            conditions = {**conditions, "no_remote": (original[0], None)}
        for name, pair in conditions.items():
            with (
                timing.stage("answer_prepare_and_render_" + name)
                if name != "original"
                else nullcontext()
            ):
                prompt = (
                    answer_prompt
                    if name == "original"
                    else await backend.render(conversation(pair))
                )
            pixels = evidence_pixels(pair)
            if len(prompt.images) != len(pixels) or not all(
                np.array_equal(np.asarray(image), expected)
                for image, expected in zip(prompt.images, pixels)
            ):
                raise ValueError("counterfactual rendered different evidence pixels")
            if name == "no_remote":
                answer_input_images[name] = answer_input_images["original"][:1]
            elif (
                prompt.token_ids != answer_prompt.token_ids
                or prompt.prompt_text != answer_prompt.prompt_text
                or len(prompt.images) != expected_count
                or dict(prompt.mm_processor_kwargs) != dict(answer_prompt.mm_processor_kwargs)
                or [np.asarray(x).shape for x in prompt.images]
                != [np.asarray(x).shape for x in answer_prompt.images]
            ):
                raise ValueError("replacement changed text or image geometry")
            elif name != "original":
                answer_input_images[name] = save_answer_images(name, pair)
            generated = answer
            if name != "original":
                with timing.stage("answer_generate_" + name):
                    generated = _checked_generation(
                        await backend.generate(
                            str(identity) + "/answer/" + name, prompt, answer_sampling
                        ),
                        limits.answer_tokens,
                    )
                timing.generation("answer_" + name, generated)
                condition_raw = backend.decode(generated.token_ids)
                condition_answers[name] = {
                    "raw_answer": condition_raw,
                    "answer_parsing": parse_answer(condition_raw, episode.options),
                    "generation": asdict(generated),
                    "sampling": answer_sampling,
                    "training_action": False,
                }
            if generated.actor_version != version or backend.actor_version != version:
                raise ValueError("condition answers must use the same frozen actor")
            scoring_inputs.append((name, pair, prompt, generated))
        session = getattr(backend, "scoring_session", None)
        async with AsyncExitStack() as scoring_scope:
            if callable(session):
                await scoring_scope.enter_async_context(session())
            for name, pair, prompt, generated in scoring_inputs:
                try:
                    with timing.stage("answer_option_score_" + name):
                        reading = await backend.tagged_answer_option_scores(
                            str(identity) + "/score/" + name,
                            prompt,
                            generated,
                            tuple(episode.options),
                            answer_sampling,
                        )
                    if (
                        reading["actor_version"] != version
                        or set(reading["log_likelihoods"]) != set(episode.options)
                        or not all(math.isfinite(x) for x in reading["log_likelihoods"].values())
                    ):
                        raise ValueError(
                            "score must use the same finite frozen policy and all option labels"
                        )
                    likelihoods[name] = reading["log_likelihoods"]
                    probabilities[name] = option_probabilities(likelihoods[name])
                    score_audits[name] = {
                        **reading,
                        "status": "measured",
                        "fixed_selected_answer": selected,
                    }
                except TaggedAnswerScoringError as error:
                    if name != "no_remote":
                        valid_controls = False
                    score_audits[name] = {
                        "status": "unmeasured",
                        "error_type": type(error).__name__,
                        "reason": str(error),
                        "fixed_selected_answer": selected,
                    }
                emit(
                    "debug_option_scores",
                    condition=name,
                    input={
                        "messages": conversation(pair),
                        "fixed_selected_answer": selected,
                        "scoring_protocol": SCORE_PROTOCOL,
                    },
                    output={"audit": score_audits[name], "probabilities": probabilities.get(name)},
                )
        status = "computed" if valid_controls else "unmeasured_answer_prefix_or_label_score"
    violation_count = answer_reading["format_violations"]
    # A wrapper fault costs 0.1*F and nothing else. Without a RELIABLE label
    # there is no correctness credit and no fixed y, so J stays unmeasured;
    # communication and format are still charged. This is an invalid final
    # answer, not a claim that the model was semantically wrong.
    missing_decision = "no_remote" in conditions and "no_remote" not in probabilities
    reward = (
        None
        if missing_decision
        else _build_reward(
            accuracy_only=accuracy_only,
            selected=selected,
            target=episode.answer,
            probabilities=probabilities,
            parsed=parsed,
            valid_controls=valid_controls,
            violation_count=violation_count,
            weights=weights,
            needs_collaboration=n,
            retrieval=retrieval,
            limits=limits,
            answer_reading=answer_reading,
            status=status,
            official_partner=unique_official_partner(episode),
        )
    )
    unavailable = {
        "reward": None,
        "Jswap": None,
        "collaboration_reward": None,
        "counterfactual_status": status,
        "remote_blocks": retrieval["remote_cells"],
    }
    if missing_decision:
        unavailable.update(
            planner_credit="no_remote",
            D_no_remote=None,
            S_no_remote=None,
            counterfactual_status="unmeasured_no_remote_score",
        )
        if valid_controls:
            unavailable["Jswap"] = collaboration_contrast(
                probabilities["original"][selected],
                {name: probabilities[name][selected] for name in ("local", "cross", "same")},
                metric=limits.contrast_metric,
            )["value"]
    extra = {
        "protocol": multi_local.PROTOCOL_VERSION,
        "rollout_id": identity,
        "contract_valid": True,
        "contract": multi_local.public_contract(parsed),
        "contract_text": raw,
        **selection_provenance,
        "score_protocol": SCORE_PROTOCOL,
        "condition_answers": condition_answers,
        "option_score_audits": score_audits,
        "pixel_controls_valid": pixel_controls_valid,
        "scores_complete": len(probabilities) >= 4 and set(probabilities) == set(conditions),
        "answer": selected,
        "selected_answer": selected,
        "raw_answer": raw_answer,
        "strict_format_valid": answer_reading["strict_format_valid"],
        "answer_parsing": answer_reading,
        "answer_valid": selected in episode.options,
        "target": episode.answer,
        "reward": reward or unavailable,
        "training_eligible": not accuracy_only and reward is not None,
        "execution_mode": "accuracy_only_evaluation" if accuracy_only else "training_rollout",
        "replacement_status": status,
        "technical_replay_source": None,
        "probabilities": probabilities,
        "option_log_likelihoods": likelihoods,
        "contract_tokens": len(planner.token_ids),
        "tool_tokens": len(tool),
        "answer_tokens": len(answer.token_ids),
        "planner_image_count": 1,
        "planner_input_layout": multi_local.PLANNER_INPUT_LAYOUT,
        "planner_candidate_preview": menu_preview,
        "view_identity": view_record,
        "local_crop_count": len(locals_),
        "answer_image_count": expected_count,
        "local_image_count": 1,
        "local_image_layout": "single_spatial_composite_unselected_pixels_black",
        "answer_input_images": answer_input_images,
        "no_collaboration": parsed["no_collaboration"],
        "retrieval": retrieval,
        **_retrieval_call_counts(helper.client.calls[call_start:], retrieval),
        "score_calls": sum(len(x) for x in likelihoods.values()),
        "diagnostic_answer_generations": len(condition_answers) - 1,
        "sampling": sampling,
        "generation": {"contract": asdict(planner), "answer": asdict(answer)},
        "generation_provenance": {
            "generation_source": "fresh_vllm_or_hf",
            "generation_reused": False,
            "fresh_generation": True,
        },
        "timings": timing.snapshot(),
    }
    emit(
        "debug_joint_mask", output={"mask": np.asarray(mask), "behavior_logprobs": np.asarray(old)}
    )
    emit("debug_rollout_complete", output=extra)
    _log_sample(episode, extra, messages)
    return Trajectory(
        episode.episode_id,
        list(initial.token_ids),
        list(response),
        mask,
        old,
        inputs,
        None if reward is None else reward["reward"],
        version,
        extra,
        planner_inputs,
    )
