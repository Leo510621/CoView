"""Strict local VLM reply parsing and source-bound semantic region selection.

The frozen 72B model selects source pixels; the trainable 7B policy answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .prompts import PROMPT_POLICY_VERSION, region_prompt

# Legacy single-region path: unchanged historical {choice,status} contract.
from .selector_protocol import (
    message_text,
    strict_json_object,
    legacy_choice_schema as choice_schema,
    legacy_parse_choice as parse_choice,
)
from .debug import emit, require, traced as traced
from .core import (
    Contract,
    Rect,
    build_conditions,
    candidate_sheet,
    canonical_json,
    crop,
    feasible_originals,
    local_donor_candidates,
    remote_candidates as remote_candidate_bank,
    save_image,
    validate_plan,
    write_json,
)


def image_part(path: Path) -> dict:
    """Pass a local image path to the owned model worker, without HTTP encoding."""
    return {"type": "image", "image": str(Path(path).resolve(strict=True))}


def evidence_payload(content: list, max_tokens: int) -> dict:
    return {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def helper_json_object(response: dict) -> dict:
    """Parse finite JSON without repair; API transport validates before returning."""
    return strict_json_object(message_text(response))


def validate_source_ownership(sample: dict, contract: Contract, image_map: dict) -> dict:
    """Check actual source IDs, paths and pixels before requesting any regions."""

    def source(image_id):
        path = Path(image_map[image_id]["image"]).resolve(strict=True)
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        return {"image_id": image_id, "resolved_path": str(path), "pixels": pixels}

    anchor_views = list(
        dict.fromkeys([sample["local_view"], *sample.get("collaborators", sample["views"])])
    )
    anchors = [{"view": view, **source(sample["views"][view])} for view in anchor_views]
    cross = source(sample["cross_case_image"])
    comparisons = [
        {
            "anchor_view": item["view"],
            "anchor_image_id": item["image_id"],
            "same_image_id": cross["image_id"] == item["image_id"],
            "same_resolved_path": cross["resolved_path"] == item["resolved_path"],
            "identical_rgb_pixels": bool(np.array_equal(cross["pixels"], item["pixels"])),
        }
        for item in anchors
    ]
    checks = {
        "different_source_group": sample["source_group"] != sample["cross_case_source_group"],
        "cross_image_id_outside_anchor_views": all(not row["same_image_id"] for row in comparisons),
        "cross_resolved_path_outside_anchor_views": all(
            not row["same_resolved_path"] for row in comparisons
        ),
        "cross_pixels_differ_from_every_anchor_view": all(
            not row["identical_rgb_pixels"] for row in comparisons
        ),
    }
    bindings = {
        "local": sample["views"][sample["local_view"]],
        "remote": sample["views"][contract.collaborator],
        "cross": cross["image_id"],
    }
    output = {"source_bindings": bindings, "comparisons": comparisons, "checks": checks}
    require(
        "debug_source_ownership",
        checks,
        rp="RP pp.4,8: cross-case evidence uses a different source",
        input={
            "source_group": sample["source_group"],
            "cross_case_source_group": sample["cross_case_source_group"],
            "anchor_sources": anchors,
            "cross_source": cross,
        },
        output=output,
    )
    return output


def resolve_regions(
    client, sample: dict, contract: Contract, image_map: dict, folder: Path, *, phase="all"
) -> tuple[dict, dict]:
    """Select original evidence first; defer controls until an answer needs them.

    The default retains the complete diagnostic interface. The staged training path
    persists its answer-blind original selection and resumes the same selection
    for controls, without reselecting the evidence used to generate the answer.
    """
    if phase not in {"all", "original", "replacements"}:
        raise ValueError("unknown region selection phase")
    local_id = sample["views"][sample["local_view"]]
    remote_id = sample["views"][contract.collaborator]
    cross_id = sample["cross_case_image"]
    ownership = validate_source_ownership(sample, contract, image_map)
    arrays = {
        name: np.array(Image.open(image_map[identifier]["image"]).convert("RGB"))
        for name, identifier in (("local", local_id), ("remote", remote_id), ("cross", cross_id))
    }
    geometry_profile = getattr(client, "geometry_profile", "legacy_rectangles_v1")
    max_attempts = getattr(client, "region_max_attempts", 3)
    if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
        raise ValueError("region_max_attempts must be an integer from 1 through 3")
    # The local evidence region is drawn by the small policy in its contract and
    # is never selected remotely. Only its same-shape donor is chosen here.
    local_target = contract.local_rect
    local_donors = local_donor_candidates(local_target)
    remote_candidates = remote_candidate_bank(contract.budget, geometry_profile)
    # A rotation is another legal shape, not a license to change shape across
    # conditions. Each original must have a disjoint same-shaped control.
    remote_originals = feasible_originals(remote_candidates)
    if not remote_originals:
        raise ValueError("geometry profile has no feasible same-shape original/control pair")
    chosen, notes, selections, selection_history, control_reviews = {}, {}, {}, {}, {}
    semantic_quality_gate = getattr(client, "semantic_quality_gate", True)
    if type(semantic_quality_gate) is not bool:
        raise ValueError("semantic_quality_gate must be an explicit boolean")
    enforce_note_limit = getattr(client, "enforce_note_word_limit", True)
    if type(enforce_note_limit) is not bool:
        raise ValueError("enforce_note_word_limit must be an explicit boolean")
    original_context = {
        "question": sample["question"],
        "frozen_contract": contract.public(),
        "source_group": sample["source_group"],
        "cross_case_source_group": sample["cross_case_source_group"],
        "source_bindings": ownership["source_bindings"],
        "semantic_quality_gate": semantic_quality_gate,
        "policy_local_evidence": local_target.public(),
        "enforce_note_word_limit": enforce_note_limit,
        "geometry_profile": geometry_profile,
        "region_max_attempts": max_attempts,
    }
    if phase == "replacements":
        if json.loads((folder / "region-original-context.json").read_text()) != original_context:
            raise ValueError("deferred original question, contract, or source ownership changed")
        for name, pixels in arrays.items():
            with Image.open(folder / "frozen-original-sources" / (name + ".png")) as saved_image:
                if not np.array_equal(np.asarray(saved_image.convert("RGB")), pixels):
                    raise ValueError("deferred original source pixels changed")
        saved = json.loads((folder / "region-original-plan.json").read_text())
        if set(saved) != {"local_target", "remote", "selection_notes"}:
            raise ValueError("deferred selection requires exactly the frozen original regions")
        if Rect.parse(saved["local_target"]) != local_target:
            raise ValueError("deferred local evidence differs from the committed contract region")
        chosen = {"remote": Rect.parse(saved["remote"])}
        if chosen["remote"] not in remote_originals.values():
            raise ValueError("deferred original region is outside the offered inventory")
        notes = {name: saved["selection_notes"][name] for name in ("remote",)}
        if any(type(value) is not str or not value.strip() for value in notes.values()):
            raise ValueError("deferred original selection notes are incomplete")
        selections = json.loads((folder / "selection-progress.json").read_text())
        selection_history = json.loads((folder / "region-selection-history.json").read_text())
        if set(selections) != set(chosen) or set(selection_history) != set(chosen):
            raise ValueError("deferred original selection history is incomplete")
        chosen["local_target"] = local_target
        for name, candidates in (("remote", remote_originals),):
            selected = selections[name]
            history = selection_history[name]
            if (
                not history
                or selected["choice"] not in candidates
                or candidates[selected["choice"]] != chosen[name]
                or history[-1]["rectangle"] != chosen[name].public()
                or history[-1]["note"] != notes[name]
            ):
                raise ValueError("deferred original region differs from its recorded selection")

    def choose(name, source_name, candidates, instruction, reference=None):
        if not candidates:
            raise ValueError("empty legal candidate inventory")
        attempt = len(selection_history.get(name, [])) + 1
        stem = name if attempt == 1 else name + "-attempt-" + str(attempt)
        content, image_files = [], []
        if reference is not None:
            path = folder / "region-inputs" / (stem + "-reference.png")
            save_image(path, reference)
            image_files.append(str(path.relative_to(folder)))
            content += [text("REFERENCE evidence region"), image_part(path)]
        path = folder / "region-inputs" / (stem + "-full.png")
        save_image(path, arrays[source_name])
        image_files.append(str(path.relative_to(folder)))
        content += [text("FULL source image; for context only"), image_part(path)]
        path = folder / "region-inputs" / (stem + "-candidates.png")
        save_image(path, candidate_sheet(arrays[source_name], candidates))
        image_files.append(str(path.relative_to(folder)))
        content += [
            text("CANDIDATE CROPS with printed IDs; choose one of these IDs"),
            image_part(path),
        ]
        context = {
            "question": sample["question"],
            "frozen_contract": contract.public(),
            "source_role": source_name,
            "selection_task": name,
            "candidates": {key: rect.public() for key, rect in candidates.items()},
        }
        source_ids = {"local": local_id, "remote": remote_id, "cross": cross_id}
        reference_role, reference_name = (
            ("local", "local_target") if name in {"remote", "local_donor"} else ("remote", "remote")
        )
        context.update(
            prompt_policy_version=PROMPT_POLICY_VERSION,
            source_image_id=source_ids[source_name],
            reference_region=None
            if reference is None
            else {
                "source_role": reference_role,
                "source_image_id": source_ids[reference_role],
                "rectangle": chosen[reference_name].public(),
                "same_source_image": source_name == reference_role,
            },
        )
        prompt = region_prompt(name, context, instruction)
        content.append(text(prompt))
        schema = choice_schema(candidates, name)
        payload = evidence_payload(content, 256)
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "region_choice", "strict": True, "schema": schema},
        }
        response = client.complete(folder.name + "-select-" + name, payload)
        value = parse_choice(response, candidates, name)
        # Historical artifact readers expect selection_notes; this finite code
        # is metadata, not mandatory model-generated explanation text.
        value["note"] = "status:" + value["status"]
        chosen[name] = candidates[value["choice"]]
        notes[name] = value["note"]
        selections[name] = {
            "choice": value["choice"],
            "status": value["status"],
            "candidate_count": len(candidates),
            "call": client.calls[-1]["folder"],
            "attempt": attempt,
            "image_files": image_files,
        }
        selection_history.setdefault(name, []).append(
            {
                **selections[name],
                "rectangle": chosen[name].public(),
                "note": value["note"],
                "input": context,
            }
        )
        write_json(folder / "region-selection-history.json", selection_history)
        emit(
            "debug_region_selection",
            rp="RP pp.4,8",
            selection=name,
            selection_attempt=attempt,
            input=context,
            output={"rectangle": chosen[name].public(), **value},
            source_image_id={"local": local_id, "remote": remote_id, "cross": cross_id}[
                source_name
            ],
            artifact=str(folder / "selection-progress.json"),
        )
        write_json(folder / "selection-progress.json", selections)
        print("region ready:", folder.name, name, value["choice"], flush=True)

    def choose_control(name, source_name, candidates, instruction, reference):
        from .selector_review import REVIEW_SCHEMA, parse_review, review_context, review_prompt

        remaining, reviews = dict(candidates), []
        for attempt in range(1, (max_attempts if semantic_quality_gate else 1) + 1):
            rejected = (
                (
                    " Previously rejected choices and visual reasons: "
                    + canonical_json(
                        [
                            {key: row[key] for key in ("choice", "role_consistency", "reason_code")}
                            for row in reviews
                        ]
                    )
                )
                if reviews
                else ""
            )
            choose(name, source_name, remaining, instruction + rejected, reference=reference)
            candidate = chosen[name]
            context = review_context(
                question=sample["question"],
                frozen_contract=contract.public(),
                role=name,
                rectangle=candidate.public(),
                selection_note=notes[name],
            )
            review_content, image_files = [], []
            for label, role, pixels in (
                ("FULL SOURCE", "full", arrays[source_name]),
                ("REFERENCE", "reference", reference),
                ("SELECTED CROP", "selected", crop(arrays[source_name], candidate)),
            ):
                path = folder / "region-inputs" / f"{name}-review-{attempt}-{role}.png"
                save_image(path, pixels)
                image_files.append(str(path.relative_to(folder)))
                review_content += [text(label), image_part(path)]
            review_content.append(text(review_prompt(context)))
            payload = evidence_payload(review_content, 300)
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "replacement_role_review",
                    "strict": True,
                    "schema": REVIEW_SCHEMA,
                },
            }
            response = client.complete(folder.name + "-audit-" + name + "-" + str(attempt), payload)
            decision = parse_review(message_text(response))
            state = decision["role_consistency"]
            row = {
                "attempt": attempt,
                "selection_attempt": selections[name]["attempt"],
                "choice": selections[name]["choice"],
                "rectangle": candidate.public(),
                "selection_call": selections[name]["call"],
                "review_call": client.calls[-1]["folder"],
                "input": context,
                "image_files": image_files,
                "semantic_quality_gate": semantic_quality_gate,
                "semantic_quality_passed": False,
                "diagnostic_only": not semantic_quality_gate,
                "operationally_accepted": not semantic_quality_gate or state != "contradiction",
                "semantic_certificate": False,
                "uncertainty_unresolved": state != "consistent",
                **decision,
            }
            reviews.append(row)
            control_reviews[name] = reviews
            write_json(folder / "control-semantic-reviews.json", control_reviews)
            emit(
                "debug_control_semantics",
                "rejected_by_vlm"
                if state == "contradiction"
                else "uncertain"
                if state == "uncertain"
                else "accepted_by_vlm",
                rp="RP pp.4,8: answer-blind role consistency; no semantic certificate",
                selection=name,
                input=context,
                output=row,
                artifact=str(folder / "control-semantic-reviews.json"),
            )
            if row["operationally_accepted"]:
                return
            del remaining[selections[name]["choice"]]
            if not remaining:
                break
        raise ValueError("no " + name + " selection passed the bounded contradiction check")

    # The local evidence region now arrives inside the policy's own contract,
    # so there is no remote local-target selection or screen to perform. The
    # selector never chooses what counts as local evidence.
    chosen["local_target"] = local_target
    notes["local_target"] = "policy-drawn local evidence region from the submitted contract"
    local_reference = crop(arrays["local"], chosen["local_target"])
    if phase != "replacements":
        choose(
            "remote",
            "remote",
            remote_originals,
            "Find the REQUESTED information in the collaborator view. The reference is the local target; use "
            "appearance and road context to locate the requested remote evidence, not just arbitrary similar road texture.",
            reference=local_reference,
        )
        write_json(
            folder / "region-original-plan.json",
            {
                **{name: chosen[name].public() for name in ("local_target", "remote")},
                "selection_notes": {name: notes[name] for name in ("local_target", "remote")},
            },
        )
        write_json(
            folder / "policy-local-evidence.json",
            {
                "source": "small_policy_contract",
                "selected_by": "local_7b_policy",
                "rectangle": local_target.public(),
                "grid": 16,
                "blocks": local_target.blocks,
                "budget_tier": contract.budget,
                "budget_applies_to": "collaborator_image_only",
                "donor_candidate_count": len(local_donors),
            },
        )
        write_json(folder / "region-original-context.json", original_context)
        for name, pixels in arrays.items():
            save_image(folder / "frozen-original-sources" / (name + ".png"), pixels)
    remote_reference = crop(arrays["remote"], chosen["remote"])
    if phase == "original":
        return {"original": (arrays["local"], remote_reference)}, {
            "source_bindings": ownership["source_bindings"],
            "source_ownership": ownership,
            "cross_case_source_group_different": True,
            "local_evidence_source": "small_policy_contract",
            "local_target_vlm_screened": False,
            "semantic_quality_gate": semantic_quality_gate,
            "semantic_quality_passed": False,
            "replacement_status": "not_requested",
        }
    choose_control(
        "local_donor",
        "local",
        local_donors,
        "Choose a distractor from elsewhere in the SAME local image. Match the reference's color, road/scene "
        "texture and image quality, but omit the target object/evidence relevant to the question. It will be "
        "pasted into the original local target location; do not choose another region that still supplies that target fact.",
        reference=local_reference,
    )
    choose_control(
        "same_case",
        "remote",
        {
            key: rect
            for key, rect in remote_candidates.items()
            if (rect.w, rect.h) == (chosen["remote"].w, chosen["remote"].h)
            and rect.disjoint(chosen["remote"])
        },
        "Choose a SAME-view remote distractor: similar nuisance appearance/quality to the requested reference, "
        "but another region that does not contain the requested target fact.",
        reference=remote_reference,
    )
    choose_control(
        "cross_case",
        "cross",
        {
            key: rect
            for key, rect in remote_candidates.items()
            if (rect.w, rect.h) == (chosen["remote"].w, chosen["remote"].h)
        },
        "Choose a CROSS-case remote distractor from this DIFFERENT source sequence. Match nuisance appearance/quality "
        "to the requested reference, without providing the requested target fact.",
        reference=remote_reference,
    )
    plan = {name: rect.public() for name, rect in chosen.items()}
    plan["selection_notes"] = notes
    rects = validate_plan(plan, contract.budget, geometry_profile=geometry_profile)
    write_json(folder / "region-plan.json", plan)
    write_json(
        folder / "region-selection-attempts.json",
        {
            "selector": "legal candidate IDs with constrained JSON",
            "selections": selections,
            "candidate_scope": "finite shape-matched rectangle bank; no unrestricted coverage claim",
            "geometry_profile": geometry_profile,
            "region_max_attempts": max_attempts,
        },
    )
    conditions, checks = build_conditions(arrays["local"], arrays["remote"], arrays["cross"], rects)
    return conditions, {
        **checks,
        "source_bindings": ownership["source_bindings"],
        "source_ownership": ownership,
        "cross_case_source_group_different": True,
        "region_selection_attempts": max(1, len(selection_history.get("remote", []))),
        "local_evidence_source": "small_policy_contract",
        "local_target_vlm_screened": False,
        "semantic_quality_gate": semantic_quality_gate,
        "semantic_quality_passed": False,
        "control_role_review_completed": set(control_reviews)
        == {"local_donor", "same_case", "cross_case"},
        "unresolved_control_contradictions": any(
            rows[-1]["role_consistency"] == "contradiction" for rows in control_reviews.values()
        ),
        "control_semantic_certificate": False,
        "control_semantic_uncertainty_roles": [
            name for name, rows in control_reviews.items() if rows[-1]["uncertainty_unresolved"]
        ],
    }
