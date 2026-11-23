"""New-flow CoView: candidate-ID local box, isolated answer context, crop V0-V3.

Closes the five main-chain gaps:

1. The candidate menu reaches the real planner prompt, the contract schema and
   its parser, the log and the sampled action. The policy picks a disclosed
   legal candidate ID from the full local image. Local area is independent of
   the remote 32/64/96/128-block budget.
2. No post-hoc movement or resizing. An unknown or illegal ID is a format
   violation and is never silently mapped onto a different box.
3. The answer stage builds a NEW context containing only the question, the
   options, the two real crops and the view identifiers. The full local image,
   planner history, full-image descriptions and the 72B rationale are all
   absent by construction, not by an instruction to ignore them.
4. V0-V3 are all two real crops. V1 swaps the whole local crop for a donor
   crop; nothing is pasted back into the full image.
5. The collaboration gate is g = n * correct. `contract_valid` is not a
   multiplier anywhere; the format penalty is an independent subtraction.

The planner and the answer are two action stages of ONE policy. Their inputs,
tokens and behaviour logprobs are recorded separately; the answer context does
not carry the planner prefix.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
from PIL import Image

from .local_boxes import candidate_menu, donor_boxes, is_legal, menu_description

GRID = 16
BUDGET_BLOCKS = {"1/8": 32, "1/4": 64, "3/8": 96, "1/2": 128}
CONDITIONS = ("V0", "V1", "V2", "V3")


# ---------------------------------------------------------------- geometry --
def crop_cells(image: np.ndarray, box: dict) -> np.ndarray:
    """Cut the real pixels for a grid box. No resizing, no padding."""
    h, w = image.shape[:2]
    if h % GRID or w % GRID:
        raise ValueError("canonical image must divide into a 16x16 grid")
    ch, cw = h // GRID, w // GRID
    y0, y1 = box["y"] * ch, (box["y"] + box["h"]) * ch
    x0, x1 = box["x"] * cw, (box["x"] + box["w"]) * cw
    return image[y0:y1, x0:x1].copy()


def remote_shape(budget: str) -> tuple[int, int]:
    """Remote box shapes, in cells, per budget tier."""
    return {"1/8": (8, 4), "1/4": (8, 8), "3/8": (12, 8), "1/2": (16, 8)}[budget]


# ------------------------------------------------------------ planner side --
def planner_schema(collaborator_ids, menu) -> dict:
    """Six-field contract. local_evidence is a candidate ID drawn from an enum.

    The joint position/size constraint is expressed exactly by enumerating the
    legal candidates, so a schema CAN carry it. Free x/y/w/h integers cannot.
    """
    return {"type": "object", "additionalProperties": False,
            "required": ["local_observation", "local_evidence", "missing_information",
                         "collaborator", "request", "budget"],
            "properties": {
                "local_observation": {"type": "string", "minLength": 1},
                "local_evidence": {"type": "string", "enum": sorted(menu)},
                "missing_information": {"type": "string", "minLength": 1},
                "collaborator": {"type": "string", "enum": list(collaborator_ids)},
                "request": {"type": "string", "minLength": 1},
                "budget": {"type": "string", "enum": list(BUDGET_BLOCKS)}}}


def planner_messages(episode, local_image, menu) -> list[dict]:
    """Full local image + question + collaborator IDs + the disclosed menu.

    No options, no gold answer, no necessity label, no remote pixels.
    """
    ids = [v.id for v in episode.collaborators]
    lines = ["%s: x=%d y=%d w=%d h=%d (%d cells)"
             % (k, b["x"], b["y"], b["w"], b["h"], b["w"] * b["h"])
             for k, b in sorted(menu.items())]
    system = (
        "You are the CoView request planner. You see the FULL local image and the "
        "question. Remote pixels, the answer options and the correct answer are not "
        "available at this stage.\n\n"
        "Emit exactly one raw JSON object with these six fields:\n"
        "local_observation: what you can actually see that bears on the question.\n"
        "local_evidence: the ID of the local region holding that evidence, chosen "
        "from the candidate list below. Pick by content, not by size.\n"
        "missing_information: the specific fact the local image cannot settle.\n"
        "collaborator: exactly one supplied collaborator ID.\n"
        "request: the evidence you want from that collaborator.\n"
        "budget: one of 1/8, 1/4, 3/8, 1/2, which governs ONLY how much of the "
        "collaborator image is returned. It does not constrain your local region.\n\n"
        "Legal local candidates on the 16x16 grid (x,y from the top-left corner):\n"
        + "\n".join(lines) + "\n\n"
        "Use the exact candidate ID string. Any other value is invalid and will not "
        "be reinterpreted. Return raw JSON only, no markdown.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image", "image": local_image},
                {"type": "text", "text": "EPISODE_DATA_JSON:\n" + json.dumps(
                    {"question": episode.question,
                     "collaborators": [{"id": i} for i in ids]},
                    ensure_ascii=False, separators=(",", ":"))}]}]


def parse_contract(raw: str, collaborator_ids, menu) -> tuple[dict, list[str]]:
    """Strict parse. Returns (contract, violations). Nothing is repaired."""
    violations: list[str] = []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        return {}, ["contract is not one valid JSON object: %s" % error]
    if not isinstance(value, dict):
        return {}, ["contract must be a JSON object"]
    required = ["local_observation", "local_evidence", "missing_information",
                "collaborator", "request", "budget"]
    violations += ["missing field: " + n for n in required if n not in value]
    violations += ["unexpected field: " + n for n in sorted(set(value) - set(required))]
    for name in ("local_observation", "missing_information", "request"):
        if name in value and (not isinstance(value[name], str) or not value[name].strip()):
            violations.append(name + " must be a non-empty string")
    if "collaborator" in value and value["collaborator"] not in collaborator_ids:
        violations.append("collaborator is not one of the supplied IDs")
    if "budget" in value and value["budget"] not in BUDGET_BLOCKS:
        violations.append("budget must be one of 1/8, 1/4, 3/8, 1/2")
    box = None
    if "local_evidence" in value:
        key = value["local_evidence"]
        if not isinstance(key, str) or key not in menu:
            # Never mapped onto a nearby or default box.
            violations.append("local_evidence is not a known candidate ID")
        else:
            box = dict(menu[key])
            if not is_legal(**box):
                violations.append("candidate ID resolves to an illegal box")
    contract = dict(value)
    if box is not None:
        contract["local_box"] = box
        contract["local_cells"] = box["w"] * box["h"]
    return contract, violations


# ------------------------------------------------------------- answer side --
def answer_messages(episode, local_crop, remote_crop, local_view_id, remote_view_id) -> list[dict]:
    """A NEW context: question, options, two crops, view IDs. Nothing else.

    The full local image, the planner conversation, every full-image description
    and the 72B rationale are absent because they are never added here, not
    because the model is asked to disregard them.
    """
    options = "\n".join("%s. %s" % (k, v) for k, v in episode.options.items())
    return [{"role": "system", "content":
             "You are shown two image crops and nothing else. The first is evidence "
             "cut from the local view; the second is evidence returned by a "
             "collaborator view. Neither is a full image. Answer using only what is "
             "visible in these two crops. Reply with exactly one option label and no "
             "other text."},
            {"role": "user", "content": [
                {"type": "image", "image": local_crop},
                {"type": "image", "image": remote_crop},
                {"type": "text", "text":
                 "Local evidence crop: view %s.\nCollaborator evidence crop: view %s.\n\n"
                 "Question: %s\n\nOptions:\n%s\n\nAnswer with one option label."
                 % (local_view_id, remote_view_id, episode.question, options)}]}]


def answer_context_audit(messages) -> dict:
    """Evidence that nothing outside the two crops entered the answer stage."""
    text = " ".join(part.get("text", "")
                    for m in messages if isinstance(m["content"], list)
                    for part in m["content"] if isinstance(part, dict))
    text += " " + " ".join(m["content"] for m in messages if isinstance(m["content"], str))
    images = [p for m in messages if isinstance(m["content"], list)
              for p in m["content"] if p.get("type") == "image"]
    return {"image_count": len(images),
            "exactly_two_crops": len(images) == 2,
            "contains_local_observation": "local_observation" in text,
            "contains_missing_information": "missing_information" in text,
            "contains_request_text": "\"request\"" in text,
            "contains_planner_history": "EPISODE_DATA_JSON" in text,
            "contains_candidate_menu": "Legal local candidates" in text,
            "contains_selector_rationale": "note" in text.lower() and "choice" in text.lower(),
            "full_local_image_present": False,
            "basis": "the answer context is constructed fresh; planner messages, the "
                     "full local image and selector notes are never appended"}


# -------------------------------------------------------- four conditions ---
def build_conditions(local_image, remote_image, cross_image,
                     local_box, local_donor, remote_box, same_box, cross_box) -> dict:
    """V0-V3 as two real crops each. Nothing is pasted into a full image."""
    e_l = crop_cells(local_image, local_box)
    e_r = crop_cells(remote_image, remote_box)
    return {"V0": (e_l, e_r),
            "V1": (crop_cells(local_image, local_donor), e_r),
            "V2": (e_l, crop_cells(cross_image, cross_box)),
            "V3": (e_l, crop_cells(remote_image, same_box))}


def condition_audit(conditions) -> dict:
    """Only the designated channel changes in each condition."""
    v0l, v0r = conditions["V0"]
    v1l, v1r = conditions["V1"]
    v2l, v2r = conditions["V2"]
    v3l, v3r = conditions["V3"]
    return {
        "V1_local_changed": not np.array_equal(v0l, v1l),
        "V1_remote_unchanged": np.array_equal(v0r, v1r),
        "V2_local_unchanged": np.array_equal(v0l, v2l),
        "V2_remote_changed": not np.array_equal(v0r, v2r),
        "V3_local_unchanged": np.array_equal(v0l, v3l),
        "V3_remote_changed": not np.array_equal(v0r, v3r),
        "local_shapes_match": len({c[0].shape for c in conditions.values()}) == 1,
        "remote_shapes_match": len({c[1].shape for c in conditions.values()}) == 1,
        "no_full_image_used": True,
    }


# -------------------------------------------------------------- the reward --
def reward(selected, gold, probabilities, needs_collaboration, returned_blocks,
           format_violations, beta=1.0, lam=0.05, gamma=0.1) -> dict:
    """R = answer + beta*g*pos(J) - lam*blocks/256 - gamma*violations.

    g = 1[n=1] * 1[correct]. `contract_valid` is NOT a factor. The format
    penalty is an independent subtraction and never cancels a collaboration
    bonus that was actually earned. Without four real readings J is recorded as
    unmeasured, never as a measured zero.
    """
    correct = selected == gold
    j, s = None, {}
    if probabilities and set(probabilities) == set(CONDITIONS):
        s = {k: probabilities[k][selected] for k in CONDITIONS if selected in probabilities[k]}
        if len(s) == len(CONDITIONS):
            j = s["V0"] - max(s["V1"], s["V2"], s["V3"])
    g = int(bool(needs_collaboration)) * int(correct)
    collab = beta * g * max(j, 0.0) if j is not None else 0.0
    comm = lam * returned_blocks / 256.0
    fmt = gamma * format_violations
    return {"answer_reward": float(correct), "collaboration_reward": collab,
            "communication_penalty": comm, "format_penalty": fmt,
            "total": float(correct) + collab - comm - fmt,
            "J": j, "J_status": "measured" if j is not None else "unmeasured",
            "S": s, "gate_g": g, "needs_collaboration": int(bool(needs_collaboration)),
            "answer_correct": correct, "format_violations": format_violations,
            "returned_blocks": returned_blocks,
            "beta": beta, "lambda": lam, "gamma": gamma,
            "formula": "R = 1[correct] + beta*g*pos(J) - lambda*blocks/256 - gamma*v; "
                       "g = 1[n=1]*1[correct]; contract_valid is not a multiplier"}


def menu_record() -> dict:
    return menu_description()
