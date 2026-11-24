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

import numpy as np

from .local_boxes import candidate_menu as candidate_menu, donor_boxes as donor_boxes, is_legal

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


# ------------------------------------------------------------ planner side --
def planner_messages(episode, local_image, menu) -> list[dict]:
    """Full local image + question + collaborator IDs + the disclosed menu.

    No options, no gold answer, no necessity label, no remote pixels.
    """
    ids = [v.id for v in episode.collaborators]
    lines = [
        "%s: x=%d y=%d w=%d h=%d (%d cells)" % (k, b["x"], b["y"], b["w"], b["h"], b["w"] * b["h"])
        for k, b in sorted(menu.items())
    ]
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
        + "\n".join(lines)
        + "\n\n"
        "Use the exact candidate ID string. Any other value is invalid and will not "
        "be reinterpreted. Return raw JSON only, no markdown."
    )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": local_image},
                {
                    "type": "text",
                    "text": "EPISODE_DATA_JSON:\n"
                    + json.dumps(
                        {"question": episode.question, "collaborators": [{"id": i} for i in ids]},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ],
        },
    ]


def parse_contract(raw: str, collaborator_ids, menu) -> tuple[dict, list[str]]:
    """Strict parse. Returns (contract, violations). Nothing is repaired."""
    violations: list[str] = []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        return {}, ["contract is not one valid JSON object: %s" % error]
    if not isinstance(value, dict):
        return {}, ["contract must be a JSON object"]
    required = [
        "local_observation",
        "local_evidence",
        "missing_information",
        "collaborator",
        "request",
        "budget",
    ]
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
    return [
        {
            "role": "system",
            "content": "You are shown two image crops and nothing else. The first is evidence "
            "cut from the local view; the second is evidence returned by a "
            "collaborator view. Neither is a full image. Answer using only what is "
            "visible in these two crops. Reply with exactly one option label and no "
            "other text.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": local_crop},
                {"type": "image", "image": remote_crop},
                {
                    "type": "text",
                    "text": "Local evidence crop: view %s.\nCollaborator evidence crop: view %s.\n\n"
                    "Question: %s\n\nOptions:\n%s\n\nAnswer with one option label."
                    % (local_view_id, remote_view_id, episode.question, options),
                },
            ],
        },
    ]
