"""Connected equal-tile evidence with a genuine local-only NONE/0 branch.

Sixteen nonoverlapping 4x4-cell tiles partition the 16x16 source grid. One
selection chooses a connected set of at most eight tiles, with a disjoint
translated copy of the whole shape. Positions are never shifted or repaired.
If a complete JSON action lists more than eight tiles, only its first eight
entries are used, in their original order, and that retained shape is validated.
Only native selected pixels, merged in their original spatial arrangement,
enter the fresh answer conversation. Unselected positions remain blank.
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evidence import FRAME_HEIGHT, FRAME_WIDTH
from .newflow import BUDGET_BLOCKS, crop_cells

FIELDS = ("local_observation", "local_evidence", "missing_information",
          "collaborator", "request", "budget")
PROTOCOL_VERSION = "tiles_v6_merged_local_tagged_answer"
GRID = 16
TILES_PER_SIDE = 4
TILE_EDGE = GRID // TILES_PER_SIDE
TILE_CELLS = TILE_EDGE ** 2
MAX_LOCAL_CELLS = 128
MAX_LOCAL_TILES = MAX_LOCAL_CELLS // TILE_CELLS
PLANNER_INPUT_LAYOUT = "equal_tile_sheet_only"
PROMPT_POLICY_VERSION = "coview-evidence-prompts-v14-planner-view-descriptions"

# Text demonstrations describe hypothetical non-traffic scenes, never live pixels.
PLANNER_EXAMPLES = [
    {
        "case": "collaboration_needed_multiple_local_regions",
        "question": "Do the containers beside the shelf and on the workbench have the same handle shape?",
        "output": {
            "local_observation": "T06: the shelf hides one container's handle. T07: the workbench container has a rectangular handle.",
            "local_evidence": ["T06", "T07"],
            "missing_information": "The shelf obscures the first handle's outline, preventing a shape comparison.",
            "collaborator": "UAV1",
            "request": "Show the full handle of the container beside the shelf, including the shelf upright for identification.",
            "budget": "1/4",
        },
    },
    {
        "case": "local_evidence_sufficient_single_region",
        "question": "Is the cabinet door open or closed?",
        "output": {
            "local_observation": "T06: the entire cabinet door sits flush in its frame, with both edges visible and no opening.",
            "local_evidence": ["T06"],
            "missing_information": "None",
            "collaborator": "NONE",
            "request": "NONE",
            "budget": "0",
        },
    },
]


def overlap(a: dict, b: dict) -> bool:
    return (a["x"] < b["x"] + b["w"] and b["x"] < a["x"] + a["w"]
            and a["y"] < b["y"] + b["h"] and b["y"] < a["y"] + a["h"])


def candidate_menu() -> dict[str, dict[str, int]]:
    """Fixed equal tiles, row-major; geometry uses no scene, question or label."""
    return {f"T{index + 1:02d}": {"x": index % TILES_PER_SIDE * TILE_EDGE,
            "y": index // TILES_PER_SIDE * TILE_EDGE, "w": TILE_EDGE, "h": TILE_EDGE}
            for index in range(TILES_PER_SIDE ** 2)}


def _validate_menu(menu):
    if menu != candidate_menu():
        raise ValueError("tiles_v3 requires exactly the fixed T01-T16 equal-tile menu")


def _connected(indices) -> bool:
    remaining = set(indices)
    if not remaining:
        return False
    frontier = [remaining.pop()]
    while frontier:
        index = frontier.pop()
        neighbours = {other for other in remaining
            if abs(index % TILES_PER_SIDE - other % TILES_PER_SIDE)
             + abs(index // TILES_PER_SIDE - other // TILES_PER_SIDE) == 1}
        remaining.difference_update(neighbours)
        frontier.extend(neighbours)
    return not remaining


@lru_cache(maxsize=None)
def _translation_offsets(indices) -> tuple[tuple[int, int], ...]:
    """All tile-aligned translations, preserving every relative tile position."""
    points = tuple((index % TILES_PER_SIDE, index // TILES_PER_SIDE) for index in indices)
    occupied = set(points)
    if not points:
        return ()
    offsets = []
    for dy in range(-min(y for x, y in points), TILES_PER_SIDE - max(y for x, y in points)):
        for dx in range(-min(x for x, y in points), TILES_PER_SIDE - max(x for x, y in points)):
            translated = {(x + dx, y + dy) for x, y in points}
            if occupied.isdisjoint(translated):
                offsets.append((dx * TILE_EDGE, dy * TILE_EDGE))
    return tuple(offsets)


@lru_cache(maxsize=1)
def _allowed_local_id_sequences() -> tuple[tuple[str, ...], ...]:
    ids = tuple(candidate_menu())
    return tuple(tuple(ids[i] for i in selected)
                 for count in range(1, MAX_LOCAL_TILES + 1)
                 for selected in combinations(range(len(ids)), count)
                 if _connected(selected) and _translation_offsets(selected))


def allowed_local_id_sequences(menu=None) -> tuple[tuple[str, ...], ...]:
    """Complete finite grammar support: canonical connected, donor-feasible sets.

    Every legal nonrectangular shape is included. The support depends exclusively
    on the disclosed grid geometry, never on answers, labels or reward values.
    """
    if menu is not None:
        _validate_menu(menu)
    return _allowed_local_id_sequences()


def local_donor_translations(local_ids, menu=None) -> dict[str, dict]:
    """Enumerate whole-shape donor candidates; no independently placed tiles."""
    menu = candidate_menu() if menu is None else menu
    _validate_menu(menu)
    ids = tuple(local_ids)
    if (not ids or any(not isinstance(key, str) or key not in menu for key in ids)
            or ids != tuple(sorted(set(ids))) or len(ids) > MAX_LOCAL_TILES):
        return {}
    indices = tuple(int(key[1:]) - 1 for key in ids)
    if not _connected(indices):
        return {}
    return {f"D{index:02d}": {"offset_cells": [dx, dy],
            "assignment": {key: {**menu[key], "x": menu[key]["x"] + dx,
                                  "y": menu[key]["y"] + dy} for key in ids}}
            for index, (dx, dy) in enumerate(_translation_offsets(indices))}


def menu_description() -> dict:
    return {"scheme": PROTOCOL_VERSION, "grid": GRID,
            "source_frame": "established %dx%d aspect-preserving letterbox of the whole source; "
                            "selected crops are never resized" % (FRAME_WIDTH, FRAME_HEIGHT),
            "tiles_per_side": TILES_PER_SIDE, "tile_edge_cells": TILE_EDGE,
            "tile_cells": TILE_CELLS, "menu_size": TILES_PER_SIDE ** 2,
            "maximum_local_tiles": MAX_LOCAL_TILES, "maximum_local_cells": MAX_LOCAL_CELLS,
            "allowed_local_set_count": len(allowed_local_id_sequences()),
            "connectivity": "one 4-neighbour edge-connected set",
            "donor_geometry": "disjoint translation of the entire selected shape; tile-aligned",
            "selection_inputs": "fixed grid geometry only; no image, question, answer, gold or reward",
            "canonical_order": "ascending tile IDs",
            "post_hoc_adjustment": "keep first eight local_evidence entries only; no reordering or geometry repair",
            "remote_budget_cells": list(BUDGET_BLOCKS.values()),
            "remote_budget_independent_of_local_area": True}


def planner_schema(collaborator_ids, menu) -> dict:
    """Hard-eight generation grammar with connected, donor-feasible array enum.

    The parser's first-eight fallback does not enlarge generation support.
    """
    prose = {"type": "string", "minLength": 1}
    return {"type": "object", "additionalProperties": False, "required": list(FIELDS),
            "properties": {
                "local_observation": dict(prose),
                "local_evidence": {"type": "array", "minItems": 1, "maxItems": MAX_LOCAL_TILES,
                                   "uniqueItems": True,
                                   "items": {"type": "string", "enum": sorted(menu)},
                                   "enum": [list(ids) for ids in allowed_local_id_sequences(menu)]},
                "missing_information": dict(prose),
                "collaborator": {"type": "string", "enum": list(collaborator_ids) + ["NONE"]},
                "request": dict(prose),
                "budget": {"type": "string", "enum": list(BUDGET_BLOCKS) + ["0"]}}}


def candidate_contact_sheet(local_image, menu) -> tuple[Image.Image, dict]:
    """Preview actual menu crops; ID labels and letterboxing never touch evidence.

    The full source and committed answer crops are not modified. Resizing here
    is solely for the planner's candidate preview, preserving the aspect ratio.
    """
    source = np.asarray(local_image.convert("RGB") if isinstance(local_image, Image.Image)
                        else local_image)
    columns, preview_edge, padding, heading = 4, 192, 8, 28
    tile_width = preview_edge + 2 * padding
    tile_height = preview_edge + 2 * padding + heading
    rows = (len(menu) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    font = ImageFont.load_default()
    tiles = []
    for index, (candidate_id, box) in enumerate(sorted(menu.items())):
        crop = Image.fromarray(crop_cells(source, box))
        scale = min(preview_edge / crop.width, preview_edge / crop.height)
        size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
        preview = crop.resize(size, Image.Resampling.LANCZOS)
        tile_x = (index % columns) * tile_width
        tile_y = (index // columns) * tile_height
        label = Image.new("RGB", (tile_width // 2, heading // 2), "white")
        ImageDraw.Draw(label).text((padding // 2, 0), candidate_id, fill="black", font=font)
        sheet.paste(label.resize((tile_width, heading), Image.Resampling.NEAREST), (tile_x, tile_y))
        left = tile_x + padding + (preview_edge - size[0]) // 2
        top = tile_y + heading + padding + (preview_edge - size[1]) // 2
        sheet.paste(preview, (left, top))
        tiles.append({"candidate_id": candidate_id, "source_box_cells": dict(box),
                      "clean_crop_size": list(crop.size), "preview_size": list(size),
                      "preview_box_pixels": [left, top, left + size[0], top + size[1]],
                      "label_box_pixels": [tile_x, tile_y, tile_x + tile_width, tile_y + heading]})
    return sheet, {"layout": PLANNER_INPUT_LAYOUT, "candidate_count": len(tiles),
                   "sheet_size": list(sheet.size), "columns": columns, "rows": rows,
                   "preview_only": True, "preview_aspect_ratio_preserved": True,
                   "labels_outside_source_pixels": True, "tiles": tiles}


def planner_messages(episode, local_image, menu, *, candidate_sheet=None,
                     local_view_id=None) -> list[dict]:
    """One labelled tile image, supplied view descriptions and two JSON examples."""
    if candidate_sheet is None:
        candidate_sheet, _ = candidate_contact_sheet(local_image, menu)
    if local_view_id is None:
        from .view_identity import local_view_id as resolve_identity
        local_view_id = resolve_identity(episode)
    examples = "\n\n".join(
        "Example %d — %s\nQuestion: %s\nOutput: %s" %
        (i + 1, "collaboration" if i == 0 else "local only", ex["question"],
         json.dumps(ex["output"], ensure_ascii=True, separators=(",", ":")))
        for i, ex in enumerate(PLANNER_EXAMPLES))
    system = (
        "You are an expert in visual reasoning and multi-UAV collaboration.\n"
        "Select evidence relevant to the question, identify what information is "
        "missing, and decide whether another view is needed.\n"
        "Use local_view_id to identify your image.\n"
        "Use the supplied collaborator descriptions to choose a complementary view.\n"
        "The image contains a 4x4 grid of tiles labelled T01–T16 in reading order. "
        "Choose 1–8 tiles forming one edge-connected region, with room for a "
        "nonoverlapping same-shape translation elsewhere in the grid. "
        "If more than eight tiles are output, only the first eight are used in their original order. "
        "The answer stage receives one image merging your selected local tiles in their original "
        "positions, with unselected positions blank, and any requested remote crop.\n\n"
        "Return compact JSON with these fields in order; write descriptions in English:\n"
        "local_observation: question-relevant facts visible in the selected tiles.\n"
        "local_evidence: selected tile IDs in ascending order.\n"
        "missing_information: the unresolved fact and why the selected evidence cannot establish it; "
        "use None when sufficient.\n"
        "collaborator: an available view ID, or NONE when local evidence suffices.\n"
        "request: visual evidence to retrieve, specifying the target, missing detail "
        "and identifying landmark; use NONE for local-only answering.\n"
        "budget: remote image fraction, chosen from 1/8, 1/4, 3/8 or 1/2; use 0 for NONE. "
        "Local selection size is independent of this fraction.\n"
        "If the local pixels suffice, set missing_information=\"None\", collaborator=\"NONE\", "
        "request=\"NONE\" and budget=\"0\"; otherwise describe the missing evidence and "
        "request it from an available other view.\n\n"
        "Illustrative format examples:\n" + examples)
    return [{"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image", "image": candidate_sheet},
                {"type": "text", "text": "CURRENT_EPISODE_DATA_JSON:\n" + json.dumps(
                    {"question": episode.question,
                     "local_view_id": local_view_id,
                     "collaborators": [{"id": view.id, "description": view.description}
                                       for view in episode.collaborators]},
                    ensure_ascii=False, separators=(",", ":"))}]}]


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON field: " + key)
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("non-JSON numeric constant: " + value)


def parse_contract(raw: str, collaborator_ids, menu) -> tuple[dict, list[str]]:
    """Decode the full JSON, retain at most eight entries, then validate them.

    Retained IDs are never sorted, deduplicated or replaced. Private metadata
    preserves the raw list; public fields describe the effective action. The
    caller must retain the original raw text for sampled-token logprobs.
    """
    _validate_menu(menu)
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (TypeError, ValueError) as error:
        return {}, ["contract is not one valid JSON object: %s" % error]
    if not isinstance(value, dict):
        return {}, ["contract must be a JSON object"]
    errors = ["missing field: " + name for name in FIELDS if name not in value]
    errors += ["unexpected field: " + name for name in sorted(set(value) - set(FIELDS))]
    for name in ("local_observation", "missing_information", "collaborator", "request", "budget"):
        if name in value and (not isinstance(value[name], str) or not value[name].strip()):
            errors.append(name + " must be a non-empty string")
    no_collaboration = value.get("collaborator") == "NONE"
    if no_collaboration:
        if value.get("budget") != "0" or value.get("request") != "NONE":
            errors.append("NONE requires budget string 0 and request NONE")
    else:
        if value.get("collaborator") not in list(collaborator_ids):
            errors.append("collaborator is not one of the supplied IDs or NONE")
        if not isinstance(value.get("budget"), str) or value["budget"] not in BUDGET_BLOCKS:
            errors.append("collaboration budget must be 1/8, 1/4, 3/8 or 1/2")
        request = value.get("request")
        if isinstance(request, str) and "".join(request.split()).casefold() == "none":
            errors.append("collaboration requires a visual-evidence request")
    parsed = dict(value)
    local_ids = value.get("local_evidence")
    if isinstance(local_ids, list):
        raw_local_ids = list(local_ids)
        local_ids = raw_local_ids[:MAX_LOCAL_TILES]
        parsed["local_evidence"] = list(local_ids)
        parsed["raw_local_evidence"] = raw_local_ids
        parsed["effective_local_evidence"] = list(local_ids)
        parsed["local_evidence_truncation"] = {
            "policy": "first_eight_in_original_order",
            "limit": MAX_LOCAL_TILES,
            "applied": len(raw_local_ids) > MAX_LOCAL_TILES,
            "raw_count": len(raw_local_ids),
            "effective_count": len(local_ids),
            "dropped_count": max(0, len(raw_local_ids) - MAX_LOCAL_TILES),
            "dropped_ids": raw_local_ids[MAX_LOCAL_TILES:],
        }
    boxes = []
    if not isinstance(local_ids, list) or not local_ids:
        errors.append("local_evidence must be a nonempty array of candidate IDs")
    elif any(not isinstance(key, str) or key not in menu for key in local_ids):
        errors.append("local_evidence contains an unknown or non-string candidate ID")
    elif len(set(local_ids)) != len(local_ids):
        errors.append("local_evidence IDs must be unique")
    else:
        boxes = [dict(menu[key]) for key in local_ids]
        if local_ids != sorted(local_ids):
            errors.append("local_evidence IDs must be in ascending canonical order")
        if not _connected(tuple(int(key[1:]) - 1 for key in local_ids)):
            errors.append("selected local tiles must form one edge-connected shape")
        if any(overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:]):
            errors.append("selected local regions must not overlap")
        if sum(box["w"] * box["h"] for box in boxes) > MAX_LOCAL_CELLS:
            errors.append("selected local regions exceed 128 total cells")
    parsed["no_collaboration"] = no_collaboration
    if boxes:
        parsed["local_ids"] = list(local_ids)
        parsed["local_boxes"] = boxes
        parsed["local_cells"] = sum(b["w"] * b["h"] for b in boxes)
    if not errors:
        translations = local_donor_translations(local_ids, menu)
        if not translations:
            errors.append("no disjoint translated copy of the entire local tile shape exists")
        else:
            parsed["protocol_version"] = PROTOCOL_VERSION
            parsed["local_donor_translations"] = translations
            parsed["donor_assignment_witness"] = next(iter(translations.values()))["assignment"]
    return parsed, errors


def public_contract(parsed: dict) -> dict:
    """The effective six-field action, excluding private provenance metadata."""
    return {name: parsed[name] for name in FIELDS}


ANSWER_FORMAT_SHOT = (
    "Format example (unrelated to your evidence):\n"
    "Question: Is the cabinet door open? A. Yes B. No\n"
    "<think>The door sits flush in its frame, with no visible opening.</think>"
    "<answer>B</answer>")


def compose_local_evidence(local_crops, local_boxes=None) -> Image.Image:
    """Merge selected pixels in one clean bounding frame without reading a source image.

    Crop order follows the matching boxes. Each crop keeps its native size and
    pixels; no label, gap or interpolation is introduced. Black pixels mark
    unselected positions inside a nonrectangular shape. A single crop may omit
    geometry; multiple crops require it so their adjacency is never guessed.
    """
    if not local_crops:
        raise ValueError("at least one selected local crop is required")
    if len(local_crops) > MAX_LOCAL_TILES:
        raise ValueError("local composite exceeds the eight-tile limit")
    pixels = []
    for crop in local_crops:
        array = np.asarray(crop.convert("RGB") if isinstance(crop, Image.Image) else crop)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("local evidence crops must contain uint8 RGB pixels")
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError("local evidence crops must have nonzero dimensions")
        if pixels and array.shape != pixels[0].shape:
            raise ValueError("equal local tiles must have identical native crop dimensions")
        pixels.append(array)
    if local_boxes is None:
        if len(pixels) != 1:
            raise ValueError("multiple local crops require their original tile geometry")
        return Image.fromarray(pixels[0].copy())
    if len(local_boxes) != len(pixels):
        raise ValueError("local tile geometry count differs from supplied crops")
    points = []
    for box in local_boxes:
        if any(not isinstance(box.get(key), int) or isinstance(box.get(key), bool)
               for key in ("x", "y", "w", "h")):
            raise ValueError("local tile geometry requires integer x, y, w and h")
        x, y, w, h = (box[key] for key in ("x", "y", "w", "h"))
        if (w != TILE_EDGE or h != TILE_EDGE or x % TILE_EDGE or y % TILE_EDGE
                or x < 0 or y < 0 or x + w > GRID or y + h > GRID):
            raise ValueError("local boxes must be aligned equal tiles inside the source grid")
        points.append((x // TILE_EDGE, y // TILE_EDGE))
    if len(set(points)) != len(points):
        raise ValueError("local tiles must not overlap")
    indices = tuple(y * TILES_PER_SIDE + x for x, y in points)
    if not _connected(indices):
        raise ValueError("local tiles must form one edge-connected shape")
    left, top = min(x for x, y in points), min(y for x, y in points)
    columns = max(x for x, y in points) - left + 1
    rows = max(y for x, y in points) - top + 1
    tile_height, tile_width = pixels[0].shape[:2]
    merged = np.zeros((rows * tile_height, columns * tile_width, 3), dtype=np.uint8)
    for (x, y), array in zip(points, pixels):
        px, py = (x - left) * tile_width, (y - top) * tile_height
        merged[py:py + tile_height, px:px + tile_width] = array
    return Image.fromarray(merged)


def _evidence_content(episode, local_crops, remote_crop, local_view_id, remote_view_id,
                      *, local_boxes=None):
    """The shared evidence block: identical pixels and text for answer and score."""
    merged = compose_local_evidence(local_crops, local_boxes)
    content = [{"type": "image", "image": merged}]
    descriptions = ["Image 1: merged local evidence, view %s. "
                    "Selected tiles retain their original spatial arrangement; "
                    "blank unselected positions contain no evidence." % local_view_id]
    if remote_crop is not None:
        content.append({"type": "image", "image": remote_crop})
        descriptions.append("Image 2: collaborator evidence crop, view %s." % remote_view_id)
    options = "\n".join("%s. %s" % (key, text) for key, text in episode.options.items())
    return content, "\n".join(descriptions), options


def answer_messages(episode, local_crops, remote_crop, local_view_id, remote_view_id,
                    *, local_boxes=None) -> list[dict]:
    """Fresh evidence-only context, identical text across replacement conditions."""
    content, descriptions, options = _evidence_content(
        episode, local_crops, remote_crop, local_view_id, remote_view_id, local_boxes=local_boxes)
    content = list(content)
    content.append({"type": "text", "text": descriptions +
                    "\n\nQuestion: %s\n\nOptions:\n%s" % (episode.question, options)})
    return [{"role": "system", "content":
             "You are an expert in visual reasoning and multi-UAV collaboration.\n"
             "Use only the supplied evidence crops to answer the question.\n"
             "In <think>, briefly summarize the relevant visible evidence in one or two sentences.\n"
             "In <answer>, return exactly one of the provided option labels.\n"
             "Return only these two elements, in this order:\n"
             "<think>...</think>\n<answer>...</answer>\n\n" + ANSWER_FORMAT_SHOT},
            {"role": "user", "content": content}]


def score_messages(episode, local_crops, remote_crop, local_view_id, remote_view_id,
                   *, local_boxes=None) -> list[dict]:
    """Compatibility alias: there is exactly one evidence-answer prompt."""
    return answer_messages(episode, local_crops, remote_crop, local_view_id, remote_view_id,
                           local_boxes=local_boxes)
