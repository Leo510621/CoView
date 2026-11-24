"""Legal local-evidence boxes on the 16x16 grid, as a disclosed candidate menu.

A box is legal iff all of

    0 <= x,  0 <= y,  w >= 1,  h >= 1,  x + w <= 16,  y + h <= 16

and at least one of

    x >= w,  16 - x - w >= w,  y >= h,  16 - y - h >= h

The second group is the donor condition: the local-replacement control needs a
same-size, non-overlapping donor in the SAME image, so the box must leave a
full box-width of room to its left or right, or a full box-height above or
below. Size alone is not sufficient - the centred box (4,4,8,8) satisfies
w <= 8 yet has no legal donor, which is why a `w <= 8 or h <= 8` test is wrong.

The whole frame (0,0,16,16) is therefore NOT legal, by construction.

This finite candidate-ID interface is an explicit alternative to coordinate
generation. Legal tuples can also be enumerated in a schema; support and cost
depend on the decoding backend. The menu uses fixed geometry only, not the
question, image, answer, gold label, reward or probability.

Menu rule (fixed, disclosed, deterministic):
  sizes     w, h drawn from SIZE_LADDER = (2, 4, 6, 8, 12, 16)
  positions x, y on a stride of 2
  filter    keep only boxes satisfying every condition above
  select    round-robin over area tiers; alternate a spatial anchor and the
            reflected centre of the preceding selection for that tier
  anchors   quadrant centres and image centre, rotated across area tiers
  order     sort the chosen boxes by (area, y, x) for stable IDs
  coverage  the default 24 entries include two complementary 128-cell halves

Limitation: this is a finite menu, not the full legal set. Ladder, stride and
menu truncation restrict available locations and shapes at each area tier.
Whole-grid coverage does not guarantee that a useful evidence crop is offered.
"""

from __future__ import annotations

GRID = 16
SIZE_LADDER = (2, 4, 6, 8, 12, 16)
POSITION_STRIDE = 2
MENU_LIMIT = 24
SPATIAL_ANCHORS = ((4, 4), (12, 4), (12, 12), (4, 12), (8, 8))


def is_legal(x: int, y: int, w: int, h: int) -> bool:
    """Exactly the constraint set above. No clamping, no sliding, no repair."""
    if any(isinstance(v, bool) or type(v) is not int for v in (x, y, w, h)):
        return False
    if x < 0 or y < 0 or w < 1 or h < 1:
        return False
    if x + w > GRID or y + h > GRID:
        return False
    return (x >= w) or (GRID - x - w >= w) or (y >= h) or (GRID - y - h >= h)


def donor_boxes(x: int, y: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Same-size boxes that do not overlap the given box, farthest first."""
    if not is_legal(x, y, w, h):
        raise ValueError("donor search requires a legal local-evidence box")
    found = []
    for dy in range(0, GRID - h + 1):
        for dx in range(0, GRID - w + 1):
            if dx + w <= x or x + w <= dx or dy + h <= y or y + h <= dy:
                found.append((dx, dy, w, h))
    centre = (x + w / 2.0, y + h / 2.0)
    found.sort(
        key=lambda b: -((b[0] + w / 2.0 - centre[0]) ** 2 + (b[1] + h / 2.0 - centre[1]) ** 2)
    )
    return found


def legal_boxes() -> list[tuple[int, int, int, int]]:
    """Every legal box on the disclosed ladder and stride, stably ordered."""
    found = []
    for h in SIZE_LADDER:
        for w in SIZE_LADDER:
            for y in range(0, GRID - h + 1, POSITION_STRIDE):
                for x in range(0, GRID - w + 1, POSITION_STRIDE):
                    if is_legal(x, y, w, h):
                        found.append((x, y, w, h))
    found.sort(key=lambda b: (b[2] * b[3], b[1], b[0]))
    return found


def candidate_menu(limit: int = MENU_LIMIT) -> dict[str, dict[str, int]]:
    """Balance area and spatial coverage without inspecting task contents."""
    boxes = legal_boxes()
    if not boxes:
        raise ValueError("no legal local-evidence boxes exist")
    tiers: dict[int, list] = {}
    for box in boxes:
        tiers.setdefault(box[2] * box[3], []).append(box)
    areas = sorted(tiers)
    chosen, index = [], 0
    selected_by_area = {area: [] for area in areas}
    while len(chosen) < min(limit, len(boxes)):
        progressed = False
        for area_index, area in enumerate(areas):
            selected = selected_by_area[area]
            remaining = [box for box in tiers[area] if box not in selected]
            if remaining:
                if index % 2 and selected:
                    previous = selected[-1]
                    target = (
                        GRID - previous[0] - previous[2] / 2,
                        GRID - previous[1] - previous[3] / 2,
                    )
                    preferred_shape = previous[2:]
                else:
                    target = SPATIAL_ANCHORS[(area_index + index // 2) % len(SPATIAL_ANCHORS)]
                    preferred_shape = None

                def rank(box):
                    distance = (box[0] + box[2] / 2 - target[0]) ** 2 + (
                        box[1] + box[3] / 2 - target[1]
                    ) ** 2
                    return (
                        distance,
                        preferred_shape is not None and box[2:] != preferred_shape,
                        abs(box[2] - box[3]),
                        box[1],
                        box[0],
                        box[2],
                        box[3],
                    )

                box = min(remaining, key=rank)
                chosen.append(box)
                selected.append(box)
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
        index += 1
    chosen.sort(key=lambda b: (b[2] * b[3], b[1], b[0]))
    return {"L%02d" % i: {"x": b[0], "y": b[1], "w": b[2], "h": b[3]} for i, b in enumerate(chosen)}


def menu_description() -> dict:
    """Machine-readable record of the rule, for the run log."""
    menu = candidate_menu()
    return {
        "scheme": "disclosed_legal_candidate_menu_v2_spatial_pairs",
        "grid": GRID,
        "size_ladder": list(SIZE_LADDER),
        "position_stride": POSITION_STRIDE,
        "spatial_anchors": [list(point) for point in SPATIAL_ANCHORS],
        "selection_rule": "area round-robin; spatial anchor then reflected centre; "
        "nearest centre, matching shape, aspect balance and stable coordinates",
        "menu_size": len(menu),
        "total_legal_on_ladder": len(legal_boxes()),
        "constraints": [
            "0 <= x",
            "0 <= y",
            "w >= 1",
            "h >= 1",
            "x + w <= 16",
            "y + h <= 16",
            "at least one of: x >= w, 16-x-w >= w, y >= h, 16-y-h >= h",
        ],
        "whole_frame_legal": is_legal(0, 0, 16, 16),
        "selection_inputs": "fixed grid geometry only; no question, image, answer, "
        "gold label, reward or probability is consulted",
        "limitation": "finite menu: ladder, stride and truncation restrict location "
        "and shape at each area tier; full spatial coverage does not "
        "guarantee useful evidence",
        "post_hoc_adjustment": "none; an illegal or unknown ID is a format "
        "violation, never silently moved or resized",
    }
