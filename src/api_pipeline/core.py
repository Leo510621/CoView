"""Protocol and image operations. No network, models, or ground-truth access."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .debug import traced

BUDGET_BLOCKS = {"1/8": 32, "1/4": 64, "3/8": 96, "1/2": 128}
REMOTE_SHAPES = {"1/8": (8, 4), "1/4": (8, 8), "3/8": (12, 8), "1/2": (16, 8)}
GEOMETRY_PROFILES = ("legacy_rectangles_v1", "rp_rectangles_v2", "rp_landscape_v3")
CONTRACT_FIELDS = {
    "local_observation",
    "local_evidence",
    "missing_information",
    "collaborator",
    "request",
    "budget",
}
TEXT_CONTRACT_FIELDS = CONTRACT_FIELDS - {"local_evidence"}
REGION_FIELDS = ("x", "y", "w", "h")
GRID = 16
CONDITIONS = ("original", "local", "cross", "same")


def canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class ContractValidationError(ValueError):
    """All independently observable JSON-format offenses in one submitted C."""

    def __init__(self, violations):
        self.violations = tuple(violations)
        if not self.violations or any(type(x) is not str or not x for x in self.violations):
            raise ValueError("contract violations must be nonempty descriptions")
        self.violation_count = len(self.violations)
        super().__init__(
            f"contract has {self.violation_count} format violation(s): "
            + "; ".join(self.violations)
        )


def _contract_violations(value, collaborators=None):
    if not isinstance(value, dict):
        return ["contract must be one JSON object"]
    violations = [
        f"missing required field: {name}" for name in sorted(TEXT_CONTRACT_FIELDS - set(value))
    ]
    violations.extend(f"unexpected field: {name}" for name in sorted(set(value) - CONTRACT_FIELDS))
    if "local_evidence" in value:
        try:
            Rect.from_region(value["local_evidence"])
        except (ValueError, TypeError) as error:
            violations.append("local_evidence is not a legal grid rectangle: " + str(error))
    for name in sorted(TEXT_CONTRACT_FIELDS & set(value)):
        text = value[name]
        if type(text) is not str or not text.strip():
            violations.append(f"{name} must be a nonempty string")
        elif name == "budget" and text not in BUDGET_BLOCKS:
            violations.append("budget must be 1/8, 1/4, 3/8 or 1/2")
        elif name == "collaborator" and collaborators is not None and text not in collaborators:
            violations.append("unknown collaborator")
    return violations


@dataclass(frozen=True)
class Contract:
    local_observation: str
    missing_information: str
    collaborator: str
    request: str
    budget: str
    local_evidence: tuple = ()

    def __post_init__(self):
        value = self.public()
        if self.local_evidence and "local_evidence" not in value:
            value["local_evidence"] = dict(zip(REGION_FIELDS, self.local_evidence))
        violations = _contract_violations(value)
        if violations:
            raise ContractValidationError(violations)

    @classmethod
    @traced("debug_contract", "RP pp.3-4,8: exact five-field contract and budget")
    def parse(cls, raw: str, collaborators: tuple[str, ...]) -> "Contract":
        if type(raw) is not str:
            raise ContractValidationError(["contract must be raw JSON text"])
        duplicates = []

        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    duplicates.append(f"duplicate JSON field: {key}")
                else:
                    result[key] = value
            return result

        def reject_constant(value):
            raise ValueError("nonfinite JSON constant")

        try:
            value = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
        except (ValueError, TypeError) as exc:
            raise ContractValidationError(
                ["contract must be valid finite JSON: " + str(exc)]
            ) from None
        violations = duplicates + _contract_violations(value, collaborators)
        if violations:
            raise ContractValidationError(violations)
        region = value.get("local_evidence")
        return cls(
            **{
                **value,
                "local_evidence": tuple(region[name] for name in REGION_FIELDS)
                if isinstance(region, dict)
                else region,
            }
        )

    def public(self) -> dict:
        """Selector-visible contract, including the policy-drawn local region."""
        result = {key: getattr(self, key) for key in sorted(TEXT_CONTRACT_FIELDS)}
        if self.local_evidence:
            result["local_evidence"] = dict(zip(REGION_FIELDS, self.local_evidence))
        return result

    @property
    def local_rect(self) -> "Rect":
        """The policy's own local evidence rectangle; never selected remotely."""
        if not self.local_evidence:
            raise ValueError("this contract carries no policy-drawn local evidence region")
        return Rect(*self.local_evidence)


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def parse(cls, value: dict) -> "Rect":
        if not isinstance(value, dict) or set(value) != {"x", "y", "w", "h"}:
            raise ValueError("rectangle requires exactly x,y,w,h")
        if any(type(v) is not int for v in value.values()):
            raise ValueError("grid coordinates must be integers")
        rect = cls(**value)
        if (
            min(rect.x, rect.y) < 0
            or min(rect.w, rect.h) < 1
            or rect.x + rect.w > 16
            or rect.y + rect.h > 16
        ):
            raise ValueError("rectangle outside the 16x16 full-image grid")
        return rect

    @classmethod
    def from_region(cls, value) -> "Rect":
        """Accept the policy's own local_evidence object of four grid integers."""
        if not isinstance(value, dict) or set(value) != set(REGION_FIELDS):
            raise ValueError("region requires exactly x,y,w,h")
        if any(isinstance(v, bool) or type(v) is not int for v in value.values()):
            raise ValueError("grid coordinates must be integers")
        return cls.parse(dict(value))

    def public(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @property
    def blocks(self) -> int:
        return self.w * self.h

    def disjoint(self, other: "Rect") -> bool:
        return (
            self.x + self.w <= other.x
            or other.x + other.w <= self.x
            or self.y + self.h <= other.y
            or other.y + other.h <= self.y
        )

    def pixels(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        height, width = shape[:2]
        if width % 16 or height % 16:
            raise ValueError("canonical image dimensions must be divisible by 16")
        return (
            self.x * width // 16,
            self.y * height // 16,
            (self.x + self.w) * width // 16,
            (self.y + self.h) * height // 16,
        )


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, format="PNG")


def crop(image: np.ndarray, rect: Rect) -> np.ndarray:
    x0, y0, x1, y1 = rect.pixels(image.shape)
    return image[y0:y1, x0:x1].copy()


def grid_image(image: np.ndarray) -> np.ndarray:
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for index in range(17):
        draw.line((index * width // 16, 0, index * width // 16, height), fill="#ffff00", width=1)
        draw.line((0, index * height // 16, width, index * height // 16), fill="#ffff00", width=1)
    for index in range(16):
        draw.text(
            (index * width // 16 + 2, 2),
            str(index),
            fill="#ffffff",
            stroke_width=1,
            stroke_fill="#000000",
        )
        draw.text(
            (2, index * height // 16 + 2),
            str(index),
            fill="#ffffff",
            stroke_width=1,
            stroke_fill="#000000",
        )
    return np.asarray(canvas)


def candidate_bank(w: int, h: int) -> dict[str, Rect]:
    """A disclosed finite rectangular action set for evidence selection."""

    def anchors(length):
        end = 16 - length
        return sorted({0, end, end // 2, *range(0, end + 1, 4)})

    rects = [Rect(x, y, w, h) for y in anchors(h) for x in anchors(w)]
    return {f"C{index:02d}": rect for index, rect in enumerate(rects)}


def _geometry_profile(profile: str) -> str:
    if type(profile) is not str or profile not in GEOMETRY_PROFILES:
        raise ValueError("unknown retrieval geometry profile")
    return profile


def _shape_bank(shapes) -> dict[str, Rect]:
    # Keep the historical IDs for the first shape, then append distinct shapes.
    rectangles = []
    for width, height in dict.fromkeys(shapes):
        rectangles.extend(candidate_bank(width, height).values())
    return {f"C{index:02d}": rect for index, rect in enumerate(rectangles)}


def remote_candidates(
    budget: str, geometry_profile: str = "legacy_rectangles_v1"
) -> dict[str, Rect]:
    """Exact-area remote rectangles; only historical v2 offers rotations.

    rp_landscape_v3 fixes one width/height pair per budget. Candidate IDs for
    that orientation retain the historical first-bank ordering.
    """
    profile = _geometry_profile(geometry_profile)
    if type(budget) is not str or budget not in REMOTE_SHAPES:
        raise ValueError("unknown retrieval budget")
    width, height = REMOTE_SHAPES[budget]
    shapes = (
        ((width, height), (height, width)) if profile == "rp_rectangles_v2" else ((width, height),)
    )
    return _shape_bank(shapes)


def local_donor_candidates(target: Rect, limit: int = 24) -> dict[str, Rect]:
    """Same-shape donor rectangles disjoint from the policy's own local region.

    The target is drawn by the small policy at any legal size, so the donor bank
    is derived from that shape instead of a fixed inventory. Placements are
    enumerated on a stride that keeps the labeled candidate sheet small, and the
    bank is ordered farthest-first so a donor is unlikely to touch the target.
    """
    if not isinstance(target, Rect):
        raise ValueError("local donor candidates require the policy's target rectangle")
    stride = max(1, min(target.w, target.h) // 2)
    places = [
        Rect(x, y, target.w, target.h)
        for y in range(0, GRID - target.h + 1, stride)
        for x in range(0, GRID - target.w + 1, stride)
        if Rect(x, y, target.w, target.h).disjoint(target)
    ]
    for edge in (
        Rect(0, 0, target.w, target.h),
        Rect(GRID - target.w, 0, target.w, target.h),
        Rect(0, GRID - target.h, target.w, target.h),
        Rect(GRID - target.w, GRID - target.h, target.w, target.h),
    ):
        if edge.disjoint(target) and edge not in places:
            places.append(edge)
    if not places:
        raise ValueError("the policy's local evidence region leaves no disjoint same-size donor")
    centre = (target.x + target.w / 2, target.y + target.h / 2)
    places.sort(
        key=lambda rect: -(
            (rect.x + rect.w / 2 - centre[0]) ** 2 + (rect.y + rect.h / 2 - centre[1]) ** 2
        )
    )
    return {f"C{index:02d}": rect for index, rect in enumerate(places[:limit])}


def feasible_originals(candidates: Mapping[str, Rect]) -> dict[str, Rect]:
    """Offer only originals with a disjoint donor having the identical shape."""
    return {
        key: rect
        for key, rect in candidates.items()
        if any(
            (other.w, other.h) == (rect.w, rect.h) and rect.disjoint(other)
            for other in candidates.values()
        )
    }


def candidate_sheet(image: np.ndarray, candidates: Mapping[str, Rect]) -> np.ndarray:
    """Labeled clean crops help cheap VLMs select without doing grid arithmetic."""
    columns = min(5, len(candidates))
    rows = (len(candidates) + columns - 1) // columns
    result = Image.new("RGB", (columns * 176, rows * 132), "#202020")
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 19)
    except OSError:
        font = ImageFont.load_default(size=19)
    for index, (identifier, rect) in enumerate(candidates.items()):
        x, y = (index % columns) * 176, (index // columns) * 132
        tile = Image.fromarray(crop(image, rect))
        tile.thumbnail((168, 96), Image.Resampling.LANCZOS)
        result.paste(tile, (x + 4 + (168 - tile.width) // 2, y + 30 + (96 - tile.height) // 2))
        draw.text((x + 5, y + 3), identifier, font=font, fill="white")
    return np.asarray(result)


@traced("debug_region_validation", "RP pp.4,6,8: source geometry and equal blocks")
def validate_plan(
    value: dict, budget: str, *, geometry_profile: str = "legacy_rectangles_v1"
) -> dict[str, Rect]:
    names = {"local_target", "local_donor", "remote", "same_case", "cross_case"}
    if not isinstance(value, dict) or set(value) != names | {"selection_notes"}:
        raise ValueError("region plan has unexpected fields")
    if not isinstance(value["selection_notes"], dict) or set(value["selection_notes"]) != names:
        raise ValueError("each region requires an answer-blind selection note")
    if any(type(note) is not str or not note.strip() for note in value["selection_notes"].values()):
        raise ValueError("region selection notes must be nonempty strings")
    _geometry_profile(geometry_profile)
    rects = {name: Rect.parse(value[name]) for name in names}
    target, donor = rects["local_target"], rects["local_donor"]
    # The local target is the small policy's own contract region at any legal
    # size; only the donor must match its shape and avoid overlapping it.
    if (target.w, target.h) != (donor.w, donor.h) or not target.disjoint(donor):
        raise ValueError(
            "local control requires a disjoint same-shape donor for the policy's region"
        )
    allowed_remote = {
        (rect.w, rect.h) for rect in remote_candidates(budget, geometry_profile).values()
    }
    expected = (rects["remote"].w, rects["remote"].h)
    for name in ("remote", "same_case", "cross_case"):
        if (
            (rects[name].w, rects[name].h) not in allowed_remote
            or (rects[name].w, rects[name].h) != expected
            or rects[name].blocks != BUDGET_BLOCKS[budget]
        ):
            raise ValueError(
                "remote evidence/controls require profile-legal matching shapes and exact budget"
            )
    if not rects["remote"].disjoint(rects["same_case"]):
        raise ValueError("same-case distractor overlaps requested region")
    return rects


@traced("debug_conditions", "RP pp.4,8-9: only the designated image region changes")
def build_conditions(
    local: np.ndarray, remote: np.ndarray, cross: np.ndarray, rects: Mapping[str, Rect]
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    if local.shape != remote.shape or remote.shape != cross.shape:
        raise ValueError("all canonical views must have identical raster dimensions")
    target = rects["local_target"]
    changed_local = local.copy()
    x0, y0, x1, y1 = target.pixels(local.shape)
    changed_local[y0:y1, x0:x1] = crop(local, rects["local_donor"])
    requested = crop(remote, rects["remote"])
    conditions = {
        "original": (local.copy(), requested.copy()),
        "local": (changed_local, requested.copy()),
        "cross": (local.copy(), crop(cross, rects["cross_case"])),
        "same": (local.copy(), crop(remote, rects["same_case"])),
    }
    outside = np.ones(local.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    checks = {
        "local_outside_target_identical": bool(
            np.array_equal(changed_local[outside], local[outside])
        ),
        "local_target_equals_donor": bool(
            np.array_equal(changed_local[y0:y1, x0:x1], crop(local, rects["local_donor"]))
        ),
        "local_control_remote_identical": bool(
            np.array_equal(conditions["original"][1], conditions["local"][1])
        ),
        "remote_controls_local_identical": all(
            np.array_equal(conditions[n][0], local) for n in ("cross", "same")
        ),
        "equal_remote_pixel_shapes": len({conditions[n][1].shape for n in CONDITIONS}) == 1,
        "full_local_blocks": 256,
        "returned_remote_blocks": rects["remote"].blocks,
        "same_case_nonoverlap": rects["remote"].disjoint(rects["same_case"]),
        "local_control_pixels_changed": bool(np.any(changed_local != local)),
        "same_control_pixels_changed": bool(np.any(conditions["same"][1] != requested)),
        "cross_control_pixels_changed": bool(np.any(conditions["cross"][1] != requested)),
    }
    pixel_diagnostics = {
        "local_control_pixels_changed",
        "same_control_pixels_changed",
        "cross_control_pixels_changed",
    }
    if not all(
        v for name, v in checks.items() if type(v) is bool and name not in pixel_diagnostics
    ):
        raise ValueError(f"image intervention check failed: {checks}")
    return conditions, checks
