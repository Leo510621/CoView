"""Project raw collaborator descriptions into bounded public coarse metadata.

The source caption remains untouched on Collaborator. Only explicitly labelled
categorical fields are eligible for the request prompt; scene prose, object
positions, relations and collaboration advice never pass through this module.
The projection takes no question, options, labels, annotations or image pixels.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re


METADATA_PROJECTION_VERSION = "coarse-view-metadata-v1"
UNAVAILABLE_DESCRIPTION = (
    "Coarse view metadata are unavailable. Camera coverage and pose are unknown."
)
_CATEGORIES = {"Vehicles": "vehicles", "Pedestrians": "pedestrians", "Bicycles": "bicycles"}
_QUALITY = {
    "excellent": (5, "Sharp, clean, balanced colors, no artifacts"),
    "good": (4, "Mostly clear, minor noise or distortion"),
    "fair": (3, "Some blur, noticeable noise, slight color issues"),
    "poor": (2, "Blurry, noisy, color and brightness problems"),
}
_FIELDS = re.compile(r"(Visible object category|Image quality|Image usability):\s*")
_MISSING = {"未提供", "not provided", "unavailable", "unknown", "n/a"}


@dataclass(frozen=True)
class PublicViewMetadata:
    description: str
    projection_type: str
    categories: tuple[str, ...] = ()
    image_quality: int | None = None
    image_usability: int | None = None


def _unavailable(kind):
    return PublicViewMetadata(UNAVAILABLE_DESCRIPTION, kind)


def _categories(raw):
    if raw in _CATEGORIES:
        values = [raw]
    else:
        # Parse the historical Python-style choices container as data only.
        # Inspect the AST to reject duplicate dictionary keys before conversion.
        if len(raw) > 256:
            raise ValueError("category field exceeds its bounded grammar")
        value = ast.parse(raw, mode="eval").body
        if (
            not isinstance(value, ast.Dict)
            or len(value.keys) != 1
            or not isinstance(value.keys[0], ast.Constant)
            or value.keys[0].value != "choices"
            or not isinstance(value.values[0], ast.List)
        ):
            raise ValueError("category field requires one explicit choices list")
        items = value.values[0].elts
        if not 1 <= len(items) <= len(_CATEGORIES) or any(
            not isinstance(item, ast.Constant) or type(item.value) is not str for item in items
        ):
            raise ValueError("category choices must be bounded strings")
        values = [item.value for item in items]
    if len(set(values)) != len(values) or any(value not in _CATEGORIES for value in values):
        raise ValueError("unrecognized or duplicate broad category")
    # Fixed taxonomy order prevents presentation quirks becoming a side channel.
    return tuple(public for name, public in _CATEGORIES.items() if name in values)


def _quality(raw):
    match = re.fullmatch(
        r"(Excellent|Good|Fair|Poor)\s*\(([1-5])/5\)(?:\s*-\s*(.+))?", raw, re.IGNORECASE
    )
    if match is None:
        raise ValueError("quality must be an explicit enumerated rating")
    name = match[1].lower()
    rating, known_explanation = _QUALITY[name]
    if int(match[2]) != rating or (match[3] is not None and match[3] != known_explanation):
        raise ValueError("quality rating or explanation differs from the bounded vocabulary")
    return name, rating


def _usability(raw):
    match = re.fullmatch(r"([01])(?:\s*\((Available|Unavailable)\))?", raw, re.IGNORECASE)
    if match is None:
        raise ValueError("usability must be an explicit binary rating")
    value = int(match[1])
    if match[2] is not None and match[2].lower() != ("available" if value else "unavailable"):
        raise ValueError("usability word and rating disagree")
    return value


def project_view_metadata(raw_description: str) -> PublicViewMetadata:
    """Return fresh enum-only text, or a truthful unavailable-metadata template.

    The entire input must consist of recognized labelled fields. Unknown fields,
    duplicates, prefixes, trailing facts and unrecognized categorical values
    invalidate the whole structured record rather than passing through fragments.
    This does not certify that an accepted source rating is factually accurate.
    """
    if type(raw_description) is not str:
        raise TypeError("collaborator description must be text")
    text = raw_description.strip()
    if not text or text.casefold() in _MISSING:
        return _unavailable("unavailable")
    matches = list(_FIELDS.finditer(text)) if len(text) <= 2048 else []
    if not matches:
        return _unavailable("free_caption_withheld")
    if matches[0].start() != 0 or len(matches) > 3:
        return _unavailable("invalid_structured_withheld")
    fields = {}
    for index, match in enumerate(matches):
        name = match[1]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[match.end() : end].rstrip(". \t\r\n")
        if name in fields or not value:
            return _unavailable("invalid_structured_withheld")
        fields[name] = value
    try:
        categories = (
            _categories(fields["Visible object category"])
            if "Visible object category" in fields
            else ()
        )
        quality = _quality(fields["Image quality"]) if "Image quality" in fields else None
        usability = _usability(fields["Image usability"]) if "Image usability" in fields else None
    except (ValueError, SyntaxError, TypeError):
        return _unavailable("invalid_structured_withheld")
    parts = []
    if categories:
        parts.append("Broad visible categories: " + ", ".join(categories) + ".")
    if quality is not None:
        parts.append(f"Image quality: {quality[0]} ({quality[1]}/5).")
    if usability is not None:
        parts.append(
            f"Image usability: {'available' if usability else 'unavailable'} ({usability})."
        )
    parts.append("Camera coverage and pose metadata are unavailable.")
    return PublicViewMetadata(
        " ".join(parts),
        "structured",
        categories,
        quality[1] if quality is not None else None,
        usability,
    )


def coarse_view_description(raw_description: str) -> str:
    return project_view_metadata(raw_description).description
