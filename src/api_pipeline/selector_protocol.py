"""Small, finite selector replies and illustrative answer-blind demonstrations."""

from __future__ import annotations

import json
import math


SELECTOR_PROMPT_VERSION = "selector-prompts-v4-request-only-similar-donor"

# ---------------------------------------------------------------- active ---
# No status field in either active role. Uncertainty is stated in `think` and
# is logged, never parsed into an acceptance gate.
_PHRASE = {"type": "string", "minLength": 1}

ORIGINAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"think": dict(_PHRASE), "subject": dict(_PHRASE), "choice": {"type": "string"}},
    "required": ["think", "subject", "choice"],
}

_FEATURES = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"subject": dict(_PHRASE), "color": dict(_PHRASE), "texture": dict(_PHRASE)},
    "required": ["subject", "color", "texture"],
}

DONOR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "think": dict(_PHRASE),
        "reference": _FEATURES,
        "replacement": _FEATURES,
        "choice": {"type": "string"},
    },
    "required": ["think", "reference", "replacement", "choice"],
}

# JSON-only output examples. Illustrative IDs are deliberately unlike any real
# offered ID; the actual choice is still enforced by the candidate enum.
ORIGINAL_EXAMPLE = (
    "JSON output example (illustrative values):\n"
    '{"think":"The crop shows the requested bin\'s complete lid and its identifying '
    'fence corner.","subject":"The blue bin beside the gray fence","choice":"EXAMPLE_C01"}'
)

DONOR_EXAMPLE = (
    "JSON output example (illustrative values):\n"
    '{"think":"The candidate matches the blue plastic surface and gray surroundings '
    'while excluding the requested bin\'s lid.","reference":{"subject":"Bin with visible '
    'domed lid beside a fence","color":"Blue bin; gray fence","texture":"Smooth plastic '
    'with light scuffs"},"replacement":{"subject":"Another bin body with its lid outside '
    'the crop","color":"Blue bin; gray pavement","texture":"Smooth plastic with light '
    'scuffs"},"choice":"EXAMPLE_D01"}'
)


def original_schema(candidates):
    schema = {
        **ORIGINAL_SCHEMA,
        "properties": {
            **ORIGINAL_SCHEMA["properties"],
            "choice": {"type": "string", "enum": list(candidates)},
        },
    }
    return schema


def donor_schema(candidates):
    schema = {
        **DONOR_SCHEMA,
        "properties": {
            **DONOR_SCHEMA["properties"],
            "choice": {"type": "string", "enum": list(candidates)},
        },
    }
    return schema


# -------------------------------------------------------------- historical --
# Retained so archived runs stay readable AND so the legacy single-region
# selector path (api_pipeline.prompts.region_prompt -> run.py) keeps working
# unchanged. The active multi-region path constructs none of these.
OUTPUT_INSTRUCTIONS = """Return {"choice":"<offered ID>","status":"<status>"}.
Remote status: FULL = all requested evidence visible; PARTIAL = some visible;
UNVERIFIED = evidence or correspondence unclear. Choose the best available crop.
Donor status: EXCLUDED = the relevant original evidence appears absent;
UNCERTAIN = exclusion is unclear. Use the candidate's own pixels to decide.
"""

FEW_SHOT_DEMONSTRATIONS = """Text examples:
1. Remote evidence
Request: Show the cart beside the fountain and its side marking.
Candidates: EX_R1 shows the matching cart, fountain and readable side panel;
EX_R2 shows fountain paving only.
Output: {"choice":"EX_R1","status":"FULL"}

2. Replacement and review
Reference: the cart's readable side panel.
Same-image, same-size, disjoint candidates: EX_D1 shows paving without the cart;
EX_D2 shows a reflection of the readable panel.
Selection: {"choice":"EX_D1","status":"EXCLUDED"}
Independent review of EX_D1:
{"role_consistency":"consistent","reason_code":"no_visible_conflict"}
"""

REMOTE_STATUSES = ("FULL", "PARTIAL", "UNVERIFIED")
DONOR_STATUSES = ("EXCLUDED", "UNCERTAIN")
REVIEW_STATUSES = ("consistent", "contradiction", "uncertain")
REVIEW_REASONS_BY_STATUS = {
    "consistent": ("no_visible_conflict",),
    "contradiction": ("retains_target_evidence", "wrong_source_or_geometry"),
    "uncertain": ("ambiguous_evidence", "insufficient_visual_detail"),
}
REVIEW_REASONS = tuple(code for codes in REVIEW_REASONS_BY_STATUS.values() for code in codes)
REVIEW_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "role_consistency": {"type": "string", "enum": list(REVIEW_STATUSES)},
        "reason_code": {"type": "string", "enum": list(REVIEW_REASONS)},
    },
    "required": ["role_consistency", "reason_code"],
}


class SelectorResponseError(ValueError):
    """Malformed or unfinished provider output; eligible for bounded retry."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def choice_schema(candidates, role):
    """Active roles only: `remote` is the original selection, else a donor."""
    return original_schema(candidates) if role == "remote" else donor_schema(candidates)


def legacy_choice_schema(candidates, role):
    """The historical {choice,status} contract used by the single-region path.

    Kept separate so the new multi-region roles cannot emit or require a
    status, and so the legacy path is not silently migrated.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "choice": {"type": "string", "enum": list(candidates)},
            "status": {
                "type": "string",
                "enum": list(REMOTE_STATUSES if role == "remote" else DONOR_STATUSES),
            },
        },
        "required": ["choice", "status"],
    }


def legacy_parse_choice(response, candidates, role):
    return validate_selector_response(response, legacy_choice_schema(candidates, role))


def strict_json_object(text):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise SelectorResponseError("duplicate_json_field")
            value[key] = item
        return value

    def finite(number):
        value = float(number)
        if not math.isfinite(value):
            raise SelectorResponseError("nonfinite_json")
        return value

    def reject_constant(unused):
        raise SelectorResponseError("nonfinite_json")

    try:
        if type(text) is not str:
            raise SelectorResponseError("non_text_completion")
        value = json.loads(
            text, object_pairs_hook=unique, parse_float=finite, parse_constant=reject_constant
        )
    except (ValueError, TypeError) as error:
        if isinstance(error, SelectorResponseError):
            raise
        raise SelectorResponseError("invalid_json") from None
    if type(value) is not dict:
        raise SelectorResponseError("non_object_json")
    return value


def message_text(response):
    choices = response.get("choices") if type(response) is dict else None
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        raise SelectorResponseError("invalid_completion_choices")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise SelectorResponseError(
            "completion_length"
            if choice.get("finish_reason") == "length"
            else "unfinished_completion"
        )
    message = choice.get("message")
    if type(message) is not dict or message.get("role", "assistant") != "assistant":
        raise SelectorResponseError("invalid_assistant_message")
    value = message.get("content")
    if type(value) is not str or not value.strip():
        raise SelectorResponseError("empty_completion")
    return value


def validate_schema(value, schema):
    """Validate the bounded object/enum schemas used by our selector payloads."""
    kind = schema.get("type")
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "boolean": bool,
        "null": type(None),
    }
    if kind in types and type(value) is not types[kind]:
        raise SelectorResponseError("response_schema_type")
    if kind == "number" and (type(value) not in (int, float) or not math.isfinite(value)):
        raise SelectorResponseError("response_schema_type")
    if "enum" in schema and value not in schema["enum"]:
        raise SelectorResponseError("response_schema_enum")
    if "const" in schema and value != schema["const"]:
        raise SelectorResponseError("response_schema_const")
    if type(value) is dict:
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])) <= set(value):
            raise SelectorResponseError("response_schema_required")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise SelectorResponseError("response_schema_extra_field")
        for key, item in value.items():
            if key in properties:
                validate_schema(item, properties[key])
    if type(value) is list:
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise SelectorResponseError("response_schema_array_length")
        if "items" in schema:
            for item in value:
                validate_schema(item, schema["items"])
    if type(value) is str and not schema.get("minLength", 0) <= len(value) <= schema.get(
        "maxLength", math.inf
    ):
        raise SelectorResponseError("response_schema_text_length")
    if (
        schema == REVIEW_SCHEMA
        and value["reason_code"] not in REVIEW_REASONS_BY_STATUS[value["role_consistency"]]
    ):
        raise SelectorResponseError("inconsistent_review_reason_code")
    return value


def validate_selector_response(response, schema):
    return validate_schema(strict_json_object(message_text(response)), schema)


def parse_choice(response, candidates, role):
    return validate_selector_response(response, choice_schema(candidates, role))
