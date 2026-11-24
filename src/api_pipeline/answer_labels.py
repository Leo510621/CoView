"""Strict two-tag answer parsing shared by training and matched evaluation.

Two independent readings, deliberately not collapsed:

  strict_format_valid  the whole reply is exactly one nonempty <think> block
                       followed by one <answer> block, correctly ordered, not
                       nested or crossing, with only whitespace outside, and
                       the answer body is exactly one supplied label.
  selected_label       a RELIABLE answer: exactly one TOP-LEVEL closed
                       <answer> whose entire trimmed content is a supplied
                       label. An <answer> sealed inside a <think> block is not
                       top level and yields nothing.

A wrapper fault therefore costs the 0.1 format penalty without destroying a
clearly unique valid answer. Nothing is repaired: no first-letter extraction,
no punctuation stripping, no "B because ..." prefix matching, and duplicated,
nested answer tags or crossing/unclosed structures never yield a label.
Extra closed think blocks can leave a unique top-level answer reliable while
making the whole reply format-invalid. No language or length cap is applied
to the summary.
"""

from collections.abc import Mapping
import re

_TAG = re.compile(r"<\s*(/?)\s*(think|answer)\s*>", re.IGNORECASE)


def _structure(raw):
    """Parse the tag stream once, so think/answer nesting is actually visible.

    Returns (top_level_answer_bodies, think_count, well_formed). A tag that
    closes out of order, never closes, or an answer nested inside another tag
    makes the structure unreliable. Extra closed think blocks affect whole-
    reply format; answers found below depth 0 are never top level.
    """
    stack, answers, think_count, well_formed = [], [], 0, True
    for match in _TAG.finditer(raw):
        closing, name = match.group(1) == "/", match.group(2).lower()
        if not closing:
            if name == "think":
                think_count += 1
            # Depth is shared across tag names: an <answer> opened while a
            # <think> is still open is nested, not top level.
            stack.append((name, match.end(), len(stack)))
        else:
            if not stack or stack[-1][0] != name:
                well_formed = False
                return answers, think_count, False
            open_name, body_start, depth = stack.pop()
            if open_name == "answer" and depth == 0:
                answers.append((body_start, match.start()))
            elif open_name == "answer":
                # Closed, but nested inside another tag: never a reliable answer.
                well_formed = False
    if stack:
        well_formed = False
    return answers, think_count, well_formed


def parse_answer(raw, options):
    if (
        not isinstance(options, Mapping)
        or not options
        or any(
            not isinstance(k, str) or not k or not isinstance(v, str) for k, v in options.items()
        )
    ):
        raise ValueError("options must map available string labels to option text")
    reading = {
        "selected_label": None,
        "format_violations": 1,
        "strict_format_valid": False,
        "extraction_rule": "non_string_output",
        "think_present": False,
        "answer_tag_count": 0,
    }
    if not isinstance(raw, str):
        return reading

    answers, think_count, well_formed = _structure(raw)
    reading["answer_tag_count"] = len(answers)
    reading["think_present"] = think_count > 0

    body = None
    if well_formed and len(answers) == 1:
        body = raw[answers[0][0] : answers[0][1]].strip()

    # Strict: exactly one think and one top-level answer, in that order, with
    # only whitespace outside, a nonempty summary and a supplied label.
    strict = False
    if well_formed and think_count == 1 and len(answers) == 1 and body in options:
        shape = _TAG.sub("\x00", raw)
        pieces = shape.split("\x00")
        # <think> S </think> <answer> L </answer> -> 5 pieces, outer ones blank.
        strict = (
            len(pieces) == 5
            and not pieces[0].strip()
            and not pieces[2].strip()
            and not pieces[4].strip()
            and bool(pieces[1].strip())
            and [m.group(0).lower().replace(" ", "") for m in _TAG.finditer(raw)]
            == ["<think>", "</think>", "<answer>", "</answer>"]
        )
    reading["strict_format_valid"] = strict
    reading["format_violations"] = 0 if strict else 1

    if body is not None and body in options:
        reading["selected_label"] = body
        reading["extraction_rule"] = (
            "strict_two_tag" if strict else "reliable_answer_with_format_violation"
        )
        return reading
    if not well_formed:
        reading["extraction_rule"] = "nested_crossing_or_unclosed_tags"
    elif len(answers) > 1:
        reading["extraction_rule"] = "duplicate_top_level_answer_tag"
    elif not answers:
        reading["extraction_rule"] = "missing_top_level_answer_tag"
    else:
        reading["extraction_rule"] = "answer_body_is_not_a_supplied_label"
    return reading
