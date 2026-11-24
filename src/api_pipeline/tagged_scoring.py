"""Score candidates at a sampled tagged answer's own label position.

The summary is context, never part of a candidate completion's likelihood. This module
does not generate, repair wrappers, render messages, or manufacture old policy
log probabilities.  Representational failures are explicitly unmeasurable.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

from .answer_labels import _TAG, _structure, parse_answer
from collab_vlm.decoding import decode_action

SCORE_PROTOCOL = "own_sampled_tagged_answer_completion_v1"


class TaggedAnswerScoringError(ValueError):
    """This sampled action has no faithfully representable label-slot score."""


def _labels(labels):
    labels = tuple(labels)
    if (
        not labels
        or any(type(label) is not str or not label or label != label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("tagged scoring requires distinct nonempty trimmed labels")
    return labels


def extract_tagged_answer_prefix(tokenizer, prompt, generation, labels, *, eos_ids=()):
    """Return an audit of the exact sampled IDs before the answer label.

    A unique reliable top-level answer remains usable despite a wrapper format
    violation. Leading whitespace inside its answer block is retained as
    sampled context. No decoded text is used to replace sampled prefix IDs.
    Tokenizers can merge the end of the opening tag with the label (``>B``).
    In that case the last exact sampled boundary inside the opening tag is
    retained and its fixed text remainder is included in every candidate.
    The boundary may never move before the opening answer tag into thought
    content. No sampled summary token is re-encoded or scored.
    """
    labels = _labels(labels)
    if generation.prompt_token_ids is None or tuple(generation.prompt_token_ids) != tuple(
        prompt.token_ids
    ):
        raise TaggedAnswerScoringError("generation does not bind the original rendered prompt IDs")
    ids = tuple(generation.token_ids)
    if not ids or any(type(token) is not int or token < 0 for token in ids):
        raise TaggedAnswerScoringError("generation has invalid or missing sampled token IDs")
    text = decode_action(tokenizer, ids, eos_ids=eos_ids)
    reading = parse_answer(text, {label: "" for label in labels})
    if reading["selected_label"] is None:
        raise TaggedAnswerScoringError(
            "generation has no reliable answer label: " + reading["extraction_rule"]
        )
    spans, _, well_formed = _structure(text)
    if not well_formed or len(spans) != 1:
        raise AssertionError("answer parser and structural parser disagree")
    body_start, body_end = spans[0]
    opening = next(
        match
        for match in _TAG.finditer(text)
        if match.end() == body_start and not match.group(1) and match.group(2).lower() == "answer"
    )
    closing = next(
        match
        for match in _TAG.finditer(text)
        if match.start() == body_end and match.group(1) and match.group(2).lower() == "answer"
    )
    body = text[body_start:body_end]
    boundary = body_start + len(body) - len(body.lstrip())
    boundaries = []
    label_end_boundaries = []
    completion_end_boundaries = []
    label_end_text = text[: boundary + len(reading["selected_label"])]
    # Decode exact token prefixes, not individual tokens: byte-level Unicode
    # tokens can be incomplete on their own. Do not assume token lengths.
    for end in range(1, len(ids) + 1):
        decoded = tokenizer.decode(
            list(ids[:end]), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if opening.start() <= len(decoded) <= boundary and text.startswith(decoded):
            boundaries.append((end, decoded))
        if decoded == label_end_text:
            label_end_boundaries.append(end)
        if decoded == text[: closing.end()]:
            completion_end_boundaries.append(end)
    if not boundaries:
        raise TaggedAnswerScoringError(
            "answer-tag/label token crosses into preceding thought; no exact sampled answer-tag boundary"
        )
    last_length = max(len(decoded) for _, decoded in boundaries)
    choices = [(end, decoded) for end, decoded in boundaries if len(decoded) == last_length]
    if len(choices) != 1:
        raise TaggedAnswerScoringError(
            "answer-slot prefix has no unique exact sampled token boundary"
        )
    prefix_end, prefix_text = choices[0]
    prefix_ids = ids[:prefix_end]
    fixed_tail = text[len(prefix_text) : boundary]
    sampled_completion_ids = (
        ids[prefix_end : completion_end_boundaries[0]]
        if len(completion_end_boundaries) == 1
        else None
    )
    sampled_label_ids = (
        ids[prefix_end : label_end_boundaries[0]]
        if not fixed_tail and len(label_end_boundaries) == 1
        else None
    )
    return {
        "prefix_token_ids": prefix_ids,
        "prefix_text": prefix_text,
        "prefix_token_count": len(prefix_ids),
        "prefix_source": "condition_own_sampled_generation",
        "fixed_answer_prefix_tail": fixed_tail,
        "fixed_answer_suffix": text[boundary + len(reading["selected_label"]) : closing.end()],
        "answer_closing_tag": closing.group(0),
        "answer_completion_character_end": closing.end(),
        "closing_tag_included": True,
        "summary_is_conditioning_not_scored": True,
        "conditioning_prefix_character_offset": len(prefix_text),
        "answer_opening_tag_character_offset": opening.start(),
        "conditioning_boundary_adjusted_for_merged_tag_token": bool(fixed_tail),
        "answer_label_character_offset": boundary,
        "selected_label": reading["selected_label"],
        "strict_format_valid": reading["strict_format_valid"],
        "format_violations": reading["format_violations"],
        "extraction_rule": reading["extraction_rule"],
        "prompt_token_ids": tuple(prompt.token_ids),
        "sampled_token_ids": ids,
        "sampled_label_token_ids": sampled_label_ids,
        "sampled_candidate_completion_token_ids": sampled_completion_ids,
        "sampled_label_end_is_token_boundary": len(label_end_boundaries) == 1,
        "decoded_generation": text,
    }


def tagged_option_token_ids(tokenizer, prompt, prefix, labels, *, tokenization_sources=None):
    """Contextual suffixes that provably leave every existing ID untouched.

    Canonical encoding is used ONLY to identify candidate suffix IDs. Sampled
    summaries need not have a canonical segmentation; their original IDs are
    always retained for conditioning. If canonical encoding merges backward
    across the fixed boundary, encode just the continuation instead. Either
    path must extend the original IDs with exactly the common tag remainder,
    label and original closing delimiter; otherwise the score is unmeasurable.
    Including the closing tag distinguishes labels which are prefixes of
    other labels and handles label/closing-tag token merges. These are conditional token-sequence likelihoods,
    not a marginal over every tokenization of a label string.
    """
    original = tuple(prompt.token_ids) + tuple(prefix["prefix_token_ids"])
    decoded = tokenizer.decode(
        list(original), skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    canonical = tuple(tokenizer.encode(decoded, add_special_tokens=False))
    canonical_roundtrips = (
        tokenizer.decode(
            list(canonical), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        == decoded
    )
    result = {}
    for label in _labels(labels):
        continuation = prefix["fixed_answer_prefix_tail"] + label + prefix["fixed_answer_suffix"]
        encoded = tuple(tokenizer.encode(decoded + continuation, add_special_tokens=False))
        if canonical_roundtrips and encoded[: len(canonical)] == canonical:
            suffix = encoded[len(canonical) :]
            source = "canonical_context_extension"
        else:
            # This is a valid (possibly noncanonical) token continuation, not
            # a replacement prefix. Validate its exact decoded extension below;
            # the backend additionally replays the original answer grammar.
            suffix = tuple(tokenizer.encode(continuation, add_special_tokens=False))
            source = "exact_text_continuation_fallback"
        if not suffix or any(type(token) is not int or token < 0 for token in suffix):
            raise TaggedAnswerScoringError(
                "candidate label has no valid nonempty token suffix: " + repr(label)
            )
        # The canonical prefix IDs above are never sent to the model. This
        # check binds the suffix to the exact original processor/sample IDs.
        if (
            tokenizer.decode(
                list(original + suffix),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            != decoded + continuation
        ):
            raise TaggedAnswerScoringError(
                "candidate suffix does not extend the exact sampled IDs: " + repr(label)
            )
        result[label] = suffix
        if tokenization_sources is not None:
            tokenization_sources[label] = source
    return result


def tagged_score_sampling(sampling, generated_sampling, labels):
    """Validate the common full-support generation/scoring convention.

    Greedy generation still has a model conditional label distribution. Its
    temperature is not divided into logits; the diagnostic is not a point mass.
    Truncation is rejected because zeroed alternatives are incompatible with
    the finite full-support contrast used by the protocol.
    """
    allowed = {"temperature", "top_p", "top_k", "min_p", "max_tokens", "constraint", "seed"}
    defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "constraint": None}

    def settings(value):
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError("unsupported tagged answer scoring sampling fields")
        effective = {key: value.get(key, default) for key, default in defaults.items()}
        temperature = effective["temperature"]
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("tagged answer scoring requires a finite nonnegative temperature")
        if effective["top_p"] != 1 or effective["top_k"] != 0 or effective["min_p"] != 0:
            raise ValueError(
                "tagged answer scoring requires full support: top_p=1, top_k=0, min_p=0"
            )
        return effective

    effective = settings(sampling)
    if effective != settings(generated_sampling):
        raise TaggedAnswerScoringError(
            "scoring settings differ from this generation's sampling distribution"
        )
    declared_limits = []
    for value in (sampling, generated_sampling):
        if "max_tokens" in value:
            maximum = value["max_tokens"]
            if type(maximum) is not int or maximum < 1:
                raise ValueError("tagged answer scoring max_tokens must be a positive integer")
            declared_limits.append(maximum)
    if len(set(declared_limits)) > 1:
        raise TaggedAnswerScoringError(
            "scoring max_tokens differs from this generation's token limit"
        )
    effective["max_tokens"] = declared_limits[0] if declared_limits else None
    constraint = effective["constraint"]
    if constraint is not None:
        from .action_constraints import answer_constraint, validate_constraint

        validate_constraint(constraint)
        if constraint != answer_constraint(_labels(labels)):
            raise ValueError(
                "tagged answer scoring requires the same supplied-label answer grammar"
            )
    return effective


def tagged_label_support(tokenizer, vocab_size, prefix_ids, suffix_ids, constraint):
    """Replay grammar state over the actual summary, return only label masks."""
    if constraint is None:
        return None
    from .action_constraints import sequence_token_mask

    try:
        masks = sequence_token_mask(
            tokenizer, vocab_size, tuple(prefix_ids) + tuple(suffix_ids), constraint
        )
    except ValueError as exc:
        # Limit recoverable failures to rejection of this action by its declared
        # grammar. A broken mask, compiler, or invalid configuration is a bug.
        if str(exc).startswith(("sampled token ", "sample contains tokens after")):
            raise TaggedAnswerScoringError(
                "sampled prefix/candidate is outside its declared answer grammar"
            ) from exc
        raise
    return masks[len(prefix_ids) :]
