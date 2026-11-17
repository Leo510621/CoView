"""Tokenize each option at the exact rendered prompt boundary."""
from __future__ import annotations
from collections.abc import Mapping
from numbers import Integral
from typing import Any


def contextual_suffix_token_ids(
    tokenizer: object,
    prompt_token_ids: object,
    suffix_text: str,
) -> tuple[int, ...]:
    """Tokenize a textual suffix at the exact rendered prompt boundary.

    Encoding ``suffix_text`` by itself is not safe for BPE tokenizers. The last
    prompt token and first suffix characters can have a different canonical
    tokenization. We round-trip the rendered prompt, tokenize the full text,
    and fail closed unless the already-rendered prompt remains an exact prefix.
    """

    prompt = _token_ids(prompt_token_ids, "prompt_token_ids")
    if type(suffix_text) is not str or not suffix_text:
        raise ValueError("suffix_text must be nonempty text")
    try:
        decoded_prompt = tokenizer.decode(  # type: ignore[attr-defined]
            list(prompt),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        full = tokenizer.encode(  # type: ignore[attr-defined]
            decoded_prompt + suffix_text,
            add_special_tokens=False,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "tokenizer cannot derive a context-bound option suffix"
        ) from exc
    try:
        raw_full_ids = tuple(full)
    except TypeError as exc:
        raise ValueError("context-bound option token IDs are invalid") from exc
    if any(
        isinstance(token_id, bool) or not isinstance(token_id, Integral)
        for token_id in raw_full_ids
    ):
        raise ValueError("context-bound option token IDs are invalid")
    full_ids = tuple(int(token_id) for token_id in raw_full_ids)
    if any(token_id < 0 for token_id in full_ids) or full_ids[: len(prompt)] != prompt:
        raise ValueError(
            "option text changes the rendered prompt tokenization boundary"
        )
    suffix = full_ids[len(prompt) :]
    if not suffix:
        raise ValueError("option ID tokenized to an empty suffix")
    return suffix


def _sequence(value: object, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc


def _token_ids(value: object, name: str) -> tuple[int, ...]:
    values = _sequence(value, name)
    if not values or any(
        type(token_id) is not int or token_id < 0 for token_id in values
    ):
        raise ValueError(f"{name} must contain non-negative integer token IDs")
    return values
