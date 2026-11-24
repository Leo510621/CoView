"""Typed stage values and unchanged conversation serialization for local training."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Mapping
import numpy as np
from PIL import Image
from .protocol import Contract, Episode, RequestRule
from .prompts import (
    answer_choices_message,
    answer_tool_message as answer_tool_message,
    planner_messages,
    revision_tool_message,
)


class EpisodeExecutionError(RuntimeError):
    """Reject a rollout whose text, pixels, or actor version cannot be replayed."""


@dataclass(frozen=True)
class Rendered:
    token_ids: tuple[int, ...]
    images: tuple[Any, ...]
    mm_processor_kwargs: Mapping[str, Any] = field(default_factory=dict)
    # Unexpanded chat text is required by a separate multimodal inference engine.
    # It must not be reconstructed by decoding processor-expanded image tokens.
    prompt_text: str | None = None


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    actor_version: int
    num_preempted: int = 0
    raw_text: str | None = None
    finish_reason: str | None = None
    stop_reason: Any = None
    sampling: Mapping[str, Any] = field(default_factory=dict)
    elapsed_seconds: float | None = None
    backend: str = "transformers"
    backend_version: str | None = None
    logprob_convention: str = "processed_sampling"
    adapter_route: str | None = None
    prompt_token_ids: tuple[int, ...] | None = None
    batch_size: int = 1
    generation_batch_id: str | None = None


@dataclass(frozen=True)
class OptionLikelihood:
    log_likelihood: float
    actor_version: int


def _image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    return Image.fromarray(np.asarray(value, dtype=np.uint8), "RGB")


def _checked_generation(value: Generation, limit: int) -> Generation:
    if not isinstance(value, Generation) or not value.token_ids:
        raise EpisodeExecutionError("generation must return nonempty typed tokens")
    if len(value.token_ids) > limit or len(value.token_ids) != len(value.logprobs):
        raise EpisodeExecutionError("generation token/logprob alignment or length is invalid")
    if any(type(x) is not int or x < 0 for x in value.token_ids):
        raise EpisodeExecutionError("generation contains invalid token IDs")
    if any(not math.isfinite(x) or x > 0 for x in value.logprobs):
        raise EpisodeExecutionError("generation needs finite processed log probabilities")
    if type(value.actor_version) is not int or value.actor_version < 0:
        raise EpisodeExecutionError("generation lacks a valid actor version")
    return value


def _conversation(
    episode: Episode,
    contract: Contract,
    contract_text: str,
    local: Any,
    remote: Any,
    *,
    request_rule: RequestRule | None = None,
    provisional_contract_text: str | None = None,
) -> list[Mapping[str, Any]]:
    # ISOLATED ANSWER CONTEXT. `local` and `remote` are the two real evidence
    # crops E_L and E_R, not the full local image and a gray canvas. The planner
    # conversation, the full local image, every full-image description and the
    # selector rationale are absent because they are never added here, not
    # because the model is asked to disregard them. The same policy weights
    # answer; only the context is new.
    requests = request_rule or RequestRule()
    if provisional_contract_text is None:
        from .newflow import answer_messages

        return answer_messages(
            episode, _image(local), _image(remote), "LOCAL", contract.collaborator
        )
    # The legacy revision protocol is incompatible with an isolated answer
    # context: it answers inside the planner conversation by construction.
    raise EpisodeExecutionError(
        "the revision protocol cannot run under the isolated two-crop answer context"
    )
    if False:
        messages = list(planner_messages(episode, _image(local), request_rule=requests))
        if not requests.revise_after_retrieval:
            raise EpisodeExecutionError("revision history requires the revision request rule")
        provisional = Contract.parse(
            provisional_contract_text, [view.id for view in episode.collaborators], rule=requests
        )
        if provisional.revise(contract_text) != contract:
            raise EpisodeExecutionError("revision history does not reconstruct the final contract")
        messages.append({"role": "assistant", "content": provisional_contract_text})
        messages.append(revision_tool_message(episode, provisional, _image(remote)))
        messages.append({"role": "assistant", "content": contract_text})
        messages.append(answer_choices_message(episode, contract))
    return messages
