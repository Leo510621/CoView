"""Reviewed demonstration values and exact two-assistant-span SFT encoding."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from PIL import Image
from .evidence import BlockPacket, NativeGrid, checked_cells
from .prompts import answer_tool_message, planner_messages
from .protocol import Contract, Episode


@dataclass(frozen=True)
class ReviewedDemonstration:
    episode: Episode
    contract: Contract
    remote_cells: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episode, Episode) or not isinstance(
            self.contract, Contract
        ):
            raise ValueError(
                "a demonstration requires an Episode and committed Contract"
            )
        if self.contract.collaborator not in {
            view.id for view in self.episode.collaborators
        }:
            raise ValueError("demonstration selects an unavailable collaborator")
        object.__setattr__(
            self,
            "remote_cells",
            checked_cells(self.remote_cells, count=self.contract.block_count),
        )


@dataclass(frozen=True)
class ReviewedPlannerDemonstration:
    """A real TRAIN episode and an unchanged, production-valid policy contract.

    No remote packet or answer target is needed for planner-only supervision.
    Keep the raw contract text: production placement may map requested geometry,
    and reserializing Contract would silently change the sampled target.
    """
    episode: Episode
    contract_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.episode, Episode) or self.episode.split != "train":
            raise ValueError("planner demonstration requires an actual TRAIN episode")
        self.contract  # validate the exact raw target against current public IDs

    @property
    def contract(self) -> Contract:
        return Contract.parse(self.contract_text, [view.id for view in self.episode.collaborators])


def _encode_messages(
    processor: Any, messages: Sequence[Mapping[str, Any]], *, generation_prompt: bool
) -> dict[str, Any]:
    """Run the image processor before measuring spans, including image expansion."""
    text = processor.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=generation_prompt
    )
    images = [
        part["image"]
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == "image"
    ]
    encoded = dict(
        processor(text=[text], images=images, return_tensors="pt", padding=False)
    )
    ids = encoded.get("input_ids")
    if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("processor must return one nonempty token sequence")
    return encoded


def _ids(encoded: Mapping[str, Any]) -> list[int]:
    return encoded["input_ids"][0].tolist()


def _require_prefix(short: Sequence[int], long: Sequence[int], boundary: str) -> None:
    if list(long[: len(short)]) != list(short):
        raise ValueError(f"chat/image tokenization changed the {boundary} prefix")


def encode_demonstration(processor: Any, demo: ReviewedDemonstration) -> dict[str, Any]:
    """Encode the exact joint conversation, training its two assistant bodies.

    Each prefix is tokenized with its own real image processing. Prefix equality
    must hold after image-placeholder expansion. Assistant headers are context;
    assistant response bodies and their closing EOS/template delimiter are labels.
    The output already contains a batch dimension of one.
    """
    import torch

    episode, contract = demo.episode, demo.contract
    local = NativeGrid(episode.local_image).image
    remote_view = next(
        view for view in episode.collaborators if view.id == contract.collaborator
    )
    grid = NativeGrid(remote_view.image)
    packet = BlockPacket.extract(
        grid.pixels,
        demo.remote_cells,
        {"episode_id": episode.episode_id, "collaborator": contract.collaborator},
    )
    remote = Image.fromarray(packet.render())
    planner = planner_messages(episode, local)
    contract_closed = planner + [{"role": "assistant", "content": contract.to_json()}]
    answer_context = contract_closed + [answer_tool_message(episode, contract, remote)]
    complete = answer_context + [{"role": "assistant", "content": episode.answer}]
    planner_prefix = _encode_messages(processor, planner, generation_prompt=True)
    contract_tokens = _encode_messages(
        processor, contract_closed, generation_prompt=False
    )
    answer_prefix = _encode_messages(processor, answer_context, generation_prompt=True)
    encoded = _encode_messages(processor, complete, generation_prompt=False)
    p, c, a, full = map(_ids, (planner_prefix, contract_tokens, answer_prefix, encoded))
    _require_prefix(p, c, "contract-generation")
    _require_prefix(c, a, "retrieval-observation")
    _require_prefix(a, full, "answer-generation")
    if not len(p) < len(c) < len(a) < len(full):
        raise ValueError("both assistant response spans must be nonempty and ordered")
    labels = torch.full_like(encoded["input_ids"], -100)
    labels[:, len(p) : len(c)] = encoded["input_ids"][:, len(p) : len(c)]
    labels[:, len(a) :] = encoded["input_ids"][:, len(a) :]
    encoded["labels"] = labels
    return encoded


def encode_planner_demonstration(processor: Any, demo: ReviewedPlannerDemonstration) -> dict[str, Any]:
    """One public local-image planner context and its exact raw assistant body.

    Prefix boundaries are measured after real image processing. Only the one
    assistant body plus its closing EOS/template delimiter is supervised.
    Options, answer labels, annotations and remote pixels never enter messages.
    """
    import torch

    if not isinstance(demo, ReviewedPlannerDemonstration):
        raise ValueError("planner-only SFT needs a reviewed raw planner demonstration")
    planner = planner_messages(demo.episode, NativeGrid(demo.episode.local_image).image)
    image_count = sum(part.get("type") == "image" for message in planner
                      if isinstance(message["content"], list) for part in message["content"])
    if image_count != 1:
        raise ValueError("planner-only SFT must contain exactly the local image")
    prefix = _encode_messages(processor, planner, generation_prompt=True)
    encoded = _encode_messages(processor, planner + [
        {"role": "assistant", "content": demo.contract_text}], generation_prompt=False)
    prompt_ids, full_ids = _ids(prefix), _ids(encoded)
    if "image_grid_thw" in encoded and encoded["image_grid_thw"].shape[0] != 1:
        raise ValueError("processed planner inputs must contain exactly one local image grid")
    _require_prefix(prompt_ids, full_ids, "planner-generation")
    if len(prompt_ids) >= len(full_ids):
        raise ValueError("planner assistant target must be nonempty")
    target_ids = full_ids[len(prompt_ids):]
    eos = processor.tokenizer.eos_token_id
    if type(eos) is not int or target_ids.count(eos) != 1:
        raise ValueError("planner assistant span must include exactly one closing EOS")
    labels = torch.full_like(encoded["input_ids"], -100)
    labels[:, len(prompt_ids):] = encoded["input_ids"][:, len(prompt_ids):]
    encoded["labels"] = labels
    return encoded
