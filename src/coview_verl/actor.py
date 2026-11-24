"""CoView context replay adapter for the pinned verl 0.6.1 actor.

Only the model-forward boundary is specialized. The returned actor inherits
verl's update_policy, clipped policy loss, gradient accumulation, optimizer
step, and gradient clipping unchanged. A trajectory remains one training row;
its planner and answer are evaluated under two independent image contexts.

The lazy class export keeps packet validation usable on a CPU host without
installing the training stack. It never substitutes a fake actor in production.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import math
from types import SimpleNamespace


def _as_list(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _input_ids(inputs):
    rows = _as_list(inputs["input_ids"])
    if len(rows) != 1 or not isinstance(rows[0], list):
        raise ValueError("each CoView stage must retain one exact token sequence")
    return rows[0]


def validate_trajectory_packet(packet):
    """Validate the action carrier, including independent context and image count.

    ``packet`` is either the original Trajectory or its field-preserving mapping.
    No prompt is reconstructed and no sampled token is re-tokenized here.
    """
    if isinstance(packet, Mapping) and "coview_trajectory" in packet:
        packet = packet["coview_trajectory"]
    item = SimpleNamespace(**dict(packet)) if isinstance(packet, Mapping) else packet
    required = (
        "prompt_ids",
        "response_ids",
        "mask",
        "old_logprobs",
        "extra",
        "inputs",
        "planner_inputs",
    )
    if any(not hasattr(item, field) for field in required):
        raise ValueError("incomplete CoView trajectory packet")
    c, t, a = (item.extra.get(key) for key in ("contract_tokens", "tool_tokens", "answer_tokens"))
    if any(type(n) is not int or n < 0 for n in (c, t, a)) or not c:
        raise ValueError("invalid action span lengths")
    if len(item.response_ids) != c + t + a or list(item.mask) != [1] * c + [0] * t + [1] * a:
        raise ValueError("action mask must exclude the complete answer prompt/tool span")
    if len(item.old_logprobs) != c + t + a or any(
        not math.isfinite(float(x)) for x in item.old_logprobs
    ):
        raise ValueError("actual behavior log probabilities must align with every action")
    if any(float(x) != 0 for x in item.old_logprobs[c : c + t]):
        raise ValueError("tool observations cannot carry behavior action probability")
    if any(type(x) is not int or x < 0 for x in list(item.prompt_ids) + list(item.response_ids)):
        raise ValueError("original integer token IDs are required")
    if _input_ids(item.planner_inputs) != list(item.prompt_ids) + list(item.response_ids[:c]):
        raise ValueError("planner token context differs from the sampled context")
    if (
        item.extra.get("planner_image_count") != 1
        or item.extra.get("planner_input_layout") != "equal_tile_sheet_only"
    ):
        raise ValueError("current planner requires its single labelled tile image")
    if (
        len(_as_list(item.planner_inputs["image_grid_thw"])) != 1
        or "pixel_values" not in item.planner_inputs
    ):
        raise ValueError("planner processed images do not match its recorded layout")
    if not a:
        if t:
            raise ValueError("request-only trajectory cannot have an answer prompt")
        return item
    if _input_ids(item.inputs) != list(item.response_ids[c:]):
        raise ValueError("answer token context differs from the independent sampled context")
    if _input_ids(item.inputs)[: len(item.prompt_ids)] == list(item.prompt_ids):
        raise ValueError("answer context includes the planner prefix")
    if type(item.extra.get("no_collaboration")) is not bool:
        raise ValueError("the NONE/remote branch must be recorded explicitly")
    if (
        item.extra.get("local_image_count") != 1
        or item.extra.get("local_image_layout")
        != "single_spatial_composite_unselected_pixels_black"
    ):
        raise ValueError("answer requires one merged local evidence image")
    expected_images = 1 + int(not item.extra["no_collaboration"])
    if (
        item.extra.get("answer_image_count") != expected_images
        or len(_as_list(item.inputs["image_grid_thw"])) != expected_images
        or "pixel_values" not in item.inputs
    ):
        raise ValueError("answer processed image count differs from merged local/remote branch")
    local_tiles = item.extra.get("local_crop_count")
    if type(local_tiles) is not int or not 1 <= local_tiles <= 8:
        raise ValueError("merged evidence must retain one to eight selected tiles")
    return item


def _recorded_sampling(item, stage, temperature):
    generation = item.extra.get("generation", {}).get(stage, {})
    if generation.get("backend") != "vllm":
        raise ValueError("the verl adapter requires actual vLLM stage generations")
    recorded = generation.get("sampling", {})
    if not recorded.get("constraint"):
        raise ValueError("actual sampled grammar must be retained per stage")
    if float(recorded.get("temperature", temperature)) != float(temperature):
        raise ValueError("verl replay temperature differs from the sampled stage")
    result = {
        key: recorded[key]
        for key in ("temperature", "top_p", "top_k", "constraint")
        if key in recorded
    }
    result["temperature"] = float(temperature)
    return result


def _entropy_from_stage_logits(logits, labels, model, sampling):
    """Entropy of the same constrained sampling distribution used for replay."""
    import torch
    from api_pipeline.action_constraints import apply_replay_constraint

    rows = apply_replay_constraint(logits.float(), labels, model, sampling)
    temperature = sampling.get("temperature", 1.0)
    top_p, top_k = sampling.get("top_p", 1.0), sampling.get("top_k", 0)
    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
        or type(top_k) is not int
        or top_k < 0
    ):
        raise ValueError("invalid recorded sampling transforms")
    if temperature != 1 or top_k != 0 or top_p != 1:
        from transformers.generation.logits_process import (
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        if temperature != 1:
            rows = TemperatureLogitsWarper(float(temperature))(None, rows)
        if top_k:
            rows = TopKLogitsWarper(top_k, min_tokens_to_keep=1)(None, rows)
        if top_p != 1:
            rows = TopPLogitsWarper(float(top_p), min_tokens_to_keep=1)(None, rows)
    lp = torch.log_softmax(rows, dim=-1)
    # Excluded grammar tokens have p=0 and log(p)=-inf. Their contribution to
    # entropy is exactly zero; never multiply 0 * -inf.
    safe_lp = torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))
    return -(lp.exp() * safe_lp).sum(-1)


class _EntropyCapture:
    """Observe the same two model forwards, without any additional generation."""

    def __init__(self, model, item, temperature, detach=False):
        self.model, self.item = model, item
        self.stage_specs = [("contract", len(item.prompt_ids), item.extra["contract_tokens"])]
        if item.extra["answer_tokens"]:
            self.stage_specs.append(
                ("answer", item.extra["tool_tokens"], item.extra["answer_tokens"])
            )
        # detach=True reads a metric-only entropy from a training forward
        # without extending its autograd graph.
        self.temperature, self.values, self.detach = temperature, [], detach

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, **inputs):
        if len(self.values) >= len(self.stage_specs):
            raise ValueError("unexpected extra model forward during stage replay")
        stage, prefix, count = self.stage_specs[len(self.values)]
        output = self.model(**inputs)
        rows = output.logits[0, prefix - 1 : prefix - 1 + count]
        if self.detach:
            rows = rows.detach()
        labels = inputs["input_ids"][0, prefix : prefix + count].to(rows.device)
        self.values.append(
            _entropy_from_stage_logits(
                rows, labels, self.model, _recorded_sampling(self.item, stage, self.temperature)
            )
        )
        return output

    def packed(self):
        import torch

        if len(self.values) != len(self.stage_specs):
            raise ValueError("not all sampled stages were replayed")
        contract = self.values[0]
        return torch.cat(
            (
                contract,
                contract.new_zeros(self.item.extra["tool_tokens"]),
                self.values[1].to(contract.device)
                if len(self.values) == 2
                else contract.new_zeros(0),
            )
        )


def _stage_jobs(item, temperature):
    c, t, a = (item.extra[key] for key in ("contract_tokens", "tool_tokens", "answer_tokens"))
    yield list(item.response_ids[:c]), _recorded_sampling(item, "contract", temperature)
    if a:
        yield (
            list(item.response_ids[c + t : c + t + a]),
            _recorded_sampling(item, "answer", temperature),
        )


def _precompute_masks(model, packets, temperature):
    """Build every grammar mask this micro-batch will need, in parallel, once."""
    from api_pipeline.action_constraints import precompute_sequence_masks

    tokenizer = getattr(model, "_coview_constraint_tokenizer", None)
    if tokenizer is None:
        return
    vocab = model.config.vocab_size if hasattr(model, "config") else None
    jobs = [
        (ids, sampling["constraint"])
        for packet in packets
        for ids, sampling in _stage_jobs(validate_trajectory_packet(packet), temperature)
        if sampling.get("constraint") is not None
    ]
    if vocab is not None and jobs:
        precompute_sequence_masks(tokenizer, vocab, jobs)


class CoViewReplayMixin:
    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        import torch
        from api_pipeline.qwen_runtime import stage_response_logprobs

        diagnostic = getattr(self, "_coview_before_train_forward", None)
        if diagnostic is not None and torch.is_grad_enabled():
            self._coview_before_train_forward = None
            diagnostic()

        responses = micro_batch["responses"]
        packets = micro_batch.get("multi_modal_inputs")
        if packets is None or len(packets) != responses.shape[0]:
            raise ValueError("one exact CoView trajectory packet is required per actor row")
        _precompute_masks(self.actor_module, packets, temperature)
        # The worker's fused anchor reads pi_old from this update forward (see
        # CoViewWorker.update_actor); it also needs the metric-only entropy.
        anchor = getattr(self, "_coview_anchor_hook", None) if torch.is_grad_enabled() else None
        anchor_entropy = anchor is not None and not calculate_entropy
        width = responses.shape[1]
        log_prob_rows, entropy_rows = [], []
        for row, packet in enumerate(packets):
            item = validate_trajectory_packet(packet)
            count = len(item.response_ids)
            if count > width or _as_list(responses[row, :count]) != list(item.response_ids):
                raise ValueError("verl response carrier changed the original sampled token IDs")
            if "response_mask" in micro_batch:
                expected = list(item.mask) + [0] * (width - count)
                if _as_list(micro_batch["response_mask"][row]) != expected:
                    raise ValueError("verl response mask changed the CoView action spans")
            _recorded_sampling(item, "contract", temperature)
            if item.extra["answer_tokens"]:
                _recorded_sampling(item, "answer", temperature)
            capture = (
                _EntropyCapture(self.actor_module, item, temperature, detach=anchor_entropy)
                if calculate_entropy or anchor_entropy
                else None
            )
            # Retain the official DataParallelPPOActor forward autocast. The
            # production values come from its constructor; defaults only make
            # the independent CPU packet fixture usable without that runtime.
            # Replay and entropy helpers still convert logits to FP32 before
            # applying grammar support and computing log probabilities.
            with torch.autocast(
                device_type=getattr(self, "device_name", responses.device.type),
                dtype=getattr(self, "param_dtype", torch.bfloat16),
            ):
                values = stage_response_logprobs(
                    capture or self.actor_module,
                    item,
                    responses.device,
                    sampling={"temperature": float(temperature)},
                )
            if values.shape != (count,) or not torch.isfinite(values).all():
                raise ValueError("stage replay returned invalid action probabilities")
            log_prob_rows.append(torch.nn.functional.pad(values, (0, width - count)))
            if capture is not None:
                entropy = capture.packed()
                if entropy.shape != (count,) or not torch.isfinite(entropy).all():
                    raise ValueError("stage replay returned invalid constrained entropy")
                entropy_rows.append(torch.nn.functional.pad(entropy, (0, width - count)))
        log_probs = torch.stack(log_prob_rows)
        if anchor is not None:
            anchor(micro_batch, log_probs, torch.stack(entropy_rows))
        return (torch.stack(entropy_rows) if calculate_entropy else None, log_probs)


@lru_cache(maxsize=1)
def get_actor_class():
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    actor_class = type(
        "CoViewDataParallelPPOActor",
        (CoViewReplayMixin, DataParallelPPOActor),
        {"__module__": __name__},
    )
    globals()["CoViewDataParallelPPOActor"] = actor_class
    return actor_class


def __getattr__(name):
    if name == "CoViewDataParallelPPOActor":
        return get_actor_class()
    raise AttributeError(name)
