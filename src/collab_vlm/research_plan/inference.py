"""The corrected local HF backend, extracted from the verified repair worker."""

from __future__ import annotations
from collections import OrderedDict
import importlib.metadata
import time
from typing import Any, Mapping, Sequence
import numpy as np
from ..decoding import decode_action, generation_eos_ids
from ..training.scoring import contextual_suffix_token_ids
from .agent_loop import EpisodeExecutionError, Generation, OptionLikelihood, Rendered


def exact_prefix_response_logprobs(model, inputs, prompt_length, response_length, sampling=None):
    """Replay HF's uncached forward at each *actual* sampled prefix length.

    BF16 full-sequence teacher forcing can select different trunk kernels from
    the shorter forwards that produced sampled tokens. Recorded GPU probes
    found this materially changed log probabilities even with identical pixels,
    positions and one-row LM-head projection. This is a forward-shape remedy,
    not a replacement for the recorded behavior probabilities or a looser gate.

    Future differentiable replay checkpoints the entire scalar prefix forward.
    Shared input tensors stay resident, while activations are recomputed during
    backward instead of retaining one full transformer graph per sampled token.
    """
    import torch

    ids = inputs.get("input_ids")
    if (
        type(prompt_length) is not int
        or type(response_length) is not int
        or prompt_length < 1
        or response_length < 1
        or ids is None
        or ids.ndim != 2
        or tuple(ids.shape) != (1, prompt_length + response_length)
    ):
        raise EpisodeExecutionError(
            "exact prefix replay needs one complete original stage and sampled span"
        )
    mask = inputs.get("attention_mask")
    if mask is None or mask.ndim != 2 or tuple(mask.shape) != tuple(ids.shape):
        raise EpisodeExecutionError(
            "exact prefix replay requires the original two-dimensional attention mask"
        )
    if any(
        inputs.get(key) is not None
        for key in ("past_key_values", "cache_position", "inputs_embeds")
    ):
        raise EpisodeExecutionError(
            "uncached exact prefix replay cannot consume a preexisting cache or embedding substitute"
        )
    prepare = getattr(model, "prepare_inputs_for_generation", None)
    if not callable(prepare):
        raise EpisodeExecutionError(
            "exact prefix replay requires the model's generation input preparation"
        )
    sampling = {} if sampling is None else sampling
    if not isinstance(sampling, Mapping) or set(sampling) - {
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "constraint",
    }:
        raise ValueError(
            "prefix replay supports only the declared temperature/top_p/top_k distribution"
        )
    temperature, top_p, top_k = (
        sampling.get(key, default)
        for key, default in (("temperature", 1.0), ("top_p", 1.0), ("top_k", 0))
    )
    if (
        type(temperature) not in (int, float)
        or not np.isfinite(temperature)
        or temperature <= 0
        or type(top_p) not in (int, float)
        or not np.isfinite(top_p)
        or not 0 < top_p <= 1
        or type(top_k) is not int
        or top_k < 0
    ):
        raise ValueError("invalid exact-prefix sampling distribution")
    warpers = []
    if temperature != 1 or top_p != 1 or top_k:
        from transformers.generation.logits_process import (
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        if temperature != 1:
            warpers.append(TemperatureLogitsWarper(float(temperature)))
        if top_k:
            warpers.append(TopKLogitsWarper(top_k, min_tokens_to_keep=1))
        if top_p != 1:
            warpers.append(TopPLogitsWarper(float(top_p), min_tokens_to_keep=1))
    checkpoint_forward = torch.is_grad_enabled() and any(
        parameter.requires_grad for parameter in model.parameters()
    )
    if checkpoint_forward:
        from torch.utils.checkpoint import checkpoint
    readings = []
    support = None
    if sampling.get("constraint") is not None:
        from api_pipeline.action_constraints import sequence_token_mask

        tokenizer = getattr(model, "_coview_constraint_tokenizer", None)
        if tokenizer is None:
            raise ValueError("prefix replay requires its original constrained tokenizer")
        support = sequence_token_mask(
            tokenizer,
            model.config.vocab_size,
            ids[0, prompt_length:].detach().cpu().tolist(),
            sampling["constraint"],
        )
    for offset in range(response_length):
        end = prompt_length + offset
        prefix = dict(inputs)
        for key in ("input_ids", "attention_mask", "token_type_ids", "position_ids"):
            if key in prefix:
                if prefix[key].shape[-1] != ids.shape[-1]:
                    raise EpisodeExecutionError("original stage sequence fields are not aligned")
                prefix[key] = prefix[key][..., :end]
        target = ids[0, end].detach()

        # Default arguments bind this prefix and token for checkpoint's later
        # recomputation; loop closures must never replay the final token instead.
        def read_prefix(
            prefix_ids,
            *,
            original=prefix,
            target_id=target,
            legal=support[offset] if support is not None else None,
        ):
            prepared = prepare(
                **{**original, "input_ids": prefix_ids},
                use_cache=False,
                cache_position=torch.arange(prefix_ids.shape[-1], device=prefix_ids.device),
                logits_to_keep=1,
            )
            prepared.update(use_cache=False, logits_to_keep=1, return_dict=True)
            logits = model(**prepared).logits[0, -1].float().unsqueeze(0)
            if legal is not None:
                logits = logits.masked_fill(~legal.to(logits.device)[None, :], float("-inf"))
            for warper in warpers:
                logits = warper(prefix_ids, logits)
            return (
                torch.log_softmax(logits, dim=-1)[0]
                .gather(0, target_id.to(logits.device).reshape(1))
                .squeeze(0)
            )

        if checkpoint_forward:
            reading = checkpoint(
                read_prefix, prefix["input_ids"], use_reentrant=False, preserve_rng_state=False
            )
        else:
            reading = read_prefix(prefix["input_ids"])
        readings.append(reading)
    return torch.stack(readings)


class HFBackend:
    """A single frozen eval-mode model supplies generation and all option scores.

    Rendered processor tensors are cached without re-tokenizing sampled history.
    The exact cached input IDs are extended with a context-tokenized option suffix
    for teacher forcing.  All local model work runs in ``torch.inference_mode``.
    """

    def __init__(
        self, model: Any, processor: Any, *, tokenizer: Any = None, actor_version: int = 0
    ):
        import torch

        self.model = model.eval()
        self.model.requires_grad_(False)
        self.processor = processor
        self.tokenizer = tokenizer or getattr(processor, "tokenizer", processor)
        self.model._coview_constraint_tokenizer = self.tokenizer
        self.actor_version = actor_version
        self.checkpoint_path = "in-memory-frozen-model"
        self.frozen_context = None
        self.requested_backend = "transformers"
        self.actual_backend = "transformers"
        self.fallback_reason = None
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        self._cache: OrderedDict[int, tuple[Rendered, Mapping[str, Any]]] = OrderedDict()
        self.cache_capacity = 16

    async def render(self, messages: Sequence[Mapping[str, Any]]) -> Rendered:
        images = []
        for message in messages:
            if isinstance(message["content"], (list, tuple)):
                images.extend(
                    part["image"] for part in message["content"] if part.get("type") == "image"
                )
        text = self.processor.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        args = {"text": [text], "return_tensors": "pt"}
        if images:
            args["images"] = images
        inputs = self.processor(**args)
        ids = inputs["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise EpisodeExecutionError("HF processor must return exactly one prompt")
        rendered = Rendered(tuple(int(t) for t in ids[0].tolist()), tuple(images), {}, text)
        self._cache[id(rendered)] = (rendered, inputs)
        while len(self._cache) > self.cache_capacity:
            self._cache.popitem(last=False)
        return rendered

    def _inputs(self, prompt: Rendered, token_ids: Sequence[int] | None = None) -> dict[str, Any]:
        import torch

        entry = self._cache.get(id(prompt))
        if entry is None or entry[0] is not prompt:
            raise EpisodeExecutionError("HF prompt must be rendered by this backend before use")
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in entry[1].items()
        }
        ids = tuple(token_ids) if token_ids is not None else prompt.token_ids
        inputs["input_ids"] = torch.tensor([ids], dtype=torch.long, device=self.device)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        # A multimodal tokenizer may emit token type IDs.  Prefix IDs remain
        # untouched; label suffixes have the same (text) type as the last token.
        if "token_type_ids" in inputs and inputs["token_type_ids"].shape[-1] != len(ids):
            types = inputs["token_type_ids"]
            extra = len(ids) - types.shape[-1]
            if extra < 0:
                raise EpisodeExecutionError("HF token type IDs exceed the teacher-forced sequence")
            inputs["token_type_ids"] = torch.cat([types, types[:, -1:].expand(-1, extra)], dim=1)
        return inputs

    async def generate(
        self, request_id: str, prompt: Rendered, sampling: Mapping[str, Any]
    ) -> Generation:
        import torch

        started = time.perf_counter()
        temperature = float(sampling.get("temperature", 1.0))
        maximum = int(sampling.get("max_tokens", 32))
        if not np.isfinite(temperature) or temperature < 0 or maximum <= 0:
            raise ValueError("generation requires nonnegative temperature and positive max_tokens")
        kwargs: dict[str, Any] = {
            "max_new_tokens": maximum,
            "do_sample": temperature > 0,
            "return_dict_in_generate": True,
            "output_scores": True,
            "use_cache": False,
        }
        supports_subset = getattr(self.model, "_supports_logits_to_keep", None)
        if callable(supports_subset) and supports_subset():
            kwargs["logits_to_keep"] = 1
        if temperature > 0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = float(sampling.get("top_p", 1.0))
            top_k = int(sampling.get("top_k", 0))
            kwargs["top_k"] = max(top_k, 0)
            if "min_p" in sampling:
                kwargs["min_p"] = float(sampling["min_p"])
        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        if sampling.get("constraint") is not None:
            from transformers import LogitsProcessorList
            from api_pipeline.action_constraints import GrammarLogitsProcessor

            kwargs["logits_processor"] = LogitsProcessorList(
                [
                    GrammarLogitsProcessor(
                        self.tokenizer,
                        self.model.config.vocab_size,
                        len(prompt.token_ids),
                        sampling["constraint"],
                    )
                ]
            )
        self.model.eval()
        with torch.inference_mode():
            output = self.model.generate(**self._inputs(prompt), **kwargs)
            prefix_length = len(prompt.token_ids)
            sequence = output.sequences[0]
            if tuple(int(t) for t in sequence[:prefix_length].tolist()) != prompt.token_ids:
                raise EpisodeExecutionError("HF generation changed the rendered input prefix")
            suffix = tuple(int(t) for t in sequence[prefix_length:].tolist())
            if len(output.scores) != len(suffix):
                raise EpisodeExecutionError(
                    "HF generation score rows do not align with generated tokens"
                )
            logprobs = tuple(
                float(torch.log_softmax(logits[0].float(), dim=-1)[token].item())
                for logits, token in zip(output.scores, suffix)
            )
        eos = generation_eos_ids(self.model, self.tokenizer)
        stopped = bool(suffix and suffix[-1] in eos)
        return Generation(
            suffix,
            logprobs,
            self.actor_version,
            raw_text=self.tokenizer.decode(
                list(suffix), skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
            finish_reason="stop" if stopped else "length",
            stop_reason=suffix[-1] if stopped else None,
            sampling=dict(sampling),
            elapsed_seconds=time.perf_counter() - started,
            backend="transformers",
            backend_version=importlib.metadata.version("transformers"),
            logprob_convention="processed_sampling"
            if temperature > 0
            else "model_distribution_greedy_diagnostic",
            adapter_route=f"in-process-policy-{self.actor_version}",
            prompt_token_ids=prompt.token_ids,
        )

    async def generate_batch(self, requests):
        """Compatibility fallback; the vLLM backend implements actual batching."""
        return [
            await self.generate(request_id, prompt, sampling)
            for request_id, prompt, sampling in requests
        ]

    def backend_info(self):
        try:
            installed = importlib.metadata.version("transformers")
        except importlib.metadata.PackageNotFoundError:
            installed = None
        return {
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "backend_version": installed,
            "fallback_reason": self.fallback_reason,
            "actor_version": self.actor_version,
            "active_rollout_version": self.actor_version,
            "active_adapter_route": f"in-process-policy-{self.actor_version}",
            "active_policy_version": self.actor_version,
            "active_adapter_identity": f"in-process-policy-{self.actor_version}",
            "logprob_convention": "processed_sampling",
            "separate_rollout_model": False,
            "strict_replay_forward": "exact_sampled_prefix_no_kv_cache",
            "differentiable_replay_memory": "outer_nonreentrant_checkpoint_per_prefix",
        }

    async def synchronize(self, policy_version, *, force=False):
        """HF generation shares the trainer model; no separate weights are loaded."""
        if type(policy_version) is not int or policy_version != self.actor_version:
            raise EpisodeExecutionError("HF synchronization version differs from the trainer actor")
        return {
            **self.backend_info(),
            "synchronization": "shared_model_no_copy",
            "same_weight_reload": False,
            "force_requested": bool(force),
            "parameter_update_executed_by_sync": False,
        }

    async def close(self):
        """No owned serving process exists for the HF backend."""
        return None

    async def option_likelihood(
        self, request_id: str, prompt: Rendered, option: str
    ) -> OptionLikelihood:
        import torch

        suffix = contextual_suffix_token_ids(self.tokenizer, prompt.token_ids, option)
        full = prompt.token_ids + suffix
        self.model.eval()
        with torch.inference_mode():
            output = self.model(**self._inputs(prompt, full), use_cache=False)
            # Logit row t predicts input token t+1.  Read ONLY the appended
            # option's rows, including all label tokens rather than their mean.
            start = len(prompt.token_ids) - 1
            rows = output.logits[0, start : start + len(suffix)].float()
            labels = torch.tensor(suffix, dtype=torch.long, device=rows.device)
            selected = torch.log_softmax(rows, dim=-1).gather(1, labels[:, None])
            value = float(selected.double().sum().item())
        return OptionLikelihood(value, self.actor_version)

    async def tagged_answer_option_scores(
        self,
        request_id: str,
        prompt: Rendered,
        generation: Generation,
        labels: Sequence[str],
        sampling: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Read answer-completion likelihoods at this condition's sampled slot.

        The original multimodal render is extended with the untouched sampled
        summary/tag prefix and candidate answer-block completion tokens. A
        fixed opening-tag tail is included when its token merges with the
        label, followed by the candidate label and original closing delimiter.
        Only these rows are evaluated; summary likelihoods and behavior logprobs
        are never used as candidate scores. VLLMBackend inherits this frozen
        trainer-model read, with its generation's actor version checked here.
        """
        import math
        import torch
        from api_pipeline.tagged_scoring import (
            TaggedAnswerScoringError,
            extract_tagged_answer_prefix,
            tagged_label_support,
            tagged_option_token_ids,
            tagged_score_sampling,
        )

        labels = tuple(labels)
        if generation.actor_version != self.actor_version:
            raise EpisodeExecutionError(
                "tagged answer scoring actor differs from the sampled generation"
            )
        effective = tagged_score_sampling(sampling, generation.sampling, labels)
        temperature = float(effective["temperature"])
        convention = (
            "processed_sampling" if temperature > 0 else "model_distribution_greedy_diagnostic"
        )
        if generation.logprob_convention != convention:
            raise EpisodeExecutionError("tagged generation has an incompatible sampling convention")
        prefix = extract_tagged_answer_prefix(
            self.tokenizer,
            prompt,
            generation,
            labels,
            eos_ids=generation_eos_ids(self.model, self.tokenizer),
        )
        tokenization_sources = {}
        candidates = tagged_option_token_ids(
            self.tokenizer, prompt, prefix, labels, tokenization_sources=tokenization_sources
        )
        maximum = effective["max_tokens"]
        for label, suffix in candidates.items():
            if maximum is not None and len(prefix["prefix_token_ids"]) + len(suffix) > maximum:
                raise TaggedAnswerScoringError(
                    "candidate answer completion exceeds the generation max_tokens limit: "
                    + repr(label)
                )
        base_ids = prompt.token_ids + prefix["prefix_token_ids"]
        prepare = getattr(self.model, "prepare_inputs_for_generation", None)
        if not callable(prepare):
            raise EpisodeExecutionError(
                "tagged answer scoring requires generation input preparation"
            )
        self.model.eval()

        # OPTIMIZE(O-1): one forward per distinct continuation prefix.
        # The scored logits at position len(base_ids)+k depend, under causal
        # attention, only on base_ids plus the first k continuation tokens.
        # Previously every candidate label re-ran offset 0 over the identical
        # `base_ids` sequence, i.e. len(candidates) identical full prefills per
        # condition. With single-token labels that is 4x redundant prefill.
        # The cached tensor is the exact same model output, and every
        # downstream step (grammar mask, temperature, log_softmax, gather) is a
        # pure per-label function of it, so results are bit-identical.
        # Cache scope is one call, i.e. one condition, so memory is bounded by
        # sum(len(suffix) for suffix in candidates.values()) logit vectors.
        prefix_logits: dict[tuple[int, ...], "torch.Tensor"] = {}

        def scored_logits(continuation: tuple[int, ...]):
            """Cached next-token logits after base_ids + continuation."""
            cached = prefix_logits.get(continuation)
            if cached is not None:
                return cached
            inputs = self._inputs(prompt, base_ids + continuation)
            prepared = prepare(
                **inputs,
                use_cache=False,
                cache_position=torch.arange(inputs["input_ids"].shape[-1], device=self.device),
                logits_to_keep=1,
            )
            prepared.update(use_cache=False, logits_to_keep=1, return_dict=True)
            computed = self.model(**prepared).logits[0, -1].float()
            prefix_logits[continuation] = computed
            return computed

        likelihoods = {}
        with torch.inference_mode():
            for label, suffix in candidates.items():
                support = tagged_label_support(
                    self.tokenizer,
                    self.model.config.vocab_size,
                    prefix["prefix_token_ids"],
                    suffix,
                    effective["constraint"],
                )
                values = []
                for offset, token in enumerate(suffix):
                    # Same forward shape as sampling this completion token;
                    # no summary likelihoods or post-answer conditioning.
                    logits = scored_logits(suffix[:offset])
                    if support is not None:
                        logits = logits.masked_fill(
                            ~support[offset].to(logits.device), float("-inf")
                        )
                    if temperature > 0 and temperature != 1:
                        logits = logits / temperature
                    value = float(torch.log_softmax(logits, dim=-1)[token].item())
                    if not math.isfinite(value):
                        raise FloatingPointError(
                            "nonfinite full-support tagged answer completion likelihood"
                        )
                    values.append(value)
                likelihoods[label] = math.fsum(values)
        return {
            **prefix,
            "log_likelihoods": likelihoods,
            "actor_version": self.actor_version,
            "option_token_ids": candidates,
            "request_id": request_id,
            "selected_label_candidate_token_ids": candidates[prefix["selected_label"]],
            "selected_label_tokenization_matches_sample": (
                candidates[prefix["selected_label"]]
                == prefix["sampled_candidate_completion_token_ids"]
                if prefix["sampled_candidate_completion_token_ids"] is not None
                else None
            ),
            "sampled_tokenization_comparison_scope": "candidate_answer_block_completion",
            "label_tokenization_convention": "verified_token_continuation_after_exact_sampled_prefix",
            "option_tokenization_sources": tokenization_sources,
            "label_probability_event": "complete_candidate_answer_token_sequence_not_tokenization_marginal",
            "score_convention": ("grammar_masked_" if effective["constraint"] is not None else "")
            + (
                "model_conditional_answer_completion_log_likelihood"
                if temperature == 0
                else "processed_sampling_answer_completion_log_likelihood"
            ),
            "score_temperature": 1.0 if temperature == 0 else temperature,
            "generation_temperature": temperature,
            "score_scope": "candidate_answer_block_completion_tokens_only",
            "scoring_backend": "transformers_exact_uncached_prefix",
            "source_generation_backend": generation.backend,
            "source_generation_adapter_route": generation.adapter_route,
            "candidate_normalization": "caller_normalizes_log_likelihoods_across_supplied_labels",
            "constraint": effective["constraint"],
        }

    def decode(self, tokens: Sequence[int]) -> str:
        return decode_action(
            self.tokenizer,
            tokens,
            eos_ids=generation_eos_ids(getattr(self, "model", None), self.tokenizer),
        )
