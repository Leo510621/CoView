"""Qwen-VL language-LoRA training with explicit generation/replay boundaries.

The pretrained base and vision parameters remain frozen. All checkpoint and
optimizer comparisons use actual tensor values. Evidence selection is delegated
to the frozen local 72B worker through RegionHelper.
Phase 1 adds explicit BF16 placement and a decoupled trajectory correction for
the separate vLLM generator; this does not assert numerical engine equality.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .debug import emit, require, scope


def cpu_tensors(values):
    return {name: value.detach().cpu().clone() for name, value in values.items()}


def trainable_parameters(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def training_mode(model):
    # Non-reentrant checkpointing reduces activation memory. Every dropout is
    # explicitly zero, so the training forward remains the same raw policy.
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


class QwenProcessor:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        if (
            "Qwen" not in type(wrapped).__name__
            or getattr(wrapped, "image_processor", None) is None
        ):
            raise ValueError("Qwen LoRA requires the cached Qwen-VL processor")
        if "Fast" in type(wrapped.image_processor).__name__:
            raise ValueError(
                "Qwen evidence reconstruction requires the explicitly requested slow image processor"
            )
        if not getattr(wrapped.tokenizer, "is_fast", False) or not hasattr(
            wrapped.tokenizer, "backend_tokenizer"
        ):
            raise ValueError(
                "Qwen checkpoint serialization requires the explicitly requested fast text tokenizer"
            )
        # Qwen's own patch rounding is preserved and recorded, identically for
        # every condition. The explicit runtime cap may include a larger local
        # candidate sheet; source and evidence-crop pixels remain untouched.
        processor_config = json.loads(json.dumps(wrapped.image_processor.to_dict()))
        emit(
            "debug_training_processor",
            output={
                "profile": "native_Qwen_VL_explicit_image_bounds",
                "image_max_pixels": wrapped.image_processor.max_pixels,
                "processor_class": type(wrapped).__name__,
                "image_processor": processor_config,
                "image_processor_class": type(wrapped.image_processor).__name__,
                "use_fast_requested": False,
                "tokenizer_class": type(wrapped.tokenizer).__name__,
                "text_use_fast_requested": True,
                "text_tokenizer_is_fast": wrapped.tokenizer.is_fast,
                "assistant_template_modified": False,
            },
        )

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def __call__(self, *args, **kwargs):
        return self.wrapped(*args, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        from .live_training import normalize_messages

        return self.wrapped.apply_chat_template(normalize_messages(messages), **kwargs)


def make_processor(path, *, image_max_pixels=None):
    from transformers import AutoProcessor, AutoTokenizer
    from .processor_profile import (
        SMALL_POLICY_MAX_PIXELS,
        apply_small_policy_image_profile,
        small_policy_image_kwargs,
    )

    maximum = SMALL_POLICY_MAX_PIXELS if image_max_pixels is None else image_max_pixels
    processor = AutoProcessor.from_pretrained(
        str(path), local_files_only=True, **small_policy_image_kwargs(max_pixels=maximum)
    )
    profile_override = apply_small_policy_image_profile(
        processor.image_processor, max_pixels=maximum
    )
    emit(
        "debug_runtime_image_profile_override",
        input={"processor_source": str(path)},
        output=profile_override,
    )
    # use_fast=False on AutoProcessor affects text as well as image components.
    # Keep native slow image processing but explicitly use serializable fast text
    # tokenization for identical initial/SFT/GRPO checkpoint comparisons.
    processor.tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, use_fast=True
    )
    return QwenProcessor(processor)


def make_model(args, adapter_path=None):
    from transformers import AutoModelForImageTextToText
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if adapter_path:
        from .adapter_compatibility import validate_adapter_metadata

        emit(
            "debug_adapter_compatibility",
            output=validate_adapter_metadata(
                adapter_path, args.model, expected_rank=args.lora_rank
            ),
        )
    processor_source = adapter_path or args.model
    image_max_pixels = (getattr(args, "vllm", None) or {}).get("image_max_pixels")
    processor = make_processor(processor_source, image_max_pixels=image_max_pixels)
    if adapter_path:
        base_processor = make_processor(args.model, image_max_pixels=image_max_pixels)
        if (
            processor.tokenizer.get_vocab() != base_processor.tokenizer.get_vocab()
            or processor.tokenizer.special_tokens_map != base_processor.tokenizer.special_tokens_map
            or processor.chat_template != base_processor.chat_template
            or processor.image_processor.to_dict() != base_processor.image_processor.to_dict()
        ):
            raise ValueError(
                "adapter tokenizer, chat template or image processor differs from the configured base"
            )
        del base_processor
    precision = getattr(args, "model_precision", "bf16")
    if precision not in {"bf16", "fp32"}:
        raise ValueError("model precision must be explicitly bf16 or fp32")
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    load_options = {}
    if getattr(args, "model_parallel", False):
        if not args.device.startswith("cuda") or torch.cuda.device_count() != 2:
            raise ValueError("the bounded model-parallel profile requires exactly two CUDA GPUs")
        memory = getattr(args, "hardware", {}).get("max_memory_gib", 21)
        load_options = {
            "device_map": "balanced",
            "max_memory": {0: f"{memory}GiB", 1: f"{memory}GiB"},
        }
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=dtype,
        attn_implementation=args.attention,
        low_cpu_mem_usage=True,
        **load_options,
    )
    if not load_options:
        model = model.to(args.device)
    if any(
        parameter.device.type != "cuda" for parameter in model.parameters()
    ) and args.device.startswith("cuda"):
        raise ValueError(
            "all model parameters must reside on the authorized CUDA GPUs; no CPU/disk offload"
        )
    if adapter_path:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=True,
            autocast_adapter_dtype=True,
            local_files_only=True,
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_rank,
                lora_alpha=2 * args.lora_rank,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
            ),
        )
    for name, parameter in model.named_parameters():
        train = "lora_" in name and not any(part in name.lower() for part in ("visual", "vision"))
        parameter.requires_grad_(train)
        if train:
            parameter.data = parameter.data.to(torch.float32)
    if not trainable_parameters(model):
        raise ValueError("no language LoRA parameters found")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        config = getattr(module, "config", None)
        if config is not None and hasattr(config, "attention_dropout"):
            config.attention_dropout = 0.0
    # Pin the actual sampling distribution. Temperature/top-p/top-k are also
    # submitted explicitly by the shared rollout executor.
    generation = model.generation_config
    for name, value in {
        "use_cache": False,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "num_beams": 1,
        "min_length": 0,
        "min_new_tokens": None,
        "forced_bos_token_id": None,
        "forced_eos_token_id": None,
        "suppress_tokens": None,
        "begin_suppress_tokens": None,
        "min_p": None,
        "typical_p": 1.0,
        "epsilon_cutoff": 0.0,
        "eta_cutoff": 0.0,
        "renormalize_logits": False,
    }.items():
        setattr(generation, name, value)
    model.eval()
    return model, processor


def optimizer_state(optimizer, parameters):
    result = {}
    for name, parameter in parameters.items():
        state = optimizer.state.get(parameter, {})
        result[name] = {
            key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
            for key, value in state.items()
        }
    return result


def optimizer_groups(optimizer, parameters):
    names = {id(value): name for name, value in parameters.items()}
    fields = (
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "amsgrad",
        "maximize",
        "foreach",
        "fused",
        "capturable",
        "differentiable",
    )
    return [
        {
            "parameter_names": [names[id(value)] for value in group["params"]],
            **{field: group[field] for field in fields if field in group},
        }
        for group in optimizer.param_groups
    ]


def make_optimizer(parameters, learning_rate, *, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    if (
        type(learning_rate) not in (int, float)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps <= 0
        or type(weight_decay) not in (int, float)
        or not math.isfinite(weight_decay)
        or weight_decay < 0
        or not isinstance(betas, (tuple, list))
        or len(betas) != 2
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1
            for value in betas
        )
    ):
        raise ValueError(
            "AdamW requires finite positive learning rate/epsilon, nonnegative weight decay and betas in [0,1)"
        )
    return torch.optim.AdamW(
        list(parameters.values()),
        lr=learning_rate,
        betas=tuple(betas),
        eps=eps,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )


def finish_step(
    model,
    optimizer,
    before,
    optimizer_before,
    *,
    root,
    stage,
    step,
    loss,
    selected_group_id=None,
    optimizer_reset=False,
    max_grad_norm=1.0,
    retain_evidence=True,
):
    from .live_training import gradients

    if (
        type(max_grad_norm) not in (int, float)
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
        or type(retain_evidence) is not bool
        or not math.isfinite(float(loss))
    ):
        raise ValueError(
            "optimizer step requires finite loss/positive gradient bound and explicit boolean evidence policy"
        )
    parameters = trainable_parameters(model)
    if set(parameters) != set(before):
        raise ValueError("optimizer trainable parameter membership changed")
    stats = gradients(model)
    if not stats["finite"] or not stats["tensors"]:
        raise ValueError("nonfinite or absent adapter gradients")
    unclipped = (
        cpu_tensors(
            {name: value.grad for name, value in parameters.items() if value.grad is not None}
        )
        if retain_evidence
        else None
    )
    norm = float(
        torch.nn.utils.clip_grad_norm_(
            list(parameters.values()), max_grad_norm, error_if_nonfinite=True
        )
    )
    applied = (
        cpu_tensors(
            {name: value.grad for name, value in parameters.items() if value.grad is not None}
        )
        if retain_evidence
        else None
    )
    optimizer.step()
    changed, maximum = 0, 0.0
    for name, parameter in parameters.items():
        value = parameter.detach()
        if not bool(torch.isfinite(value).all()):
            raise ValueError("optimizer produced nonfinite trainable parameters")
        difference = value - before[name].to(value.device)
        changed += int(torch.count_nonzero(difference))
        maximum = max(maximum, float(difference.abs().max()))
    for state in optimizer.state.values():
        if any(
            isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all())
            for value in state.values()
        ):
            raise ValueError("optimizer produced nonfinite persistent moments")
    artifact = None
    if retain_evidence:
        after = cpu_tensors(parameters)
        artifact = Path(root) / "steps" / f"{stage}-{step:04d}.pt"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "stage": stage,
                "step": step,
                "parameter_before": before,
                "gradient_unclipped": unclipped,
                "gradient_applied": applied,
                "parameter_after": after,
                "optimizer_before": optimizer_before,
                "optimizer_after": optimizer_state(optimizer, parameters),
                "optimizer_groups": optimizer_groups(optimizer, parameters),
                "optimizer_reset": optimizer_reset,
                "clip_max_norm": max_grad_norm,
                "measured_global_grad_norm": norm,
                "loss": float(loss),
                "selected_group_id": selected_group_id,
            },
            artifact,
        )
    result = {
        "step": step,
        "loss": float(loss),
        "gradient_norm": norm,
        "changed_elements": changed,
        "max_absolute_change": maximum,
        "optimizer_state_entries": len(optimizer.state),
        "artifact": str(artifact) if artifact is not None else None,
        "selected_group_id": selected_group_id,
        "optimizer_reset": optimizer_reset,
        "all_adapter_gradients_saved": retain_evidence,
        "clip_max_norm": max_grad_norm,
        "finite_parameters_and_moments": True,
        "update_evidence_retained": retain_evidence,
        "nonzero_update_observed": changed > 0,
    }
    emit("debug_" + stage + "_optimizer", output=result)
    require(
        "debug_" + stage + "_finite_update",
        {
            "finite_gradient_norm": math.isfinite(norm),
            "finite_parameters_and_persistent_moments": True,
        },
        output=result,
    )
    optimizer.zero_grad(set_to_none=True)
    return result


def save_adapter(model, processor, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path, safe_serialization=True)
    processor.save_pretrained(path)
    state = cpu_tensors(trainable_parameters(model))
    torch.save(state, path / "trainable-state.pt")
    emit(
        "debug_checkpoint_save",
        output={
            "directory": str(path),
            "trainable_state": str(path / "trainable-state.pt"),
            "adapter_only": True,
            "state_tensors": len(state),
            "base_weights_copied": False,
        },
    )
    return state


def _answer_image_layout(extra):
    """Validate source-tile provenance separately from processed image count.

    Current tiled trajectories merge all local tiles into one physical image.
    Historical trajectories without merged-layout metadata retain their old
    separate-crop interpretation; they are never silently converted here.
    """
    from collab_vlm.research_plan.multi_local import MAX_LOCAL_TILES, PROTOCOL_VERSION

    merged_layout = "single_spatial_composite_unselected_pixels_black"
    merged_protocols = {"tiles_v6_merged_local_tagged_answer", PROTOCOL_VERSION}
    merged = (
        "local_image_layout" in extra
        or "local_image_count" in extra
        or extra.get("protocol") in merged_protocols
    )
    if merged or "local_crop_count" in extra:
        local_count = extra.get("local_crop_count")
        no_collaboration = extra.get("no_collaboration")
        if type(local_count) is not int or local_count < 1:
            raise ValueError("answer replay requires a positive recorded local crop count")
        if type(no_collaboration) is not bool:
            raise ValueError("answer replay requires an explicit collaboration branch boolean")
        if merged:
            if extra.get("local_image_layout") != merged_layout:
                raise ValueError("merged answer replay requires its recorded spatial image layout")
            if type(extra.get("local_image_count")) is not int or extra["local_image_count"] != 1:
                raise ValueError("merged answer replay requires exactly one local image")
            if local_count > MAX_LOCAL_TILES:
                raise ValueError("merged answer replay exceeds the recorded local tile limit")
            local_images = 1
        else:
            local_images = local_count
        expected = local_images + int(not no_collaboration)
        if (
            type(extra.get("answer_image_count")) is not int
            or extra["answer_image_count"] != expected
        ):
            raise ValueError("recorded answer image count differs from local/remote branch")
        return {
            "local_crop_count": local_count,
            "local_image_count": local_images,
            "remote_image_count": int(not no_collaboration),
            "answer_image_count": expected,
            "local_image_layout": merged_layout if merged else "legacy_separate_local_crops",
        }
    # Original single-local protocol always included one collaborator crop.
    return {
        "local_crop_count": 1,
        "local_image_count": 1,
        "remote_image_count": 1,
        "answer_image_count": 2,
        "local_image_layout": "legacy_single_local_crop",
    }


def stage_response_logprobs(model, item, device, *, log=False, sampling=None):
    """Replay each action under the exact multimodal context that sampled it.

    A local-only planner request is a different processor invocation from the
    subsequent evidence-crop answer. Reencoding both as one long input can change
    BF16 logits even when the text prefix is identical. HF additionally needs
    each original prefix length, as measured on the retained real trajectories.
    Both assistant spans still contribute to the same joint policy loss.
    """
    from .live_training import log_inputs, response_logprobs, tensor_inputs

    c, t, a = (item.extra[key] for key in ("contract_tokens", "tool_tokens", "answer_tokens"))
    if any(type(value) is not int or value < 0 for value in (c, t, a)) or c == 0:
        raise ValueError("invalid joint action span lengths")
    if len(item.response_ids) != c + t + a or item.mask != [1] * c + [0] * t + [1] * a:
        raise ValueError("exact joint action mask and span lengths are required")
    if getattr(item, "planner_inputs", None) is None:
        raise ValueError("exact original planner inputs are required")
    planner = tensor_inputs(item.planner_inputs, device)
    answer = tensor_inputs(item.inputs, device)
    # TWO INDEPENDENT CONTEXTS. The planner context is its own prompt plus the
    # sampled contract. The answer context is the crop-only prompt (stored as the
    # masked `tool` span) plus the sampled answer; it does NOT contain the
    # planner prompt or the contract, so a shared prefix is now a violation.
    expected_planner = item.prompt_ids + item.response_ids[:c]
    expected_answer = item.response_ids[c:]
    if (
        planner["input_ids"].shape != (1, len(expected_planner))
        or planner["input_ids"][0].tolist() != expected_planner
    ):
        raise ValueError("planner replay changed the exact sampled token prefix")
    # A request-only trajectory (a == 0) has no answer stage, so there is no
    # second context to validate:  is then the planner's own.
    if a:
        if (
            answer["input_ids"].shape != (1, len(expected_answer))
            or answer["input_ids"][0].tolist() != expected_answer
        ):
            raise ValueError("answer replay changed the exact sampled answer context")
        if expected_answer[: len(item.prompt_ids)] == item.prompt_ids:
            raise ValueError("the answer replay context still carries the planner prompt")
    answer_layout = _answer_image_layout(item.extra) if a else None
    if any(
        key in inputs for inputs in (planner, answer) for key in ("image_grid_thw", "pixel_values")
    ):
        grid = planner.get("image_grid_thw")
        planner_image_count = item.extra.get("planner_image_count", 1)
        if type(planner_image_count) is not int or planner_image_count not in (1, 2):
            raise ValueError("planner replay requires its recorded local-only image layout")
        if (
            item.extra.get("planner_input_layout") == "equal_tile_sheet_only"
            and planner_image_count != 1
        ):
            raise ValueError("tile-sheet-only planner replay requires exactly one image")
        if planner_image_count == 2 and item.extra.get("planner_input_layout") not in {
            "full_local_plus_candidate_sheet",
            "full_local_plus_equal_tile_sheet",
        }:
            raise ValueError(
                "two-image planner replay requires the explicit local candidate-sheet layout"
            )
        if (
            grid is None
            or grid.ndim != 2
            or grid.shape[0] != planner_image_count
            or "pixel_values" not in planner
        ):
            raise ValueError("planner replay image count differs from its exact sampled context")
        if a:
            answer_grid = answer.get("image_grid_thw")
            expected_count = answer_layout["answer_image_count"]
            if answer_grid is None or answer_grid.shape != (expected_count, grid.shape[1]):
                raise ValueError(
                    "answer replay image count differs from the selected evidence crops"
                )
            # Both stages must retain their own processed pixels. Pixel
            # EQUALITY is deliberately NOT used as a leak criterion: two legal
            # crops of uniform or repeated content can be identical, so equality
            # proves nothing. The real guarantees are the recorded stage-specific image count,
            # the independent token context checked above, and the exact crop
            # source-rectangle validation recorded at retrieval time.
            local_pixels = planner.get("pixel_values")
            answer_pixels = answer.get("pixel_values")
            if local_pixels is None or answer_pixels is None:
                raise ValueError("both stages must retain their processed pixels")
    if log:
        log_inputs(
            "debug_grpo_planner_stage_inputs",
            planner,
            prompt_length=len(item.prompt_ids),
            active_response_tokens=c,
            remote_pixels_visible=False,
            image_count=item.extra.get("planner_image_count", 1),
            planner_input_layout=item.extra.get("planner_input_layout", "full_local_only"),
        )
        if a:
            log_inputs(
                "debug_grpo_answer_stage_inputs",
                answer,
                prompt_length=t,
                active_response_tokens=a,
                independent_answer_context=True,
                image_count=int(answer["image_grid_thw"].shape[0])
                if "image_grid_thw" in answer
                else None,
                **answer_layout,
                no_collaboration=item.extra.get("no_collaboration", False),
            )
    generated_backend = item.extra.get("generation", {}).get("contract", {}).get("backend")
    if generated_backend == "transformers":
        from collab_vlm.research_plan.inference import exact_prefix_response_logprobs

        read_probabilities = exact_prefix_response_logprobs
        item.extra["probability_replay_forward"] = "exact_sampled_prefix_no_kv_cache"
    else:
        # The vLLM path retains a full-stage PyTorch reference plus explicit
        # trajectory importance correction; it does not claim engine equality.
        read_probabilities = response_logprobs
        item.extra["probability_replay_forward"] = "full_stage_pytorch_reference"
    generation = item.extra.get("generation", {})

    def stage_sampling(stage):
        recorded = (generation.get(stage) or {}).get("sampling", {})
        current = {
            key: recorded[key] for key in ("temperature", "top_p", "top_k") if key in recorded
        }
        current.update(sampling or {})
        # Bound to the module constant, not a frozen literal: a protocol
        # version bump must not silently disable this guard.
        from collab_vlm.research_plan.multi_local import PROTOCOL_VERSION as _TILES

        if item.extra.get("protocol") in {"tiles_v3", _TILES} and not recorded.get("constraint"):
            raise ValueError("tiled-protocol replay is missing its sampled action grammar")
        if recorded.get("constraint") is not None:
            for key in ("temperature", "top_p", "top_k"):
                if key in current and current[key] != recorded.get(key, current[key]):
                    raise ValueError(
                        "replay sampling differs from the constrained behavior distribution"
                    )
            current["constraint"] = recorded["constraint"]
        return current

    contract = read_probabilities(
        model, planner, len(item.prompt_ids), c, sampling=stage_sampling("contract")
    )
    context = contract.new_zeros(t)
    if a:
        # Offset t, not prompt+c+t: the answer context starts at its own prompt.
        final = read_probabilities(model, answer, t, a, sampling=stage_sampling("answer"))
    else:
        if t:
            raise ValueError("a request-only trajectory cannot contain tool context")
        final = contract.new_zeros(0)
    return torch.cat((contract, context, final.to(contract.device)))


def _sampled_replay_reading(current, sampled, item, limits):
    """Report and strictly check the actual behavior-policy denominator."""
    c, t, a = (item.extra[key] for key in ("contract_tokens", "tool_tokens", "answer_tokens"))
    if current.shape != sampled.shape or current.ndim != 1 or current.numel() != c + t + a:
        raise ValueError("sampled and replayed joint log probabilities do not align")
    difference = (current.detach() - sampled).abs()
    contract_error = float(difference[:c].max())
    answer_error = float(difference[c + t :].max()) if a else 0.0
    finite = bool(torch.isfinite(current).all()) and bool(torch.isfinite(sampled).all())
    checks = {
        "finite_actual_sampled_and_current_logprobs": finite,
        "tool_context_has_no_behavior_action_probability": bool((sampled[c : c + t] == 0).all()),
        "sampled_contract_same_stage_within_strict_tolerance": contract_error
        <= limits.replay_tolerance,
        "sampled_answer_same_stage_within_strict_tolerance": answer_error
        <= limits.replay_tolerance,
    }
    return checks, {
        "contract_max_error": contract_error,
        "answer_max_error": answer_error,
        "max_error": max(contract_error, answer_error),
        "strict_tolerance": limits.replay_tolerance,
        "strict_1e_3_gate_passed": all(checks.values()),
        "old_policy_source": "actual_sampled_generation_logprobs",
        "stage_specific_original_processor_inputs": True,
        "probability_replay_forward": item.extra.get("probability_replay_forward"),
    }


def prepare_policy_reference(backend, item, limits, *, reference=None):
    """Capture a frozen pre-update anchor without changing sampled behavior data.

    Used by both the real trainer and the no-update Phase 1 diagnostic.  HF keeps
    its original strict replay gate. Cross-engine generation uses an explicit
    detached trajectory ratio, never an increased numerical replay tolerance.
    """
    sampling = item.extra.get("sampling")
    if reference is None:
        with torch.no_grad():
            reference = stage_response_logprobs(
                backend.model, item, backend.device, sampling=sampling
            ).detach()
    sampled = torch.tensor(item.old_logprobs, dtype=reference.dtype, device=reference.device)
    checks, reading = _sampled_replay_reading(reference, sampled, item, limits)
    if item.actor_version != backend.actor_version:
        raise ValueError("cannot prepare a PPO reference for a stale rollout")
    if limits.replay_policy == "strict":
        require("debug_sampled_probability_replay", checks, output=reading)
        info = {"policy": "strict", **reading, "importance_weight": 1.0}
    else:
        info_method = getattr(backend, "backend_info", None)
        if not callable(info_method) or info_method().get("actual_backend") != "vllm":
            raise ValueError(
                "trajectory_importance is reserved for the explicit vLLM rollout backend"
            )
        if sampling != {"temperature": 1.0, "top_p": 1.0, "top_k": 0}:
            raise ValueError(
                "cross-engine correction initially requires full-support unit-temperature sampling"
            )
        from .policy_correction import trajectory_importance

        info = trajectory_importance(
            reference.detach().cpu().tolist(), item.old_logprobs, item.mask
        )
        info.update(
            {
                "strict_engine_replay": reading,
                "actor_version": item.actor_version,
                "same_stage_contexts": True,
            }
        )
        item.extra["policy_reference_logprobs"] = reference.detach().cpu().tolist()
        item.extra["policy_reference_actor_version"] = backend.actor_version
        emit("debug_rollout_probability_correction", output=info)
    item.extra["policy_replay"] = info
    return info


def policy_loss_for_trajectory(current, item, advantage, limits):
    from .live_training import clipped_policy_loss

    mask = torch.tensor(item.mask, dtype=current.dtype, device=current.device)
    if limits.replay_policy == "strict":
        old = torch.tensor(item.old_logprobs, dtype=current.dtype, device=current.device)
        info = {"policy": "strict", "importance_weight": 1.0}
    else:
        if item.extra.get("policy_reference_actor_version") != item.actor_version:
            raise ValueError("missing or stale frozen reference for trajectory correction")
        reference = item.extra.get("policy_reference_logprobs")
        from .policy_correction import trajectory_importance

        info = trajectory_importance(reference, item.old_logprobs, item.mask)
        old = torch.tensor(reference, dtype=current.dtype, device=current.device)
    loss = clipped_policy_loss(
        current, old.detach(), mask, float(advantage), clip=limits.clip_range
    )
    # A scalar detached weight applies to both assistant spans. It excludes tool
    # insertions and does not turn the behavior readings into reference readings.
    loss = loss * info["importance_weight"]
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite corrected policy loss; no optimizer step is permitted")
    return loss, info


def group_collaboration_diagnostic(group, advantages=None, sample_std=None):
    """Diagnostic subtraction only; actual training retains every reward component.

    Uses the trainer's float64 sample-standard-deviation normalization. In
    particular, a larger reward component is not labelled a stronger signal
    unless it changes the normalized advantage used by the update.
    """
    rewards = torch.tensor([item.reward for item in group], dtype=torch.float64, device="cpu")
    if rewards.numel() < 2 or not bool(torch.isfinite(rewards).all()):
        raise ValueError("group signal audit requires at least two finite rewards")
    if sample_std is None:
        sample_std = float(rewards.std(unbiased=True))
    if advantages is None:
        advantages = (rewards - rewards.mean()) / (sample_std + 1e-6)
    components = [item.extra.get("reward", {}).get("collaboration_reward") for item in group]
    diagnostic = {
        "diagnostic_only": True,
        "actual_reward_unchanged": True,
        "actual_rewards": rewards.tolist(),
        "actual_advantages": advantages.tolist(),
        "actual_sample_std": sample_std,
        "zero_variance_group": sample_std <= 1e-8,
        "dtype": "torch.float64",
        "standard_deviation_correction": 1,
        "epsilon": 1e-6,
        "collaboration_components": components,
    }
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in components):
        diagnostic.update(
            {"available": False, "reason": "missing_or_nonfinite_collaboration_component"}
        )
        return diagnostic
    without = rewards - torch.tensor(components, dtype=torch.float64, device="cpu")
    without_std = without.std(unbiased=True)
    without_advantages = (without - without.mean()) / (without_std + 1e-6)
    delta = advantages - without_advantages
    diagnostic.update(
        {
            "available": True,
            "rewards_without_collaboration": without.tolist(),
            "sample_std_without_collaboration": float(without_std),
            "advantages_without_collaboration": without_advantages.tolist(),
            "advantage_delta": delta.tolist(),
            "max_abs_advantage_delta": float(delta.abs().max()),
            "advantages_equal_fp64": bool(torch.equal(advantages, without_advantages)),
            "advantages_equal_fp32": bool(
                torch.equal(advantages.float(), without_advantages.float())
            ),
            "positive_collaboration_count": sum(value > 0 for value in components),
            "negative_collaboration_count": sum(value < 0 for value in components),
            "nonzero_collaboration_count": sum(value != 0 for value in components),
        }
    )
    return diagnostic


def update_grpo(
    backend,
    group,
    limits,
    root,
    group_id,
    *,
    optimizer=None,
    step=1,
    retain_evidence=True,
    advantage_batch=None,
):
    from .live_training import group_advantages, log_inputs, tensor_inputs

    if getattr(limits, "planner_credit", "replacement") == "no_remote":
        raise ValueError("no_remote planner credit requires the stage-specific verl actor")
    if type(step) is not int or step < 1 or (optimizer is None and step != 1):
        raise ValueError("a later GRPO step requires the persistent optimizer")
    if limits.replay_tolerance > 1e-3:
        raise ValueError("Qwen actual-sampled replay tolerance cannot exceed 1e-3")
    if any(item.actor_version != backend.actor_version for item in group):
        raise ValueError("stale on-policy actor")
    if advantage_batch is None:
        if len(group) != limits.group_size or len({item.episode_id for item in group}) != 1:
            raise ValueError("GRPO requires one entire same-question group")
        advantages, std = group_advantages([item.reward for item in group])
        collaboration_diagnostic = group_collaboration_diagnostic(group, advantages, std)
        if std <= 1e-8:
            raise ValueError(
                "zero natural reward variance provides no group-relative learning signal"
            )
    else:
        from .live_training import gdpo_group_components, gdpo_batch_advantages

        if advantage_batch.get("mode") != "gdpo_two_channel" or len(group) % limits.group_size:
            raise ValueError(
                "GDPO update requires complete same-question groups and named normalization"
            )
        chunks = [
            group[start : start + limits.group_size]
            for start in range(0, len(group), limits.group_size)
        ]
        saved_components = advantage_batch["groups"]
        if len(chunks) != len(saved_components):
            raise ValueError("GDPO trajectory groups differ from the recorded advantage batch")
        # Independently reconstruct advantages from the actual rollout reward
        # components before any backward/optimizer action. The inputs to replay,
        # behavior LP denominators and action masks remain the original ones.
        actual_components = [
            gdpo_group_components(
                chunk,
                variance_floor=advantage_batch["variance_floor"],
                task_weight=record["task_weight"],
                collaboration_weight=record["collaboration_weight"],
            )
            for chunk, record in zip(chunks, saved_components)
        ]
        actual_advantages, actual_batch = gdpo_batch_advantages(
            actual_components, variance_floor=advantage_batch["variance_floor"]
        )
        if actual_batch != advantage_batch or not actual_batch["usable_signal"]:
            raise ValueError("GDPO advantage batch is stale, inconsistent or has no signal")
        advantages = torch.tensor(actual_advantages, dtype=torch.float64, device="cpu")
        std = actual_batch["batch_statistics"]["sample_std"]
        collaboration_diagnostic = actual_batch
    emit("debug_grpo_collaboration_signal", group_id=group_id, output=collaboration_diagnostic)
    model = backend.model
    parameters = trainable_parameters(model)
    settings = {
        "betas": (getattr(limits, "adam_beta1", 0.9), getattr(limits, "adam_beta2", 0.999)),
        "eps": getattr(limits, "adam_eps", 1e-8),
        "weight_decay": getattr(limits, "weight_decay", 0.0),
    }
    sampling = {
        name: getattr(limits, name, default)
        for name, default in (("temperature", 1.0), ("top_p", 1.0), ("top_k", 0))
    }
    owns_optimizer = optimizer is None
    if optimizer is None:
        optimizer = make_optimizer(parameters, limits.grpo_learning_rate, **settings)
    actual_parameters = [value for row in optimizer.param_groups for value in row["params"]]
    if len(actual_parameters) != len(parameters) or {id(value) for value in actual_parameters} != {
        id(value) for value in parameters.values()
    }:
        raise ValueError(
            "persistent optimizer does not own exactly the current trainable parameters"
        )
    if any(
        float(optimizer.state.get(value, {}).get("step", 0)) != step - 1
        for value in actual_parameters
    ):
        raise ValueError("persistent AdamW step/moment chain is discontinuous")
    if any(
        row.get("lr") != limits.grpo_learning_rate
        or row.get("betas") != settings["betas"]
        or row.get("eps") != settings["eps"]
        or row.get("weight_decay") != settings["weight_decay"]
        or row.get("foreach") is not False
        or row.get("fused") is not False
        or row.get("maximize") is not False
        or row.get("amsgrad") is not False
        for row in optimizer.param_groups
    ):
        raise ValueError("persistent AdamW settings differ from the configured GRPO optimizer")
    if type(retain_evidence) is not bool:
        raise ValueError("retain_evidence must be an explicit boolean")
    before = (
        cpu_tensors(parameters)
        if retain_evidence
        else {name: value.detach().clone() for name, value in parameters.items()}
    )
    training_mode(model)
    # Validate the complete sampled group before any gradient accumulation or
    # optimizer mutation. The denominator remains the actual generation reading;
    # a newly recomputed distribution is never substituted for behavior policy.
    replayed, generated_errors = [], []
    for index, item in enumerate(group):
        with torch.no_grad():
            old_full = stage_response_logprobs(
                model, item, backend.device, sampling=sampling
            ).detach()
        sampled = torch.tensor(item.old_logprobs, dtype=torch.float32, device=old_full.device)
        mask = torch.tensor(item.mask, dtype=torch.float32, device=old_full.device)
        checks, reading = _sampled_replay_reading(old_full, sampled, item, limits)
        correction = prepare_policy_reference(backend, item, limits, reference=old_full)
        generated_errors.append(reading["max_error"])
        replayed.append(old_full.cpu())
        require(
            "debug_sampled_probability_replay",
            (
                checks
                if limits.replay_policy == "strict"
                else {
                    "finite_actual_sampled_and_current_logprobs": checks[
                        "finite_actual_sampled_and_current_logprobs"
                    ],
                    "tool_context_has_no_behavior_action_probability": checks[
                        "tool_context_has_no_behavior_action_probability"
                    ],
                    "explicit_finite_trajectory_correction": math.isfinite(
                        correction["importance_weight"]
                    ),
                }
            ),
            group_id=group_id,
            rollout_id=item.extra["rollout_id"],
            input={
                "sampled_generation_logprobs": sampled.cpu().numpy(),
                "mask": mask.cpu().numpy(),
            },
            output={
                "raw_teacher_forced_old_logprobs": old_full.cpu().numpy(),
                **reading,
                "actor_version": backend.actor_version,
            },
        )
        del old_full, sampled, mask
    require(
        "debug_proximal_actor_frozen",
        {
            "all_trainable_tensors_unchanged_during_old_reads": all(
                torch.equal(before[name], value.detach().to(before[name].device))
                for name, value in parameters.items()
            )
        },
        group_id=group_id,
        output={"actor_version": backend.actor_version},
    )
    prior = optimizer_state(optimizer, parameters) if retain_evidence else None
    optimizer.zero_grad(set_to_none=True)
    losses, errors, derivatives = [], [], []
    for item, advantage, replayed_cpu in zip(group, advantages, replayed):
        with scope(group_id=group_id, rollout_id=item.extra["rollout_id"]):
            inputs = tensor_inputs(item.inputs, backend.device)
            log_inputs("debug_grpo_inputs", inputs)
            current = stage_response_logprobs(
                model, item, backend.device, log=True, sampling=sampling
            )
            current.retain_grad()
            old = torch.tensor(item.old_logprobs, dtype=current.dtype, device=current.device)
            mask = torch.tensor(item.mask, dtype=torch.float32, device=current.device)
            c, t, a = (
                item.extra[key] for key in ("contract_tokens", "tool_tokens", "answer_tokens")
            )
            checks, reading = _sampled_replay_reading(current, old, item, limits)
            if limits.replay_policy != "strict":
                checks = {
                    name: value for name, value in checks.items() if "strict_tolerance" not in name
                }
            generated_errors.append(reading["max_error"])
            error = float(((current.detach() - replayed_cpu.to(current.device)).abs() * mask).max())
            require(
                "debug_old_logprob_replay",
                {
                    **checks,
                    "preflight_and_differentiable_replay_within_strict_tolerance": error
                    <= limits.replay_tolerance,
                    "exact_joint_mask": item.mask == [1] * c + [0] * t + [1] * a,
                    # Two independent contexts: the retained answer inputs hold
                    # the two-crop context plus the sampled answer, never the
                    # planner prompt and contract.
                    "actual_saved_answer_context": inputs["input_ids"][0].tolist()
                    == (item.response_ids[c:] if a else item.prompt_ids + item.response_ids),
                    "finite_current_logprobs": bool(torch.isfinite(current).all()),
                },
                input={
                    "sampled_generation_logprobs": old.cpu().numpy(),
                    "mask": mask.cpu().numpy(),
                },
                output={
                    "current_logprobs": current.detach().cpu().numpy(),
                    **reading,
                    "preflight_current_max_error": error,
                },
            )
            loss, correction = policy_loss_for_trajectory(current, item, float(advantage), limits)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite real GRPO loss")
            (loss / len(group)).backward()
            derivative = current.grad.detach()
            row = {
                "rollout_id": item.extra["rollout_id"],
                "contract_nonzero": int(torch.count_nonzero(derivative[:c])),
                "answer_nonzero": int(torch.count_nonzero(derivative[c + t :])),
            }
            require(
                "debug_grpo_token_gradients",
                {"context_derivative_zero": bool((derivative[c : c + t] == 0).all())},
                input={"advantage": float(advantage)},
                output={**row, "derivatives": derivative.cpu().numpy()},
            )
            derivatives.append(row)
            losses.append(float(loss.detach()))
            errors.append(error)
            emit(
                "debug_grpo_loss",
                input={"advantage": float(advantage)},
                output={
                    "loss": losses[-1],
                    "clip_range": limits.clip_range,
                    "KL_coefficient": 0.0,
                    "sampling": sampling,
                    "rollout_correction": correction,
                },
            )
            del inputs, current, old, mask, loss, derivative
    result = finish_step(
        model,
        optimizer,
        before,
        prior,
        root=root,
        stage="grpo",
        step=step,
        loss=sum(losses) / len(losses),
        selected_group_id=group_id,
        optimizer_reset=step == 1,
        max_grad_norm=limits.max_grad_norm,
        retain_evidence=retain_evidence,
    )
    result.update(
        {
            "optimizer_steps": 1,
            "cumulative_optimizer_step": step,
            "advantages": advantages.tolist(),
            "sample_reward_std": std,
            "max_proximal_replay_error": max(errors),
            "max_sampled_generation_replay_error": max(generated_errors),
            "sampled_generation_strict_gate_passed": max(generated_errors)
            <= limits.replay_tolerance,
            "old_policy_source": "actual_sampled_generation_logprobs",
            "KL_coefficient": 0.0,
            "action_derivatives": derivatives,
            "selected_group_id": group_id,
            "nonzero_updates_required": False,
            "clip_range": limits.clip_range,
            "sampling": sampling,
            "optimizer_settings": settings,
        }
    )
    if advantage_batch is not None:
        result.update(
            advantage_mode="gdpo_two_channel",
            question_count=len(chunks),
            trajectory_count=len(group),
            combined_advantage_sample_std=std,
            # This field is otherwise the raw same-question reward std. Do not
            # silently overload its meaning for a multi-question update.
            sample_reward_std=None,
            per_question_raw_reward_std=[
                float(
                    torch.tensor([item.reward for item in chunk], dtype=torch.float64).std(
                        unbiased=True
                    )
                )
                for chunk in chunks
            ],
        )
    result["collaboration_signal_diagnostic"] = collaboration_diagnostic
    result["replay_policy"] = limits.replay_policy
    result["sampled_generation_strict_gate_passed"] = (
        max(generated_errors) <= limits.replay_tolerance
        if limits.replay_policy == "strict"
        else None
    )
    result["rollout_corrections"] = [item.extra["policy_replay"] for item in group]
    backend.actor_version += 1
    if owns_optimizer:
        del optimizer
    return result
