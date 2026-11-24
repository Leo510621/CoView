"""Process-local compatibility for the isolated, padded SDPA CoView recipe.

Installed verl/Transformers sources and vLLM's native language attention are
unchanged. The optional external FlashAttention extension is probed for actual
importability, rather than assuming that an installed distribution is usable.
"""

from contextlib import contextmanager
import importlib
import sys
import warnings


_FLASH_COMPATIBILITY = None


@contextmanager
def fail_on_clone_warnings(failures):
    """Fail even if an upstream exporter suppresses warnings or catches errors."""
    original_warn = warnings.warn

    def checked_warn(message, *args, **kwargs):
        text = str(message)
        if "Failed to clone() tensor" in text or ("state_dict entry" in text and "invalid" in text):
            failures.append(text)
            raise RuntimeError("unsafe FSDP state clone: " + text)
        return original_warn(message, *args, **kwargs)

    warnings.warn = checked_warn
    try:
        yield
        if failures:
            raise RuntimeError("state export encountered an unsafe tensor clone")
    finally:
        warnings.warn = original_warn


def _require_single_rank_no_shard(model):
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

    if (
        not isinstance(model, FSDP)
        or torch.distributed.get_world_size() != 1
        or model.sharding_strategy != ShardingStrategy.NO_SHARD
        or not model._use_orig_params
    ):
        raise ValueError(
            "CPU export compatibility requires FSDP1 NO_SHARD, world size 1, use_orig_params"
        )
    if any(
        module.sharding_strategy != ShardingStrategy.NO_SHARD
        for module in model.modules()
        if isinstance(module, FSDP)
    ):
        raise ValueError("all nested export FSDP modules must use NO_SHARD")


class _WritebackEvidence(dict):
    """JSON evidence plus process-local Parameter references, never serialized."""

    original_parameters = None


@contextmanager
def no_shard_writeback_scope(model):
    """Locally backport PyTorch PR 154369 for this worker's NO_SHARD handles.

    Upstream flattens the source parameter/gradient before copying it into the
    one-dimensional FlatParameter when NO_SHARD preserves original shapes.
    The installed 2.8 implementation omits this conversion. This wrapper keeps
    its original copy, numel/shape rejection, dtype/device conversion and mask
    handling; it never rebinds a parameter or substitutes destination values.
    Other models and sharded handles delegate to the original method unchanged.
    Installed PyTorch files are not edited; restore the class method on exit.
    """
    import inspect
    import torch
    from torch.distributed.fsdp._flat_param import FlatParamHandle

    _require_single_rank_no_shard(model)
    if not torch.__version__.split("+", 1)[0].startswith("2.8."):
        raise RuntimeError("NO_SHARD writeback compatibility is pinned to PyTorch 2.8")
    handles = getattr(model, "_all_handles", None)
    if not handles:
        raise RuntimeError("initialize FSDP before entering the NO_SHARD writeback scope")
    original = FlatParamHandle._writeback_tensor
    expected_arguments = (
        "self",
        "src_tensor",
        "dst_tensor",
        "tensor_index",
        "expected_shape",
        "offset",
        "is_param",
    )
    if tuple(inspect.signature(original).parameters) != expected_arguments:
        raise RuntimeError("unexpected PyTorch writeback signature; backport not applied")
    if getattr(original, "_coview_no_shard_writeback", False):
        raise RuntimeError("nested NO_SHARD writeback compatibility scopes are unsupported")
    selected = {id(handle) for handle in handles}
    # Retain exact original Parameter objects (including optimizer references).
    # Frozen NO_SHARD handles can substitute forward Tensor views into _params
    # during a second forward before backward. Recreating Parameters afterwards
    # would lose those original identities and can retain old GPU storage.
    original_parameters = [
        (handle, tuple(handle.flat_param._params), tuple(handle.flat_param._shared_params))
        for handle in handles
    ]
    if any(
        not isinstance(parameter, torch.nn.Parameter)
        for _, primary, shared in original_parameters
        for parameter in (*primary, *shared)
    ):
        raise RuntimeError(
            "writeback scope requires original registered Parameter objects at entry"
        )
    evidence = _WritebackEvidence(
        {
            "profile": "torch2_8_no_shard_upstream_writeback_flatten",
            "upstream_pull_request": "https://github.com/pytorch/pytorch/pull/154369",
            "scope_handle_count": len(selected),
            "installed_source_changed": False,
            "calls": 0,
            "parameter_sources_flattened": 0,
            "gradient_sources_flattened": 0,
            "multidimensional_parameter_sources": 0,
            "multidimensional_gradient_sources": 0,
            "none_sources_delegated": 0,
            "sharded_or_other_model_semantics_changed": False,
        }
    )
    evidence.original_parameters = original_parameters

    def writeback(handle, src_tensor, dst_tensor, tensor_index, expected_shape, offset, is_param):
        if id(handle) not in selected or handle.uses_sharded_strategy:
            return original(
                handle, src_tensor, dst_tensor, tensor_index, expected_shape, offset, is_param
            )
        evidence["calls"] += 1
        if src_tensor is None:
            evidence["none_sources_delegated"] += 1
        else:
            channel = "parameter" if is_param else "gradient"
            evidence[channel + "_sources_flattened"] += 1
            evidence["multidimensional_" + channel + "_sources"] += int(src_tensor.ndim != 1)
            # Exact upstream semantics: view, not reshape/clone/truncation.
            # Genuine changed numel and non-contiguous sources still fail.
            src_tensor = src_tensor.view(-1)
        return original(
            handle, src_tensor, dst_tensor, tensor_index, expected_shape, offset, is_param
        )

    writeback._coview_no_shard_writeback = True
    FlatParamHandle._writeback_tensor = writeback
    try:
        yield evidence
    finally:
        FlatParamHandle._writeback_tensor = original


def restore_completed_no_shard_registration(model, writeback_evidence):
    """Call after recording the real optimizer step, before releasing views."""
    if (
        not isinstance(writeback_evidence, _WritebackEvidence)
        or writeback_evidence.original_parameters is None
    ):
        raise RuntimeError("registration restore requires its completed writeback scope snapshot")
    evidence = _restore_completed_no_shard_registration(
        model, writeback_evidence.original_parameters
    )
    writeback_evidence.original_parameters = None
    return evidence


def _restore_completed_no_shard_registration(model, original_parameters):
    """Restore original frozen Parameter identities after finalized updates.

    All current values must equal the corresponding authoritative flat views
    before any registration is changed. Trainable identities may not change.
    Use PyTorch's own view/registration helper only after that complete audit.
    """
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._common_utils import TrainingState
    from torch.distributed.fsdp._flat_param import HandleTrainingState

    states = [module for module in model.modules() if isinstance(module, FSDP)]
    if any(
        module.training_state != TrainingState.IDLE
        or getattr(module, "_post_backward_callback_queued", False)
        for module in states
    ):
        raise RuntimeError("cannot restore registration during forward/backward")
    restored = []
    total = missing = replaced = 0

    # Compare bounded chunks rather than allocating another complete root
    # parameter on either device. No value is copied into model storage here.
    def exact_values(left, right):
        if not torch.is_tensor(left) or left.shape != right.shape or left.dtype != right.dtype:
            return False
        a, b = left.detach().reshape(-1), right.detach().reshape(-1)
        if left.device == right.device and a.data_ptr() == b.data_ptr():
            return True
        for start in range(0, a.numel(), 1048576):
            if not torch.equal(a[start : start + 1048576].cpu(), b[start : start + 1048576].cpu()):
                return False
        return True

    for handle, primary, shared in original_parameters:
        flat = handle.flat_param
        if (
            handle._training_state != HandleTrainingState.IDLE
            or handle._skipped_use_sharded_views
            or hasattr(flat, "_post_backward_hook_state")
            or hasattr(flat, "_post_backward_hook_handle")
            or getattr(flat, "_post_backward_called", False)
        ):
            raise RuntimeError("registration restore requires finalized backward state")
        views = tuple(handle._get_unflat_views())
        if len(primary) != len(views) or len(shared) != len(flat._shared_params):
            raise RuntimeError("FSDP parameter layout changed during update")
        for index, (original, view, info) in enumerate(zip(primary, views, flat._param_infos)):
            name, module, _ = info
            current = getattr(module, name, None)
            total += 1
            is_registered = module._parameters.get(name) is current and isinstance(
                current, torch.nn.Parameter
            )
            missing += int(not is_registered)
            displaced = flat._params[index] is not original or current is not original
            if original.requires_grad and displaced:
                raise RuntimeError("trainable parameter identity changed during official update")
            if original.grad is not None:
                raise RuntimeError("registration restore requires completed official zero_grad")
            if not exact_values(current, view):
                raise RuntimeError(
                    "current parameter differs from flat storage; refusing registration restore: "
                    + flat._fqns[index]
                )
            if not original.requires_grad and not exact_values(original, view):
                raise RuntimeError(
                    "frozen original parameter changed; refusing registration restore: "
                    + flat._fqns[index]
                )
            if displaced and isinstance(flat._params[index], torch.nn.Parameter):
                raise RuntimeError(
                    "an original Parameter was replaced; unsupported external mutation"
                )
            replaced += int(displaced)
        for original, info in zip(shared, flat._shared_param_infos):
            name, module, _, primary_name, primary_module, _ = info
            if original.grad is not None or not exact_values(
                getattr(module, name, None), getattr(primary_module, primary_name)
            ):
                raise RuntimeError("shared parameter registration or values changed")
        restored.append((handle, primary, shared))
    # All guards have passed; use original identities and official view logic.
    with torch.no_grad():
        for handle, primary, shared in restored:
            handle.flat_param._params[:] = primary
            handle.flat_param._shared_params[:] = shared
            handle._use_unsharded_views(as_params=True)
    registered = shared_registered = 0
    for handle, primary, shared in restored:
        for original, info in zip(primary, handle.flat_param._param_infos):
            name, module, _ = info
            if (
                module._parameters.get(name) is not original
                or getattr(module, name) is not original
            ):
                raise RuntimeError("official FSDP registration restore was incomplete")
            registered += 1
        for original, info in zip(shared, handle.flat_param._shared_param_infos):
            name, module, _, primary_name, primary_module, _ = info
            if (
                module._parameters.get(name) is not original
                or getattr(module, name) is not original
                or not exact_values(original, getattr(primary_module, primary_name))
            ):
                raise RuntimeError("official shared parameter registration restore was incomplete")
            shared_registered += 1
    return {
        "profile": "completed_no_shard_original_parameter_registration",
        "parameter_count": total,
        "unregistered_before": missing,
        "frozen_forward_tensor_substitutions": replaced,
        "registered_after": registered,
        "shared_registered_after": shared_registered,
        "all_current_values_verified_against_flat": True,
        "original_parameter_identities_preserved": True,
        "trainable_parameter_identities_changed": False,
    }


def release_completed_inference_views(model):
    """Release saved FSDP forward views after a completed no-gradient read.

    PyTorch 2.8 use_orig_params keeps ``flat_param._tensors`` for a potential
    backward and normally clears it only in BACKWARD_POST. An inference-only
    forward never reaches that hook. verl's CPU offload replaces parameter
    storage, but these saved views can retain the previous full CUDA storage.

    This narrowly scoped compatibility operation requires an explicit inference
    context, an idle eval-mode FSDP1/NO_SHARD model, no gradients and no saved
    autograd graphs. It does not change parameter values, output tensors, RNG,
    sampling, optimizer state or any training forward awaiting backward.
    The entire preceding read-only forward must use inference_mode: FSDP's
    _use_unsharded_views explicitly enables autograd even inside no_grad, so
    wrapping only this cleanup call cannot make ordinary no_grad views safe.
    """
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._common_utils import TrainingState
    from torch.distributed.fsdp._flat_param import HandleTrainingState
    from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

    _require_single_rank_no_shard(model)
    if not torch.__version__.split("+", 1)[0].startswith("2.8."):
        raise RuntimeError("saved inference-view cleanup is pinned to PyTorch 2.8")
    if not torch.is_inference_mode_enabled() or torch.is_grad_enabled() or model.training:
        raise RuntimeError(
            "saved-view cleanup requires an explicit completed inference context in eval mode"
        )
    states = [module for module in model.modules() if isinstance(module, FSDP)]
    if any(
        module.training_state != TrainingState.IDLE
        or getattr(module, "_post_backward_callback_queued", False)
        for module in states
    ):
        raise RuntimeError("cannot release views while FSDP forward/backward is active")
    handles = model._all_handles
    if any(
        handle._training_state != HandleTrainingState.IDLE
        or handle.flat_param.grad is not None
        or getattr(handle, "_skipped_use_sharded_views", False)
        for handle in handles
    ):
        raise RuntimeError("cannot release views with pending gradient/reshard state")

    def inspect_views():
        count = requiring_grad = cuda_count = 0
        cuda_storages = {}
        for handle in handles:
            views = getattr(handle.flat_param, "_tensors", None)
            if not isinstance(views, list):
                raise RuntimeError("unexpected use_orig_params saved-view representation")
            for value in views:
                if value is None:
                    continue
                if not torch.is_tensor(value) or value.grad_fn is not None:
                    raise RuntimeError("cannot release a saved training/autograd graph")
                count += 1
                requiring_grad += int(value.requires_grad)
                if value.device.type == "cuda":
                    cuda_count += 1
                    storage = value.untyped_storage()
                    cuda_storages[(value.device.index, storage.data_ptr())] = storage.nbytes()
        return {
            "saved_views": count,
            "saved_cuda_views": cuda_count,
            "saved_views_requires_grad": requiring_grad,
            "saved_cuda_storage_bytes": sum(cuda_storages.values()),
        }

    # Finish validation before changing any list. The inspection frame returns
    # only scalar metadata, so it cannot itself retain the CUDA views we release.
    before = inspect_views()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    for handle in handles:
        views = handle.flat_param._tensors
        for index in range(len(views)):
            views[index] = None
    offload_fsdp_model_to_cpu(model)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = inspect_views()
    if after["saved_views"] or any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("completed inference views or actor parameters remain on CUDA")
    return {
        "profile": "torch2_8_no_shard_completed_inference_view_release",
        "before": before,
        "after": after,
        "cuda_allocated_before": allocated_before,
        "cuda_allocated_after": torch.cuda.memory_allocated(),
        "actor_parameters_on_cpu": True,
        "pending_training_graph_cleared": False,
    }


def release_completed_update_views(model, optimizer, *, previous_optimizer_step):
    """Release stale views only after one completed official optimizer update.

    Unlike inference cleanup, completed training views may retain grad_fn even
    after autograd has finished. Prove the lifecycle boundary using a real
    optimizer step increment, cleared original gradients, idle FSDP states and
    removed post-backward hooks/callbacks before discarding these stale views.
    This must never run between a training forward and its backward.
    """
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._common_utils import TrainingState
    from torch.distributed.fsdp._flat_param import HandleTrainingState
    from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

    _require_single_rank_no_shard(model)
    if not torch.__version__.split("+", 1)[0].startswith("2.8."):
        raise RuntimeError("completed-update view cleanup is pinned to PyTorch 2.8")
    if type(previous_optimizer_step) is not int or previous_optimizer_step < 0:
        raise ValueError("previous_optimizer_step must be the recorded pre-update integer")
    steps = [
        int(value["step"].item() if torch.is_tensor(value["step"]) else value["step"])
        for value in optimizer.state.values()
        if "step" in value
    ]
    if not steps or set(steps) != {previous_optimizer_step + 1}:
        raise RuntimeError(
            "completed-update cleanup requires one actual consistent optimizer increment"
        )
    states = [module for module in model.modules() if isinstance(module, FSDP)]
    if any(
        module.training_state != TrainingState.IDLE
        or getattr(module, "_post_backward_callback_queued", False)
        for module in states
    ):
        raise RuntimeError("completed-update cleanup cannot run during FSDP forward/backward")
    handles = model._all_handles
    if any(
        handle._training_state != HandleTrainingState.IDLE
        or handle._skipped_use_sharded_views
        or hasattr(handle.flat_param, "_post_backward_hook_state")
        or hasattr(handle.flat_param, "_post_backward_hook_handle")
        or getattr(handle.flat_param, "_post_backward_called", False)
        for handle in handles
    ):
        raise RuntimeError("completed-update cleanup requires finalized backward hooks and views")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError(
            "completed-update cleanup requires official zero_grad on all original parameters"
        )

    def view_counts():
        count = cuda_count = graph_count = 0
        storages = {}
        for handle in handles:
            saved = getattr(handle.flat_param, "_tensors", None)
            if not isinstance(saved, list):
                raise RuntimeError("unexpected saved-view representation after optimizer update")
            for value in saved:
                if value is None:
                    continue
                if not torch.is_tensor(value):
                    raise RuntimeError("unexpected non-tensor saved training view")
                count += 1
                graph_count += int(value.grad_fn is not None)
                if value.device.type == "cuda":
                    cuda_count += 1
                    storage = value.untyped_storage()
                    storages[(value.device.index, storage.data_ptr())] = storage.nbytes()
        return {
            "saved_views": count,
            "saved_cuda_views": cuda_count,
            "completed_backward_gradfn_views": graph_count,
            "saved_cuda_storage_bytes": sum(storages.values()),
        }

    before = view_counts()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    with torch.no_grad():
        for handle in handles:
            # Same official reset as the next root pre-forward: zero_grad on
            # original Parameters has not necessarily cleared flat_param.grad.
            handle._reset_flat_param_grad_info_if_needed()
            if handle.flat_param.grad is not None:
                raise RuntimeError("completed optimizer left an uncleared flat gradient")
        for handle in handles:
            for index in range(len(handle.flat_param._tensors)):
                handle.flat_param._tensors[index] = None
        offload_fsdp_model_to_cpu(model)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = view_counts()
    registered_count = 0
    for handle in handles:
        for original, info in zip(handle.flat_param._params, handle.flat_param._param_infos):
            name, module, _ = info
            if (
                not isinstance(original, torch.nn.Parameter)
                or module._parameters.get(name) is not original
                or getattr(module, name) is not original
                or original.device.type != "cpu"
            ):
                raise RuntimeError(
                    "completed update contains an unregistered or non-CPU FSDP parameter"
                )
            registered_count += 1
    if after["saved_views"] or any(
        parameter.device.type != "cpu" for parameter in model.parameters()
    ):
        raise RuntimeError("completed update views or actor parameters remain on CUDA")
    return {
        "profile": "torch2_8_no_shard_completed_optimizer_view_release",
        "previous_optimizer_step": previous_optimizer_step,
        "optimizer_step": steps[0],
        "before": before,
        "after": after,
        "cuda_allocated_before": allocated_before,
        "cuda_allocated_after": torch.cuda.memory_allocated(),
        "registered_fsdp_parameter_count": registered_count,
        "official_zero_grad_verified": True,
        "official_backward_finalization_verified": True,
        "actor_parameters_on_cpu": True,
        "pending_training_graph_cleared": False,
    }


def configure_optional_flash_attention():
    """Expose a broken optional binary honestly before multimodal imports.

    Transformers' package-presence check can return True even when the external
    CUDA extension cannot load against the host's GLIBC. This worker uses native
    torch SDPA, so reporting that unusable optional dependency as unavailable is
    sufficient; no fake module, kernel, or replacement implementation is added.
    """
    global _FLASH_COMPATIBILITY
    if _FLASH_COMPATIBILITY is not None:
        return dict(_FLASH_COMPATIBILITY)
    import transformers.utils as utilities
    import transformers.utils.import_utils as imports

    original = imports.is_flash_attn_2_available
    declared = bool(original())
    failure = None
    if declared:
        try:
            importlib.import_module("flash_attn")
        except (ImportError, OSError) as error:
            failure = {"type": type(error).__name__, "message": str(error)[:1000]}
    disabled = failure is not None
    if disabled:

        def unavailable():
            return False

        # Include already-captured references in Transformers/verl modules.
        # This change exists only in this dedicated Python worker process.
        for name, module in tuple(sys.modules.items()):
            if module is not None and name.startswith(("transformers.", "verl.")):
                namespace = vars(module)
                if namespace.get("is_flash_attn_2_available") is original:
                    namespace["is_flash_attn_2_available"] = unavailable
        utilities.is_flash_attn_2_available = unavailable
        imports.is_flash_attn_2_available = unavailable
    _FLASH_COMPATIBILITY = {
        "external_flash_attn_reported_available": declared,
        "external_flash_attn_import_failure": failure,
        "external_flash_attn_probe_disabled": disabled,
        "replacement_kernels_installed": False,
        "vllm_native_language_attention_changed": False,
    }
    return dict(_FLASH_COMPATIBILITY)


def actor_attention_implementations(model):
    """Attention kernels the loaded HF actor modules will dispatch to.

    Read from each attention module's own config, which is what
    Transformers consults at forward time (vision and text differ).
    """
    seen = {}
    for _, module in model.named_modules():
        config = getattr(module, "config", None)
        kind = type(module).__name__
        if config is not None and kind.endswith("Attention"):
            seen.setdefault(kind, set()).add(str(getattr(config, "_attn_implementation", None)))
    return {kind: sorted(values) for kind, values in sorted(seen.items())}


@contextmanager
def native_qwen_forward_scope(config):
    """Keep HF's automatic multimodal positions in the padded single-rank path.

    verl 0.6.1 unconditionally patches Qwen's forward to require its explicit
    (4,batch,sequence) position tensor. CoView replays two independent, retained
    HF inputs and uses HF's native automatic mRoPE. The upstream patch provides
    no needed feature when padding, no sequence parallelism, and no fused loss
    are selected, so bypass only that construction hook for this exact recipe.
    Official FSDP wrapping, optimizer construction and rollout are unaffected.
    """
    import verl.workers.fsdp_workers as workers

    model_config = config.model
    if (
        config.actor.get("ulysses_sequence_parallel_size", 1) != 1
        or model_config.get("use_remove_padding", True)
        or model_config.get("use_fused_kernels", False)
        or model_config.get("override_config", {}).get("attn_implementation") != "flash_attention_2"
    ):
        raise ValueError(
            "native CoView Qwen replay requires padded flash_attention_2, SP=1 and no fused kernels"
        )
    original = workers.apply_monkey_patch
    events = []

    def keep_native(
        model,
        ulysses_sp_size=1,
        use_remove_padding=True,
        use_fused_kernels=False,
        fused_kernels_backend=None,
    ):
        if (
            model.config.model_type != "qwen2_5_vl"
            or ulysses_sp_size != 1
            or use_remove_padding
            or use_fused_kernels
        ):
            raise ValueError("unsupported model or attention route in native CoView construction")
        targets = (model, getattr(model, "model", None))
        if any(
            target is None or not type(target).forward.__module__.startswith("transformers.")
            for target in targets
        ):
            raise RuntimeError(
                "Qwen forward was already replaced before CoView native construction"
            )
        events.append(
            {
                "model_type": model.config.model_type,
                "native_forward_modules": [type(target).forward.__module__ for target in targets],
                "position_ids": "native_HF_automatic_mrope",
                "upstream_ulysses_fused_forward_patch_applied": False,
            }
        )

    workers.apply_monkey_patch = keep_native
    try:
        yield events
        if len(events) != 1:
            raise RuntimeError("expected exactly one native actor model construction")
    finally:
        workers.apply_monkey_patch = original


@contextmanager
def cpu_no_shard_checkpoint_scope(model):
    """Run the official checkpoint manager with real CPU parameters on rank 0.

    PyTorch 2.8 NO_SHARD hooks replace even an explicitly requested CPU state
    configuration with FullStateDictConfig() and clone on the parameter device.
    With use_orig_params=True they also skip the unshard/offload context. Moving
    the actual parameters via verl's own offload helper before state_dict()
    avoids a second complete CUDA copy. The official manager, file format,
    optimizer, scheduler and RNG serialization remain unchanged.

    This scope supports only this recipe's one-rank FSDP1 NO_SHARD path. It does
    not alter PyTorch/verl files or affect other workers. Severe clone warnings
    become fatal even when upstream suppresses warnings or catches an export
    exception; a partially written checkpoint cannot receive a success receipt.
    """
    import torch
    from torch.distributed.fsdp import FullStateDictConfig, FullOptimStateDictConfig, StateDictType
    from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu, load_fsdp_model_to_gpu
    import verl.utils.checkpoint.fsdp_checkpoint_manager as manager

    _require_single_rank_no_shard(model)
    original_context = manager.get_fsdp_state_ctx
    evidence = {
        "profile": "torch_2_8_fsdp1_no_shard_actual_cpu_checkpoint",
        "contexts": [],
        "clone_failures": [],
    }

    @contextmanager
    def state_context(target, state_type, state_cfg, optim_cfg):
        if target is not model:
            with original_context(target, state_type, state_cfg, optim_cfg):
                yield
            return
        devices = {p.device.type for p in model.parameters()}
        if len(devices) != 1 or not devices <= {"cpu", "cuda"}:
            raise RuntimeError("checkpoint model has unexpected mixed parameter devices")
        restore_cuda = devices == {"cuda"}
        row = {
            "requested_state_type": str(state_type),
            "actual_state_type": "FULL_STATE_DICT",
            "parameter_device_before": next(iter(devices)),
            "parameter_device_during": "cpu",
        }
        evidence["contexts"].append(row)
        # Unlike only setting offload_to_cpu=True, this updates the real flat
        # parameters and their use_orig_params views before PyTorch's clone.
        offload_fsdp_model_to_cpu(model)
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise RuntimeError("official parameter offload did not reach CPU")

        def keep_export_on_cpu(module, state, prefix, metadata):
            # Small persistent buffers may still live on CUDA after parameter
            # offload. The complete exported mapping should be CPU-portable.
            tensors = 0
            for name, value in state.items():
                if torch.is_tensor(value):
                    state[name] = value.detach().cpu()
                    tensors += 1
            row["export_tensor_count"] = tensors
            row["export_all_tensors_cpu"] = all(
                not torch.is_tensor(x) or x.device.type == "cpu" for x in state.values()
            )

        hook = model.register_state_dict_post_hook(keep_export_on_cpu)
        try:
            with original_context(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
            ):
                yield
        finally:
            hook.remove()
            if restore_cuda:
                load_fsdp_model_to_gpu(model)
            row["parameter_device_after"] = sorted({p.device.type for p in model.parameters()})

    manager.get_fsdp_state_ctx = state_context
    try:
        with fail_on_clone_warnings(evidence["clone_failures"]):
            yield evidence
    finally:
        manager.get_fsdp_state_ctx = original_context


@contextmanager
def cpu_no_shard_lora_collection_scope(model):
    """Use upstream's PEFT collection branch on actual CPU NO_SHARD views.

    The original FSDP branch summons parameters and may clone a complete model
    on CUDA before filtering LoRA, then copies the frozen base back to CUDA.
    In this restricted single-rank/no-shard profile the original PEFT object
    already owns complete parameter views. After official root offload, passing
    that object to the same upstream collector uses its existing non-FSDP
    branch. All key conversion and vLLM reload/LoRA registration stay upstream.
    The actor remains on CPU, matching rollout_mode's following offload step.
    """
    import torch
    import verl.workers.fsdp_workers as workers
    from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

    _require_single_rank_no_shard(model)
    original = workers.collect_lora_params
    evidence = {
        "profile": "single_rank_no_shard_cpu_peft_collector",
        "collections": [],
        "clone_failures": [],
    }

    def collect(module, layered_summon, base_sync_done):
        if module is not model:
            return original(module, layered_summon, base_sync_done)
        if layered_summon:
            raise ValueError(
                "this CPU collection scope requires the declared sleep2/nonlayered route"
            )
        offload_fsdp_model_to_cpu(model)
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise RuntimeError("official parameter offload did not expose complete CPU views")
        peft_model = model._fsdp_wrapped_module
        if not hasattr(peft_model, "peft_config"):
            raise ValueError("the official collector requires the actual PEFT actor")
        buffer_devices = [
            (child, name, value.device)
            for child in model.modules()
            for name, value in child._buffers.items()
            if value is not None
        ]
        try:
            params = original(peft_model, layered_summon=False, base_sync_done=base_sync_done)
        finally:
            # The upstream full-base branch calls model.to('cpu'), which also
            # moves buffers. Official actor reload restores flat parameters
            # only; restore each buffer's original device explicitly.
            for child, name, device in buffer_devices:
                value = child._buffers[name]
                if value.device != device:
                    child._buffers[name] = value.to(device)
        if not params or any(
            not torch.is_tensor(p) or p.device.type != "cpu" for p in params.values()
        ):
            raise RuntimeError("upstream PEFT collector must return nonempty CPU tensors")
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise RuntimeError("upstream CPU collection unexpectedly moved the actor")
        evidence["collections"].append(
            {
                "base_sync_done": bool(base_sync_done),
                "tensor_count": len(params),
                "tensor_elements": sum(p.numel() for p in params.values()),
                "all_export_tensors_cpu": True,
                "actor_remains_on_cpu": True,
                "original_buffer_devices_restored": all(
                    child._buffers[name].device == device for child, name, device in buffer_devices
                ),
                "official_collector_branch": "unwrapped_peft_complete_no_shard_views",
            }
        )
        return params

    workers.collect_lora_params = collect
    try:
        with fail_on_clone_warnings(evidence["clone_failures"]):
            yield evidence
    finally:
        workers.collect_lora_params = original


def install_processor_profile():
    compatibility = configure_optional_flash_attention()
    from api_pipeline.qwen_runtime import make_processor
    import verl.utils
    import verl.workers.config.model
    import verl.workers.fsdp_workers

    def processor_factory(path, **kwargs):
        return make_processor(path, image_max_pixels=1920 * 1080).wrapped

    # Three upstream factory references have already been imported by the time
    # worker/model config is constructed. No installed source files are changed.
    verl.utils.hf_processor = processor_factory
    verl.workers.config.model.hf_processor = processor_factory
    verl.workers.fsdp_workers.hf_processor = processor_factory
    return compatibility
