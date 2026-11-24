"""Instance-scoped LoRA model payloads for the pinned official checkpoint path.

Optimizer, scheduler, RNG and dataloader serialization stay upstream. Restored
workers first construct the fixed original base. Historical full model payloads
retain their original strict load behavior.
"""

from collections.abc import Mapping
from contextlib import contextmanager


def is_adapter_key(name):
    return isinstance(name, str) and ("lora_" in name or ".adapter_" in name)


def checkpoint_model_kind(state):
    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint model state must be a nonempty mapping")
    return "lora_only" if all(is_adapter_key(key) for key in state) else "full"


def adapter_parameters(model):
    """Read original parameter views without cloning frozen base weights."""
    result = {}
    for name, parameter in model.named_parameters():
        name = name.replace("_fsdp_wrapped_module.", "")
        if is_adapter_key(name):
            if name in result:
                raise ValueError("duplicate adapter parameter name")
            result[name] = parameter
        elif parameter.requires_grad:
            raise ValueError(
                "LoRA-only checkpoints require every non-adapter parameter to be frozen"
            )
    if not result:
        raise ValueError("LoRA-only checkpoint has no adapter parameters")
    return result


def validate_adapter_state(state, parameters):
    if checkpoint_model_kind(state) != "lora_only" or set(state) != set(parameters):
        raise ValueError("checkpoint must contain the complete exact adapter parameter set")
    for name, value in state.items():
        parameter = parameters[name]
        if tuple(value.shape) != tuple(parameter.shape) or value.dtype != parameter.dtype:
            raise ValueError(
                "checkpoint adapter shape or dtype differs from the declared model: " + name
            )


def filter_adapter_state(state, parameters):
    """Drop frozen state only after checking that every adapter is present."""
    selected = {key: value for key, value in state.items() if is_adapter_key(key)}
    validate_adapter_state(selected, parameters)
    for key in list(state):
        if key not in selected:
            del state[key]
    return state


@contextmanager
def lora_model_checkpoint_scope(model, *, mode, base_model_path):
    """Adapt one model instance for one official save/load RPC, then restore it.

    The save hook filters the existing final FSDP/CPU mapping before torch.save.
    It reduces disk writes, not the upstream full-state CPU export. LoRA loads
    use PyTorch partial loading after checking all adapter keys/shapes/dtypes.
    No torch/verl class or installed source is patched.
    """
    if mode not in {"save", "load"} or not isinstance(base_model_path, str) or not base_model_path:
        raise ValueError("checkpoint mode and fixed original base path are required")
    parameters = adapter_parameters(model)
    receipt = {
        "mode": mode,
        "base_model_path": base_model_path,
        "model_payload": None,
        "adapter_parameter_count": len(parameters),
        "optimizer_rng_cursor_unchanged": True,
        "instance_scope_restored": False,
    }
    if mode == "save":

        def filter_hook(module, state, prefix, metadata):
            if prefix:
                raise ValueError("LoRA checkpoint filtering must run at the model root")
            total = len(state)
            filter_adapter_state(state, parameters)
            receipt.update(
                model_payload="lora_only",
                saved_model_keys=sorted(state),
                saved_model_tensor_count=len(state),
                omitted_frozen_keys=total - len(state),
                saved_model_bytes=sum(
                    value.numel() * value.element_size() for value in state.values()
                ),
            )

        handle = model.register_state_dict_post_hook(filter_hook)
        try:
            yield receipt
        finally:
            handle.remove()
            receipt["instance_scope_restored"] = True
        return

    sentinel = object()
    prior_instance_value = model.__dict__.get("load_state_dict", sentinel)
    original_load = model.load_state_dict

    def load(state, strict=True, assign=False):
        kind = checkpoint_model_kind(state)
        receipt["model_payload"] = kind
        if kind == "full":
            return original_load(state, strict=strict, assign=assign)
        if assign:
            raise ValueError("LoRA checkpoint restore must preserve optimizer parameter identities")
        validate_adapter_state(state, parameters)
        result = original_load(state, strict=False, assign=False)
        if result.unexpected_keys or any(is_adapter_key(key) for key in result.missing_keys):
            raise ValueError("LoRA restore left missing or unexpected adapter keys")
        receipt.update(
            loaded_model_keys=sorted(state),
            loaded_model_tensor_count=len(state),
            frozen_base_keys_retained=len(result.missing_keys),
        )
        return result

    model.load_state_dict = load
    try:
        yield receipt
    finally:
        if prior_instance_value is sentinel:
            delattr(model, "load_state_dict")
        else:
            model.load_state_dict = prior_instance_value
        receipt["instance_scope_restored"] = True
