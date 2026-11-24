"""Validate declared adapter identity before constructing either inference engine."""

from __future__ import annotations

import json
import math
from pathlib import Path


def validate_adapter_metadata(adapter, base, *, expected_rank):
    adapter, base = Path(adapter).expanduser().resolve(), Path(base).expanduser().resolve()
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    declared = config.get("base_model_name_or_path")
    if not isinstance(declared, str) or Path(declared).expanduser().resolve() != base:
        raise ValueError(
            "adapter declares a different base model; matching tensor shapes do not establish policy identity"
        )
    if type(config.get("r")) is not int or config["r"] != expected_rank:
        raise ValueError("adapter rank differs from the configured policy")
    alpha = config.get("lora_alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("adapter must declare a positive effective LoRA alpha")
    targets = config.get("target_modules")
    if (
        config.get("peft_type") != "LORA"
        or config.get("task_type") != "CAUSAL_LM"
        or config.get("bias") != "none"
        or config.get("modules_to_save")
        or config.get("use_dora", False)
        or config.get("use_rslora", False)
        or config.get("fan_in_fan_out", False)
        or config.get("lora_bias", False)
        or config.get("rank_pattern")
        or config.get("alpha_pattern")
        or not isinstance(targets, list)
        or set(targets) != {"q_proj", "k_proj", "v_proj", "o_proj"}
    ):
        raise ValueError(
            "only ordinary uniform language q/k/v/o LoRA is supported by both rollout engines"
        )
    for filename in ("adapter_model.safetensors", "tokenizer.json", "preprocessor_config.json"):
        if not (adapter / filename).is_file():
            raise ValueError("incomplete source adapter: missing " + filename)
    return {
        "base": str(base),
        "adapter": str(adapter),
        "rank": config["r"],
        "alpha": alpha,
        "target_modules": sorted(targets),
        "identity_check": "declared base path and effective adapter schema; no content hashes",
    }
