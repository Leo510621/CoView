"""Owned vLLM 0.11 worker with an explicit Qwen vision SDPA compatibility hook.

vLLM 0.11's native vision FlashAttention rejects Qwen's head size 80, while the
installed external extension requires newer GLIBC. Use the existing Qwen SDPA
forward branch. This subclass is selected through vLLM's supported worker_cls
argument; no installed source, global Transformers function or system library
is modified. Import this module only inside the actual CUDA engine worker.
"""

from __future__ import annotations

import importlib.metadata
import os

from vllm.v1.worker.gpu_worker import Worker as GPUWorker

from .vllm_worker import (
    VISION_ATTENTION_PROFILE,
    inspect_attention_layout,
    inspect_lora_layout,
    qwen_vision_flash_scope,
    validate_attention_layout,
)


class QwenVisionFlashWorker(GPUWorker):
    def load_model(self) -> None:
        if importlib.metadata.version("vllm").split("+", 1)[0] != "0.11.0":
            raise RuntimeError("Qwen vision compatibility hook is reviewed only for vLLM 0.11.0")
        if getattr(self.model_config.hf_config, "model_type", None) != "qwen2_5_vl":
            raise RuntimeError("the scoped vision hook only supports Qwen2.5-VL")
        if (
            self.vllm_config.additional_config.get("coview_vision_attention_profile")
            != VISION_ATTENTION_PROFILE
            or os.environ.get("VLLM_ATTENTION_BACKEND") != "FLASH_ATTN"
        ):
            raise RuntimeError(
                "explicit vision SDPA profile and native language FlashAttention are required"
            )
        from vllm.model_executor.models import qwen2_5_vl
        from vllm.platforms import _Backend

        # Both selected values are stored in the vision transformer/blocks by
        # the upstream constructor. Language attention uses separate selectors.
        with qwen_vision_flash_scope(qwen2_5_vl, _Backend.TORCH_SDPA):
            super().load_model()
        model = self.get_model()
        model._coview_vision_attention_profile = VISION_ATTENTION_PROFILE
        validate_attention_layout([inspect_attention_layout(model)])
        print(
            "CoView vLLM 0.11: Qwen vision FLASH_ATTN (upstream flash_attn, head 80); "
            "language FLASH_ATTN; original constructor hook restored.",
            flush=True,
        )

    def coview_inspect_attention_layout(self):
        """Return JSON-safe metadata through a method-name-only collective RPC."""
        return inspect_attention_layout(self.get_model())

    def coview_inspect_lora_layout(self):
        """Return shapes/dtypes only, without serializing a callback or tensors."""
        return inspect_lora_layout(self.get_model())
