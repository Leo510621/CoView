"""Focused CPU-only protocol tests; no models, APIs, backward or optimizer steps."""

from __future__ import annotations

import asyncio
import random
import unittest
from unittest.mock import patch

from api_pipeline.vllm_backend import (
    VLLMBackend,
    checked_vllm_output,
    create_generation_backend,
    validate_vllm_config,
)
from api_pipeline.vllm_worker import (
    PREPROCESSING_PACKAGES,
    Worker,
    inspect_attention_layout,
    inspect_lora_layout,
    qwen_vision_sdpa_scope,
    validate_attention_layout,
    validate_preprocessing_versions,
    VISION_ATTENTION_PROFILE,
)
from collab_vlm.research_plan.agent_loop import EpisodeExecutionError, Rendered


def response(*, request_id="q", route="route-5", version=5, prompt=(7, 8)):
    return {
        "request_id": request_id,
        "actor_version": version,
        "adapter_route": route,
        "prompt_token_ids": list(prompt),
        "token_ids": [81, 99],
        "logprobs": [-0.2, -0.3],
        "raw_text": "B<eos>",
        "finish_reason": "stop",
        "stop_reason": 99,
        "elapsed_seconds": 0.01,
        "logprob_convention": "processed_sampling",
    }


class ProtocolTests(unittest.TestCase):
    def test_explicit_device_and_version_profile(self):
        config = validate_vllm_config({}, trainer_devices="0", lora_rank=8)
        self.assertEqual(config["cuda_visible_devices"], "1")
        for change in (
            {"cuda_visible_devices": "0"},
            {"gpu_memory_utilization": 0.95},
            {"version": "0.10.2"},
            {"tensor_parallel_size": 2},
            {"unknown": 1},
        ):
            with self.assertRaises(ValueError):
                validate_vllm_config(change, trainer_devices="0", lora_rank=8)
        for trainer, rollout in (("00", "0"), ("0", "00")):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                validate_vllm_config({"cuda_visible_devices": rollout}, trainer_devices=trainer)
        self.assertEqual(
            validate_vllm_config({"cuda_visible_devices": "01"}, trainer_devices="0")[
                "cuda_visible_devices"
            ],
            "1",
        )

    def test_vision_flash_profile_preserves_native_language_backend(self):
        from copy import deepcopy
        from types import SimpleNamespace

        config = validate_vllm_config({})
        self.assertEqual(config["attention_backend"], "FLASH_ATTN")
        self.assertEqual(config["vision_attention_backend"], "FLASH_ATTN")
        for change in (
            {"attention_backend": "TORCH_SDPA"},
            {"attention_backend": "FLASHINFER"},
            {"vision_attention_backend": "TORCH_SDPA"},
            {"dtype": "float32"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_vllm_config(change)
        vision = type("Qwen2_5_VisionAttention", (), {})()
        vision.attn_backend, vision.use_upstream_fa = SimpleNamespace(name="FLASH_ATTN"), True
        language = type("Attention", (), {})()
        language.backend = SimpleNamespace(name="FLASH_ATTN")
        language.impl = type("FlashAttentionImpl", (), {})()
        model = SimpleNamespace(
            named_modules=lambda: [
                ("visual.blocks.0.attn", vision),
                ("language.layers.0.attn", language),
            ],
            _coview_vision_attention_profile=VISION_ATTENTION_PROFILE,
        )
        layout = [inspect_attention_layout(model)]
        self.assertEqual(validate_attention_layout(layout), layout)
        self.assertTrue(layout[0]["vision_attention"][0]["use_upstream_fa"])
        for channel, field, value in (
            ("vision_attention", "use_upstream_fa", False),
            ("vision_attention", "backend", "XFORMERS"),
            ("language_attention", "backend", "TORCH_SDPA"),
        ):
            broken = deepcopy(layout)
            broken[0][channel][0][field] = value
            with self.subTest(channel=channel, field=field), self.assertRaises(RuntimeError):
                validate_attention_layout(broken)
        with self.assertRaises(RuntimeError):
            validate_attention_layout([{"vision_attention": [], "language_attention": []}])

    def test_qwen_vision_scope_stores_sdpa_and_restores_original_selectors(self):
        from types import SimpleNamespace

        original_selector = lambda *args, **kwargs: "original-vision-backend"
        original_upstream = lambda *args, **kwargs: True
        language_selector = lambda: "FLASH_ATTN"
        module = SimpleNamespace(
            get_vit_attn_backend=original_selector,
            check_upstream_fa_availability=original_upstream,
            language_selector=language_selector,
        )
        with qwen_vision_sdpa_scope(module, "TORCH_SDPA"):
            stored = (
                module.get_vit_attn_backend(head_size=80, dtype="bfloat16"),
                module.check_upstream_fa_availability("bfloat16"),
            )
            self.assertEqual(stored, ("TORCH_SDPA", False))
            self.assertIs(module.language_selector, language_selector)
            self.assertEqual(module.language_selector(), "FLASH_ATTN")
        self.assertEqual(stored, ("TORCH_SDPA", False))
        self.assertIs(module.get_vit_attn_backend, original_selector)
        self.assertIs(module.check_upstream_fa_availability, original_upstream)

    def test_qwen_vision_scope_restores_on_failed_model_construction(self):
        from types import SimpleNamespace

        selector, upstream = lambda: "original", lambda: True
        module = SimpleNamespace(
            get_vit_attn_backend=selector, check_upstream_fa_availability=upstream
        )
        with self.assertRaisesRegex(RuntimeError, "synthetic load failure"):
            with qwen_vision_sdpa_scope(module, "TORCH_SDPA"):
                raise RuntimeError("synthetic load failure")
        self.assertIs(module.get_vit_attn_backend, selector)
        self.assertIs(module.check_upstream_fa_availability, upstream)

    def test_exact_sampled_tokens_and_logprob_metadata(self):
        output = checked_vllm_output(
            response(),
            (7, 8),
            actor_version=5,
            route="route-5",
            sampling={"max_tokens": 2, "temperature": 1.0},
            version="0.11.0",
        )
        self.assertEqual(output.token_ids, (81, 99))
        self.assertEqual(output.logprobs, (-0.2, -0.3))
        self.assertEqual(output.raw_text, "B<eos>")
        self.assertEqual(output.stop_reason, 99)
        self.assertEqual(output.prompt_token_ids, (7, 8))
        self.assertEqual(output.logprob_convention, "processed_sampling")

    def test_prompt_route_and_convention_mismatch_fail(self):
        for change in (
            {"prompt_token_ids": [7, 9]},
            {"actor_version": 4},
            {"adapter_route": "old"},
            {"logprob_convention": "raw_logprobs"},
            {"logprobs": [-0.2]},
            {"logprobs": [float("nan"), -0.3]},
        ):
            with self.assertRaises(EpisodeExecutionError):
                checked_vllm_output(
                    {**response(), **change},
                    (7, 8),
                    actor_version=5,
                    route="route-5",
                    sampling={"max_tokens": 2, "temperature": 1.0},
                    version="0.11.0",
                )

    def test_version_guard_runs_before_engine_import(self):
        with patch("api_pipeline.vllm_worker.importlib.metadata.version", return_value="0.10.2"):
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                Worker().initialize({"config": {"version": "0.11.0"}})

    def test_separate_interpreter_preprocessing_versions_must_match(self):
        versions = {name: "synthetic-same-version" for name in PREPROCESSING_PACKAGES}
        self.assertEqual(validate_preprocessing_versions(versions, dict(versions)), versions)
        for package in PREPROCESSING_PACKAGES:
            with self.subTest(package=package):
                with self.assertRaisesRegex(RuntimeError, "differ from trainer"):
                    validate_preprocessing_versions(
                        versions, {**versions, package: "different-version"}
                    )
        for incomplete in (None, {}, {**versions, "numpy": None}):
            with self.assertRaises(RuntimeError):
                validate_preprocessing_versions(incomplete, versions)

    def test_base_precision_and_adapter_buffer_dtype_are_explicit(self):
        self.assertEqual(validate_vllm_config({}, trainer_precision="bf16")["dtype"], "bfloat16")
        with self.assertRaisesRegex(ValueError, "precision must match"):
            validate_vllm_config({}, trainer_precision="fp32")
        tensor = type("SyntheticTensor", (), {"shape": (1, 8, 16), "dtype": "synthetic-bfloat16"})()
        layer = type(
            "SyntheticLoRA", (), {"lora_a_stacked": [tensor], "lora_b_stacked": [tensor]}
        )()
        model = type(
            "SyntheticModel", (), {"named_modules": lambda self: [("language.layer", layer)]}
        )()
        receipt = inspect_lora_layout(model)
        self.assertEqual(receipt["lora_layer_count"], 1)
        self.assertEqual(receipt["lora_layers"][0]["a_dtypes"], ["synthetic-bfloat16"])
        self.assertEqual(receipt["lora_layers"][0]["b_dtypes"], ["synthetic-bfloat16"])


class FakeWorker:
    process = None

    def __init__(self):
        self.calls = []

    def call(self, message):
        self.calls.append(message)
        return [
            {
                **response(
                    request_id=row["request_id"],
                    route=message["adapter_route"],
                    version=message["actor_version"],
                    prompt=row["expected_prompt_ids"],
                ),
                "sampling_seed": row["sampling"].get("seed"),
            }
            for row in message["requests"]
        ]

    def close(self):
        pass


def queue_backend():
    # Bypass HF/model initialization: this checks application batching only.
    backend = object.__new__(VLLMBackend)
    backend.actor_version = backend.active_rollout_version = 5
    backend.active_route = "route-5"
    backend.active_lora_id = 1
    backend._closed = False
    backend._pending_generation = []
    backend._flush_task = None
    backend.in_flight_generations = 0
    backend._lock = asyncio.Lock()
    backend._metadata = {"vllm_version": "0.11.0"}
    backend.config = validate_vllm_config({})
    backend.worker = FakeWorker()
    return backend


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_compatible_requests_are_batched(self):
        backend = queue_backend()
        prompt = Rendered((7, 8), (), {}, "unexpanded chat")
        outputs = await asyncio.gather(
            *[
                backend.generate(
                    f"q-{index}",
                    prompt,
                    {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_tokens": 2},
                )
                for index in range(4)
            ]
        )
        self.assertEqual(len(backend.worker.calls), 1)
        self.assertEqual(len(backend.worker.calls[0]["requests"]), 4)
        self.assertTrue(all(item.token_ids == (81, 99) for item in outputs))
        self.assertEqual(backend.in_flight_generations, 0)
        await backend.close()

    async def test_unsynchronized_actor_and_truncation_fail(self):
        backend = queue_backend()
        prompt = Rendered((7, 8), (), {}, "unexpanded chat")
        backend.actor_version = 6
        with self.assertRaisesRegex(EpisodeExecutionError, "synchronized"):
            await backend.generate("q", prompt, {"max_tokens": 2})
        backend.actor_version = 5
        with self.assertRaisesRegex(EpisodeExecutionError, "full-support"):
            await backend.generate("q", prompt, {"max_tokens": 2, "temperature": 0.7})
        self.assertFalse(backend.worker.calls)
        await backend.close()

    async def test_unknown_backend_never_falls_back(self):
        args = type("Args", (), {"generation_backend": "unknown"})()
        with self.assertRaisesRegex(ValueError, "generation_backend"):
            await create_generation_backend(None, None, args, "/unused")

    async def test_request_seeds_follow_checkpointed_python_rng(self):
        state = random.getstate()
        prompt = Rendered((7, 8), (), {}, "unexpanded chat")
        try:
            backend = queue_backend()
            first = await backend.generate("q", prompt, {"max_tokens": 2})
            await backend.close()
            random.setstate(state)
            resumed = queue_backend()
            second = await resumed.generate("q", prompt, {"max_tokens": 2})
            self.assertEqual(first.sampling["seed"], second.sampling["seed"])
            self.assertEqual(
                second.sampling["seed"], resumed.worker.calls[0]["requests"][0]["sampling"]["seed"]
            )
            await resumed.close()
        finally:
            random.setstate(state)


if __name__ == "__main__":
    unittest.main()
