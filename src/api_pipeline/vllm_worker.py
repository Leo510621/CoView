"""Private vLLM 0.11.0 worker; no trainer or optimizer is constructed here.

The parent sets CUDA visibility before this module imports an inference engine.
IPC uses only an inherited local descriptor. stdout/stderr belong to the owned
worker log, so vLLM initialization output cannot corrupt response messages.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from .processor_profile import apply_small_policy_image_profile, small_policy_image_kwargs


PREPROCESSING_PACKAGES = ("transformers", "tokenizers", "Pillow", "numpy")


def preprocessing_versions():
    """Version the libraries that turn the same input pixels into model inputs."""
    result = {}
    for package in PREPROCESSING_PACKAGES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def validate_preprocessing_versions(trainer, worker):
    """A different processor environment must not masquerade as replay noise.

    Prompt IDs constrain text and image geometry, not normalized pixel values.
    Library equality is a prerequisite; the bounded real-example check still
    needs actual pixel/processor inspection and measured replay differences.
    """
    if (
        not isinstance(trainer, dict)
        or set(trainer) != set(PREPROCESSING_PACKAGES)
        or not isinstance(worker, dict)
        or set(worker) != set(PREPROCESSING_PACKAGES)
    ):
        raise RuntimeError(
            "trainer and rollout must declare complete preprocessing library versions"
        )
    mismatches = {
        package: {"trainer": trainer[package], "rollout": worker[package]}
        for package in PREPROCESSING_PACKAGES
        if not isinstance(trainer[package], str)
        or not trainer[package]
        or trainer[package] != worker[package]
    }
    if mismatches:
        raise RuntimeError(
            "rollout preprocessing library versions differ from trainer: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return dict(worker)


def inspect_lora_layout(model):
    """Small structural receipt returned by a supported named worker RPC."""
    layers = []
    for name, module in model.named_modules():
        weights = getattr(module, "lora_a_stacked", None)
        if weights is not None:
            if not isinstance(weights, (tuple, list)):
                weights = (weights,)
            b_weights = getattr(module, "lora_b_stacked", ())
            if not isinstance(b_weights, (tuple, list)):
                b_weights = (b_weights,)
            layers.append(
                {
                    "name": name,
                    "a_shapes": [list(value.shape) for value in weights],
                    "a_dtypes": [str(value.dtype) for value in weights],
                    "b_shapes": [list(value.shape) for value in b_weights],
                    "b_dtypes": [str(value.dtype) for value in b_weights],
                    "class": type(module).__name__,
                }
            )
    return {
        "model_class": type(model).__name__,
        "lora_layer_count": len(layers),
        "lora_layers": layers,
        "packed_modules_mapping": getattr(model, "packed_modules_mapping", {}),
    }


VISION_ATTENTION_PROFILE = "qwen2_5_vl_upstream_flash_attn_v011"
VISION_WORKER_CLASS = "api_pipeline.vllm_vision_worker.QwenVisionFlashWorker"


@contextmanager
def qwen_vision_sdpa_scope(qwen_module, sdpa_backend):
    """Override only Qwen vision constructor choices in the owned worker.

    Qwen2.5-VL 0.11 does not expose a vision-only engine argument. Its model
    constructor stores these choices in the vision transformer and each vision
    block. Restore both module references before any forward pass; language
    attention selection and global Transformers availability stay untouched.
    """
    original_selector = qwen_module.get_vit_attn_backend
    original_upstream = qwen_module.check_upstream_fa_availability
    if not callable(original_selector) or not callable(original_upstream):
        raise RuntimeError("reviewed Qwen vision constructor hooks are unavailable")

    def select_sdpa(*args, **kwargs):
        return sdpa_backend

    def no_upstream_flash_attention(*args, **kwargs):
        return False

    try:
        qwen_module.get_vit_attn_backend = select_sdpa
        qwen_module.check_upstream_fa_availability = no_upstream_flash_attention
        yield
    finally:
        qwen_module.get_vit_attn_backend = original_selector
        qwen_module.check_upstream_fa_availability = original_upstream


@contextmanager
def qwen_vision_flash_scope(qwen_module, sdpa_backend):
    """Route Qwen2.5-VL vision attention to the upstream flash_attn package.

    vLLM 0.11's bundled vllm_flash_attn rejects head size 80. Returning a non-FA
    choice from get_vit_attn_backend makes the constructor's own fallback select
    _Backend.FLASH_ATTN with use_upstream_fa=True when flash_attn imports. Only
    the vision constructor is affected; both hooks are restored afterwards.
    """
    original_selector = qwen_module.get_vit_attn_backend
    if not callable(original_selector):
        raise RuntimeError("reviewed Qwen vision constructor hook is unavailable")
    import flash_attn  # noqa: F401  (fail loudly if the extension cannot load)

    def select_fallback(*args, **kwargs):
        return sdpa_backend

    try:
        qwen_module.get_vit_attn_backend = select_fallback
        yield
    finally:
        qwen_module.get_vit_attn_backend = original_selector


def inspect_attention_layout(model):
    """Read actual vision and language implementations from the loaded engine."""
    vision, language = [], []
    for name, module in model.named_modules():
        kind = type(module).__name__
        if kind == "Qwen2_5_VisionAttention":
            backend = getattr(module, "attn_backend", None)
            vision.append(
                {
                    "name": name,
                    "class": kind,
                    "backend": getattr(backend, "name", str(backend)),
                    "use_upstream_fa": getattr(module, "use_upstream_fa", None),
                }
            )
        elif kind == "Attention" and hasattr(module, "impl"):
            backend = getattr(module, "backend", None)
            language.append(
                {
                    "name": name,
                    "class": kind,
                    "backend": getattr(backend, "name", str(backend)),
                    "implementation": type(module.impl).__name__,
                }
            )
    return {
        "model_class": type(model).__name__,
        "vision_attention": vision,
        "language_attention": language,
        "vision_compatibility_profile": getattr(model, "_coview_vision_attention_profile", None),
    }


def validate_attention_layout(layout, *, vision_backend="FLASH_ATTN"):
    """Require observed vision/language choices, not merely configured flags."""
    if not isinstance(layout, (list, tuple)) or not layout:
        raise RuntimeError("vLLM did not expose the actual attention layout")
    for worker in layout:
        vision, language = worker.get("vision_attention"), worker.get("language_attention")
        if not vision or not language:
            raise RuntimeError(
                "actual Qwen vision and language attention implementations are required"
            )
        if (
            vision_backend != "FLASH_ATTN"
            or worker.get("vision_compatibility_profile") != VISION_ATTENTION_PROFILE
        ):
            raise RuntimeError("the reviewed Qwen vision flash-attn profile is required")
        if any(
            row.get("backend") != vision_backend or row.get("use_upstream_fa") is not True
            for row in vision
        ):
            raise RuntimeError(
                "Qwen vision did not select FlashAttention via the upstream flash_attn extension"
            )
        if any(row.get("backend") != "FLASH_ATTN" for row in language):
            raise RuntimeError(
                "language attention differs from the explicitly selected FlashAttention backend"
            )
    return layout


class Worker:
    def __init__(self):
        self.llm = self.active_request = None
        self.active_version = None
        self.eos_ids = ()
        self.config = self.metadata = None
        self._used_ids = set()
        self._generation_serial = 0

    def initialize(self, message):
        if self.llm is not None:
            raise ValueError("the worker is already initialized")
        config = message["config"]
        version = importlib.metadata.version("vllm")
        if version.split("+", 1)[0] != "0.11.0" or config["version"] != "0.11.0":
            raise RuntimeError(
                "installed vLLM " + version + " does not match source-reviewed 0.11.0; no fallback"
            )
        if os.environ.get("VLLM_USE_V1") != "1":
            raise RuntimeError("processed sampling probabilities require the reviewed V1 sampler")
        if (
            config.get("attention_backend") != "FLASH_ATTN"
            or config.get("vision_attention_backend") != "FLASH_ATTN"
            or os.environ.get("VLLM_ATTENTION_BACKEND") != "FLASH_ATTN"
        ):
            raise RuntimeError("the owned worker requires FLASH_ATTN for both language and vision")
        if os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION", "0") != "0":
            raise RuntimeError(
                "receipt inspection requires named RPCs with unsafe callback serialization disabled"
            )
        image_kwargs = small_policy_image_kwargs(max_pixels=config["image_max_pixels"])
        processor_versions = validate_preprocessing_versions(
            message.get("preprocessing_versions"), preprocessing_versions()
        )
        started = time.perf_counter()
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        from vllm import LLM

        if torch.cuda.device_count() != 1:
            raise RuntimeError("the rollout worker requires one dedicated visible CUDA GPU")
        if config["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("the selected rollout GPU does not support BF16")
        model_path = str(Path(message["model"]).resolve(strict=True))
        tokenizer_path = str(Path(message["tokenizer"]).resolve(strict=True))
        model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        if getattr(model_config, "model_type", None) != "qwen2_5_vl":
            raise RuntimeError("the source-reviewed multimodal LoRA profile requires Qwen2.5-VL")
        source_processor = AutoProcessor.from_pretrained(
            tokenizer_path, local_files_only=True, **image_kwargs
        )
        apply_small_policy_image_profile(
            source_processor.image_processor, max_pixels=config["image_max_pixels"]
        )
        if source_processor.image_processor.to_dict() != message["processor_config"]:
            raise RuntimeError("serialized HF and rollout image processors differ")
        base_processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, **image_kwargs
        )
        apply_small_policy_image_profile(
            base_processor.image_processor, max_pixels=config["image_max_pixels"]
        )
        if base_processor.image_processor.to_dict() != message["processor_config"]:
            raise RuntimeError(
                "vLLM's base-path image processor differs from the trainer adapter processor"
            )
        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path,
            dtype=config["dtype"],
            tensor_parallel_size=1,
            seed=message["seed"],
            gpu_memory_utilization=config["gpu_memory_utilization"],
            max_model_len=config["max_model_len"],
            max_num_seqs=config["max_num_seqs"],
            max_num_batched_tokens=config["max_num_batched_tokens"],
            enforce_eager=config["enforce_eager"],
            enable_lora=True,
            max_lora_rank=config["max_lora_rank"],
            max_loras=1,
            max_cpu_loras=2,
            limit_mm_per_prompt={"image": config["max_images_per_prompt"], "video": 0},
            skip_mm_profiling=config["skip_mm_profiling"],
            enable_prefix_caching=False,
            mm_processor_kwargs=image_kwargs,
            generation_config="vllm",
            logprobs_mode="processed_logprobs",
            structured_outputs_config={"backend": "xgrammar"},
            disable_log_stats=False,
            trust_remote_code=False,
            worker_cls=VISION_WORKER_CLASS,
            additional_config={"coview_vision_attention_profile": VISION_ATTENTION_PROFILE},
        )
        attention_layout = self.llm.collective_rpc(
            "coview_inspect_attention_layout", timeout=config["request_timeout_s"]
        )
        validate_attention_layout(
            attention_layout, vision_backend=config["vision_attention_backend"]
        )
        engine = self.llm.llm_engine
        for method in ("add_lora", "remove_lora", "list_loras"):
            if not callable(getattr(engine, method, None)):
                raise RuntimeError(
                    "installed vLLM engine lacks required supported LoRA API: " + method
                )
        declared_mode = getattr(engine.model_config, "logprobs_mode", None)
        if declared_mode != "processed_logprobs":
            raise RuntimeError("vLLM engine did not enable processed sampling log probabilities")
        lora_dtype = engine.vllm_config.lora_config.lora_dtype
        expected_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, use_fast=True
        )
        actual_tokenizer = self.llm.get_tokenizer()
        if (
            actual_tokenizer.get_vocab() != expected_tokenizer.get_vocab()
            or actual_tokenizer.all_special_ids != expected_tokenizer.all_special_ids
            or base_processor.tokenizer.get_vocab() != expected_tokenizer.get_vocab()
            or base_processor.tokenizer.all_special_ids != expected_tokenizer.all_special_ids
        ):
            raise RuntimeError(
                "vLLM tokenizer vocabulary/special tokens differ from the trainer snapshot"
            )
        self.config = config
        self.eos_ids = tuple(message["eos_token_ids"])
        self.model_path = model_path
        self.metadata = {
            "vllm_version": version,
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "peft_version": _optional_version("peft"),
            "model": model_path,
            "tokenizer_source": tokenizer_path,
            "model_architectures": list(getattr(model_config, "architectures", ()) or ()),
            "gpu_name": torch.cuda.get_device_name(0),
            "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "dtype": config["dtype"],
            "tensor_parallel_size": 1,
            "effective_model_dtype": str(engine.model_config.dtype),
            "attention_backend_requested": config["attention_backend"],
            "attention_layout": attention_layout,
            "vision_attention_implementation": "torch.nn.functional.scaled_dot_product_attention",
            "vision_attention_compatibility_profile": VISION_ATTENTION_PROFILE,
            "worker_class": VISION_WORKER_CLASS,
            "receipt_transport": "vllm.collective_rpc_named_worker_methods",
            "serialized_callbacks_used": False,
            "insecure_serialization_allowed": False,
            "upstream_flash_attn_selected": False,
            "language_attention_backend_checked": True,
            "effective_lora_dtype": str(lora_dtype),
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "max_model_len": config["max_model_len"],
            "logprob_convention": "processed_sampling",
            "logprobs_mode": declared_mode,
            "tokenizer_vocabulary_and_special_tokens_equal": True,
            "processor_configuration_equal": True,
            "processor_use_fast": False,
            "image_max_pixels": config["image_max_pixels"],
            "limit_mm_per_prompt": {"image": config["max_images_per_prompt"], "video": 0},
            "skip_mm_profiling": config["skip_mm_profiling"],
            "preprocessing_versions": processor_versions,
            "preprocessing_library_versions_equal": True,
            "initialization_seconds": time.perf_counter() - started,
            "source_reviewed_version": "0.11.0",
        }
        return self.metadata

    def synchronize(self, message):
        if self.llm is None:
            raise RuntimeError("initialize the engine before loading an adapter")
        from safetensors import safe_open
        from vllm.lora.request import LoRARequest

        snapshot = message["snapshot"]
        path = Path(snapshot["path"]).resolve(strict=True)
        receipt = json.loads((path / "rollout-policy.json").read_text(encoding="utf-8"))
        if receipt != snapshot:
            raise RuntimeError("the published adapter receipt changed before loading")
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        if str(Path(config["base_model_name_or_path"]).resolve()) != self.model_path:
            raise RuntimeError("rollout adapter declares a different model base")
        if (
            config["r"] != snapshot["rank"]
            or config["lora_alpha"] != snapshot["alpha"]
            or set(config.get("target_modules", ())) != {"q_proj", "k_proj", "v_proj", "o_proj"}
        ):
            raise RuntimeError("rollout adapter configuration differs from the trainer receipt")
        lora_id = snapshot["lora_id"]
        if type(lora_id) is not int or lora_id < 1 or lora_id in self._used_ids:
            raise RuntimeError("every adapter refresh needs a new routing identity")
        with safe_open(
            str(path / "adapter_model.safetensors"), framework="pt", device="cpu"
        ) as stored:
            shapes = {name: list(stored.get_slice(name).get_shape()) for name in stored.keys()}
        if shapes != {row["name"]: row["shape"] for row in snapshot["tensor_structure"]}:
            raise RuntimeError(
                "rollout adapter tensor structure differs from the published receipt"
            )
        started = time.perf_counter()
        previous = self.active_request
        self.active_request = self.active_version = None
        engine = self.llm.llm_engine
        if previous is not None:
            engine.remove_lora(previous.lora_int_id)
            if previous.lora_int_id in engine.list_loras():
                raise RuntimeError("vLLM retained the previous adapter routing identity")
        if self.llm.reset_prefix_cache() is False:
            raise RuntimeError("vLLM could not reset its idle prefix cache")
        request = LoRARequest(snapshot["route"], lora_id, str(path))
        if not engine.add_lora(request) or lora_id not in engine.list_loras():
            raise RuntimeError("vLLM failed to load the complete new adapter")
        layout = self.llm.collective_rpc(
            "coview_inspect_lora_layout", timeout=self.config["request_timeout_s"]
        )
        if not layout or any(row["lora_layer_count"] < 1 for row in layout):
            raise RuntimeError("vLLM did not install LoRA-enabled model layers")
        storage_dtypes = sorted({row["dtype"] for row in snapshot["tensor_structure"]})
        buffer_dtypes = sorted(
            {
                dtype
                for worker in layout
                for layer in worker["lora_layers"]
                for dtype in (*layer["a_dtypes"], *layer["b_dtypes"])
            }
        )
        self.active_request, self.active_version = request, snapshot["actor_version"]
        self._used_ids.add(lora_id)
        return {
            "active_rollout_version": self.active_version,
            "active_adapter_route": request.lora_name,
            "active_lora_id": lora_id,
            "previous_lora_id": previous.lora_int_id if previous else None,
            "synchronization_seconds": time.perf_counter() - started,
            "registered_lora_ids": sorted(engine.list_loras()),
            "loaded_parameter_structure": layout,
            "adapter_snapshot_storage_dtypes": storage_dtypes,
            "engine_lora_buffer_dtypes": buffer_dtypes,
            "engine_lora_buffers_match_snapshot_dtype": storage_dtypes == buffer_dtypes,
            "snapshot_tensor_structure_checked": True,
            "engine_registered_adapter_checked": True,
            "receipt_transport": "vllm.collective_rpc_named_worker_methods",
            "serialized_callbacks_used": False,
            "engine_buffer_values_independently_compared": False,
            "prefix_cache_reset": True,
        }

    def generate(self, message):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        from .action_constraints import validate_constraint

        if (
            self.active_request is None
            or message["actor_version"] != self.active_version
            or message["adapter_route"] != self.active_request.lora_name
        ):
            raise RuntimeError("the requested rollout policy is not active")
        requests = message["requests"]
        prompts, parameters = [], []
        self._generation_serial += 1
        for index, row in enumerate(requests):
            params = row["sampling"]
            temperature = params["temperature"]
            if temperature > 0 and (
                temperature != 1 or params["top_p"] != 1 or params["top_k"] != 0
            ):
                raise RuntimeError("unsupported truncated/tempered vLLM training distribution")
            prompt = {"prompt": row["prompt"]}
            if row["images"]:
                prompt["multi_modal_data"] = {"image": row["images"]}
                # Explicit identifiers prevent reuse under a changed application
                # image identity; no application content fingerprints are made.
                prompt["multi_modal_uuids"] = {
                    "image": [
                        f"{message['adapter_route']}/{row['request_id']}/{self._generation_serial}/{index}/{image_index}"
                        for image_index in range(len(row["images"]))
                    ]
                }
            prompt["mm_processor_kwargs"] = small_policy_image_kwargs(
                row["mm_processor_kwargs"], max_pixels=self.config["image_max_pixels"]
            )
            prompts.append(prompt)
            constraint = params.get("constraint")
            structured = (
                StructuredOutputsParams(grammar=validate_constraint(constraint)["grammar"])
                if constraint is not None
                else None
            )
            parameters.append(
                SamplingParams(
                    n=1,
                    temperature=temperature,
                    top_p=params["top_p"],
                    top_k=-1 if params["top_k"] == 0 else params["top_k"],
                    max_tokens=params["max_tokens"],
                    seed=params["seed"],
                    logprobs=0,
                    detokenize=True,
                    skip_special_tokens=False,
                    spaces_between_special_tokens=False,
                    stop_token_ids=list(self.eos_ids),
                    ignore_eos=False,
                    include_stop_str_in_output=True,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    repetition_penalty=1.0,
                    structured_outputs=structured,
                )
            )
        started = time.perf_counter()
        outputs = self.llm.generate(
            prompts, parameters, use_tqdm=False, lora_request=self.active_request
        )
        elapsed = time.perf_counter() - started
        if len(outputs) != len(requests):
            raise RuntimeError("vLLM returned a different batch size")
        result = []
        for output, request in zip(outputs, requests):
            if tuple(output.prompt_token_ids or ()) != tuple(request["expected_prompt_ids"]):
                raise RuntimeError(
                    "vLLM expanded image/template tokens differ from the HF replay prefix"
                )
            if not output.finished or len(output.outputs) != 1:
                raise RuntimeError("vLLM must return one completed sampled trajectory")
            completion = output.outputs[0]
            tokens = list(completion.token_ids)
            if completion.logprobs is None or len(tokens) != len(completion.logprobs):
                raise RuntimeError("vLLM omitted sampled-token log probabilities")
            logprobs = []
            for token, candidates in zip(tokens, completion.logprobs):
                if candidates is None or token not in candidates:
                    raise RuntimeError("vLLM output lacks the actually sampled token's probability")
                value = float(candidates[token].logprob)
                if not math.isfinite(value) or value > 0:
                    raise RuntimeError("vLLM sampled probability is invalid")
                logprobs.append(value)
            convention = (
                "processed_sampling"
                if request["sampling"]["temperature"] > 0
                else "model_distribution_greedy_diagnostic"
            )
            result.append(
                {
                    "request_id": request["request_id"],
                    "token_ids": tokens,
                    "logprobs": logprobs,
                    "prompt_token_ids": list(output.prompt_token_ids),
                    "raw_text": completion.text,
                    "finish_reason": completion.finish_reason,
                    "stop_reason": completion.stop_reason,
                    "actor_version": self.active_version,
                    "adapter_route": self.active_request.lora_name,
                    "logprob_convention": convention,
                    "elapsed_seconds": elapsed,
                    "batch_size": len(requests),
                    "sampling_seed": request["sampling"]["seed"],
                    "constraint_version": (request["sampling"].get("constraint") or {}).get(
                        "version"
                    ),
                    "generation_batch_id": f"{message['adapter_route']}/batch-{self._generation_serial}",
                }
            )
        return result


def _optional_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args(argv)

    # Finalizers run on an owned-worker termination, including parent death on
    # Linux.  No process outside this worker's own engine tree is addressed.
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    if sys.platform.startswith("linux"):
        import ctypes

        parent_pid = os.getppid()
        if str(parent_pid) != os.environ.get("COVIEW_ROLLOUT_PARENT_PID"):
            raise SystemExit("trainer exited before rollout-worker startup")
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise RuntimeError("cannot bind the owned vLLM worker lifetime to its parent")
        if os.getppid() != parent_pid:
            raise SystemExit("trainer exited during rollout-worker startup")
    connection = Connection(args.fd)
    worker = Worker()
    try:
        while True:
            try:
                message = connection.recv()
            except EOFError:
                break
            rpc_id = message.get("rpc_id")
            command = message.get("command")
            try:
                if command == "close":
                    connection.send({"rpc_id": rpc_id, "ok": True, "result": {"closed": True}})
                    break
                if command not in {"initialize", "synchronize", "generate"}:
                    raise ValueError("unknown private worker command")
                result = getattr(worker, command)(message)
                connection.send({"rpc_id": rpc_id, "ok": True, "result": result})
            except Exception as error:
                traceback.print_exc()
                connection.send(
                    {
                        "rpc_id": rpc_id,
                        "ok": False,
                        "error": type(error).__name__ + ": " + str(error),
                    }
                )
                # Partial load/failed generation never routes later requests.
                if command in {"initialize", "synchronize"}:
                    break
    finally:
        if worker.llm is not None:
            # v0.11.0 EngineCoreClient.shutdown closes only engines/resources
            # created by this private LLM instance, on normal exit and IPC EOF.
            worker.llm.llm_engine.engine_core.shutdown()
        connection.close()


if __name__ == "__main__":
    main()
