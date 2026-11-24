"""Versioned vLLM generation with the existing HF scorer and trainer.

The source-reviewed profile is vLLM 0.11.0/V1.  This is not a claim that the
server has that version or that a GPU check has passed.  Startup checks the
installed version and the adapter/model/processor boundary before generation.

Official sources used for the adapter API and probability convention:
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/engine/llm_engine.py
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/sample/sampler.py
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/models/qwen2_5_vl.py
https://docs.vllm.ai/en/v0.11.0/features/lora.html
"""

from __future__ import annotations

import asyncio
import json
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import shutil
import sys
import threading
import time
import uuid

from collab_vlm.research_plan.agent_loop import EpisodeExecutionError, Generation
from collab_vlm.research_plan.inference import HFBackend
from collab_vlm.decoding import generation_eos_ids
from .processor_profile import SMALL_POLICY_MAX_PIXELS, small_policy_image_kwargs


VLLM_DEFAULTS = {
    "cuda_visible_devices": "1",
    "python": None,
    "dtype": "bfloat16",
    "attention_backend": "FLASH_ATTN",
    "vision_attention_backend": "FLASH_ATTN",
    "image_max_pixels": SMALL_POLICY_MAX_PIXELS,
    "max_images_per_prompt": 2,
    "skip_mm_profiling": False,
    "gpu_memory_utilization": 0.75,
    "max_model_len": 8192,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 8192,
    "tensor_parallel_size": 1,
    "max_lora_rank": 8,
    "enforce_eager": True,
    "startup_timeout_s": 300.0,
    "request_timeout_s": 300.0,
    "version": "0.11.0",
}


def validate_vllm_config(
    supplied, *, trainer_devices=None, trainer_precision=None, rank=None, lora_rank=None
):
    if lora_rank is not None:
        if rank is not None and rank != lora_rank:
            raise ValueError("conflicting vLLM adapter ranks")
        rank = lora_rank
    if not isinstance(supplied, dict) or set(supplied) - set(VLLM_DEFAULTS):
        raise ValueError("unknown vLLM configuration fields")
    config = {**VLLM_DEFAULTS, **supplied}
    if config["version"] != "0.11.0":
        raise ValueError("only the source-reviewed vLLM 0.11.0 profile is implemented")
    devices = config["cuda_visible_devices"]
    if (
        type(devices) is not str
        or not devices
        or any(re.fullmatch(r"[0-9]+", part.strip()) is None for part in devices.split(","))
    ):
        raise ValueError("vLLM requires explicit physical CUDA indices")
    rollout = [str(int(part.strip())) for part in devices.split(",")]
    if (
        len(set(rollout)) != len(rollout)
        or len(rollout) != 1
        or config["tensor_parallel_size"] != 1
    ):
        raise ValueError("the initial vLLM profile uses exactly one dedicated GPU and TP=1")
    trainer = (
        set()
        if trainer_devices is None
        else {
            str(int(part.strip())) if re.fullmatch(r"[0-9]+", part.strip()) else part.strip()
            for part in trainer_devices.split(",")
        }
    )
    if set(rollout) & trainer:
        raise ValueError("vLLM and the trainer need disjoint explicit GPUs in this profile")
    if config["dtype"] != "bfloat16":
        raise ValueError(
            "the native FlashAttention vLLM profile requires bfloat16; HF remains configurable separately"
        )
    if config["attention_backend"] != "FLASH_ATTN":
        raise ValueError(
            "the source-reviewed Qwen2.5-VL profile explicitly selects language FLASH_ATTN"
        )
    if config["vision_attention_backend"] != "FLASH_ATTN":
        raise ValueError(
            "the Qwen2.5-VL head-80 profile uses vision FLASH_ATTN via upstream flash_attn"
        )
    small_policy_image_kwargs(max_pixels=config["image_max_pixels"])
    if (
        type(config["max_images_per_prompt"]) is not int
        or not 1 <= config["max_images_per_prompt"] <= 25
    ):
        raise ValueError("vLLM max_images_per_prompt must be between 1 and 25")
    if type(config["skip_mm_profiling"]) is not bool:
        raise ValueError("vLLM skip_mm_profiling must be boolean")
    if trainer_precision is not None:
        expected_dtype = {"bf16": "bfloat16", "fp32": "float32"}.get(trainer_precision)
        if expected_dtype is None or config["dtype"] != expected_dtype:
            raise ValueError("trainer and rollout base-model precision must match explicitly")
    for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "max_lora_rank"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("vLLM " + key + " must be a positive integer")
    if rank is not None and config["max_lora_rank"] < rank:
        raise ValueError("vLLM max_lora_rank is below the actual adapter rank")
    if config["max_num_batched_tokens"] < config["max_model_len"]:
        raise ValueError("vLLM batch-token capacity must cover a complete context")
    for key in ("gpu_memory_utilization", "startup_timeout_s", "request_timeout_s"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("vLLM " + key + " must be finite and positive")
    if config["gpu_memory_utilization"] > 0.80:
        raise ValueError("the vLLM profile reserves at least 20% GPU memory headroom")
    if type(config["enforce_eager"]) is not bool:
        raise ValueError("vLLM enforce_eager must be boolean")
    if config["python"] is not None and (
        type(config["python"]) is not str or not config["python"].strip()
    ):
        raise ValueError("vLLM python must be a path or null")
    config["cuda_visible_devices"] = ",".join(rollout)
    return config


def checked_vllm_output(row, expected_prompt, *, actor_version, route, sampling, version):
    """Validate an engine response without decoding/re-tokenizing sampled IDs."""
    if row.get("actor_version") != actor_version or row.get("adapter_route") != route:
        raise EpisodeExecutionError("vLLM output came from a different policy/adapter route")
    prompt_ids = tuple(row.get("prompt_token_ids", ()))
    if prompt_ids != tuple(expected_prompt):
        raise EpisodeExecutionError(
            "vLLM multimodal prompt IDs differ from the HF processor; replay is unsafe"
        )
    ids, scores = tuple(row.get("token_ids", ())), tuple(row.get("logprobs", ()))
    if not ids or len(ids) != len(scores) or len(ids) > sampling["max_tokens"]:
        raise EpisodeExecutionError(
            "vLLM sampled token/logprob alignment or generation length is invalid"
        )
    if any(type(token) is not int or token < 0 for token in ids):
        raise EpisodeExecutionError("vLLM returned invalid sampled token IDs")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value > 0 for value in scores
    ):
        raise EpisodeExecutionError("vLLM must return finite sampled-token log probabilities")
    convention = (
        "processed_sampling"
        if sampling["temperature"] > 0
        else "model_distribution_greedy_diagnostic"
    )
    if row.get("logprob_convention") != convention:
        raise EpisodeExecutionError(
            "vLLM response did not declare processed sampling log probabilities"
        )
    if row.get("constraint_version") != (sampling.get("constraint") or {}).get("version"):
        raise EpisodeExecutionError("vLLM did not acknowledge the requested action grammar")
    if "seed" in sampling and row.get("sampling_seed") != sampling["seed"]:
        raise EpisodeExecutionError("vLLM response does not bind the actual request sampling seed")
    if type(row.get("raw_text")) is not str or row.get("finish_reason") not in {"stop", "length"}:
        raise EpisodeExecutionError("vLLM output lacks raw text or a supported finish reason")
    return Generation(
        ids,
        scores,
        actor_version,
        raw_text=row["raw_text"],
        finish_reason=row["finish_reason"],
        stop_reason=row.get("stop_reason"),
        sampling=dict(sampling),
        elapsed_seconds=row.get("elapsed_seconds"),
        backend="vllm",
        backend_version=version,
        logprob_convention=convention,
        adapter_route=route,
        prompt_token_ids=prompt_ids,
        batch_size=row.get("batch_size", 1),
        generation_batch_id=row.get("generation_batch_id"),
    )


class _OwnedWorker:
    """Private inherited-FD IPC, with no listening network service or credentials."""

    def __init__(self, config, root):
        self.config, self.root = config, Path(root)
        self.process = self.connection = self.log = None
        self.sequence = 0
        self._rpc_lock = threading.Lock()
        self._unusable = threading.Event()
        self._close_requested = threading.Event()

    def start(self, initialization):
        self.root.mkdir(parents=True, exist_ok=True)
        parent, child = socket.socketpair()
        self.connection = Connection(parent.detach())
        fd = child.fileno()
        environment = dict(os.environ)
        for key in list(environment):
            if any(
                part in key.upper()
                for part in (
                    "API_KEY",
                    "ACCESS_TOKEN",
                    "AUTH_TOKEN",
                    "PASSWORD",
                    "SECRET",
                    "AUTHORIZATION",
                )
            ) or key.upper().endswith("_TOKEN"):
                environment.pop(key, None)
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": self.config["cuda_visible_devices"],
                "VLLM_USE_V1": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "VLLM_ATTENTION_BACKEND": self.config["attention_backend"],
                "VLLM_ALLOW_INSECURE_SERIALIZATION": "0",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "COVIEW_ROLLOUT_PARENT_PID": str(os.getpid()),
            }
        )
        # The child imports torch only after this clean environment is installed.
        self.log = (self.root / "vllm-worker.log").open("a", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                [
                    self.config["python"] or sys.executable,
                    "-m",
                    "api_pipeline.vllm_worker",
                    "--fd",
                    str(fd),
                ],
                env=environment,
                pass_fds=(fd,),
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            child.close()
        return self.call(
            {"command": "initialize", **initialization}, self.config["startup_timeout_s"]
        )

    def call(self, payload, timeout=None):
        with self._rpc_lock:
            if self._unusable.is_set():
                raise EpisodeExecutionError(
                    "owned vLLM worker is unusable after an IPC failure; no fallback"
                )
            if self._close_requested.is_set() and payload.get("command") != "close":
                raise EpisodeExecutionError("owned vLLM worker is closing; new RPCs are rejected")
            process = self.process
            if process is None or process.poll() is not None:
                raise EpisodeExecutionError(
                    "owned vLLM worker is not running; inspect vllm-worker.log"
                )
            duration = self.config["request_timeout_s"] if timeout is None else timeout
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                raise ValueError("vLLM RPC timeout must be finite and positive")
            self.sequence += 1
            request = {**payload, "rpc_id": self.sequence}
            expired = threading.Event()
            deadline = time.monotonic() + duration

            def expire():
                expired.set()
                self._unusable.set()
                if process.poll() is None:
                    try:
                        # Closing the owned peer also releases a blocked send of
                        # a large image payload, before poll() is ever reached.
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            watchdog = threading.Timer(duration, expire)
            watchdog.daemon = True
            watchdog.start()
            try:
                self.connection.send(request)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self.connection.poll(remaining):
                    expire()
                    raise TimeoutError(
                        "vLLM total RPC deadline expired; owned worker terminated, no fallback"
                    )
                reply = self.connection.recv()
                if expired.is_set() or time.monotonic() > deadline:
                    expire()
                    raise TimeoutError(
                        "vLLM total RPC deadline expired; owned worker terminated, no fallback"
                    )
                if reply.get("rpc_id") != self.sequence:
                    self._unusable.set()
                    raise EpisodeExecutionError("vLLM worker response identifier mismatch")
                if not reply.get("ok"):
                    raise EpisodeExecutionError(
                        "vLLM worker rejected the operation: " + str(reply.get("error"))
                    )
                return reply["result"]
            except (EOFError, BrokenPipeError, OSError) as error:
                self._unusable.set()
                if expired.is_set():
                    raise TimeoutError(
                        "vLLM total RPC deadline expired; owned worker terminated, no fallback"
                    ) from error
                raise EpisodeExecutionError(
                    "vLLM worker IPC failed; inspect vllm-worker.log"
                ) from error
            finally:
                watchdog.cancel()
                watchdog.join(timeout=1)
                if expired.is_set():
                    raise TimeoutError(
                        "vLLM total RPC deadline expired; owned worker terminated, no fallback"
                    )

    def close(self):
        self._close_requested.set()
        process = self.process
        if process is not None and process.poll() is None:
            try:
                if self._rpc_lock.locked() or self._unusable.is_set():
                    raise EpisodeExecutionError("closing a busy or unusable owned worker")
                self.call({"command": "close"}, timeout=10)
                process.wait(timeout=10)
            except (Exception, KeyboardInterrupt):
                # Only the private session created above is terminated.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
        if self.connection is not None:
            self.connection.close()
        if self.log is not None:
            self.log.close()
        self.process = None


class VLLMBackend(HFBackend):
    """HF rendering/scoring/replay plus version-separated vLLM generation."""

    supports_concurrent_generation = True

    def __init__(self, model, processor, args, root, *, actor_version=0):
        super().__init__(model, processor, actor_version=actor_version)
        self.requested_backend = self.actual_backend = "vllm"
        self.config = validate_vllm_config(
            dict(getattr(args, "vllm", {})),
            trainer_devices=getattr(
                args, "cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES")
            ),
            trainer_precision=getattr(args, "model_precision", None),
            rank=args.lora_rank,
        )
        image_processor = self.processor.image_processor
        small_policy_image_kwargs(
            {
                "min_pixels": image_processor.min_pixels,
                "max_pixels": image_processor.max_pixels,
                "size": dict(image_processor.size),
            },
            max_pixels=self.config["image_max_pixels"],
        )
        self.base_path = str(Path(args.model).resolve(strict=True))
        self.seed = args.seed
        self.root = Path(root) / "rollout-engine"
        self.snapshot_root = self.root / "adapters"
        self.worker = _OwnedWorker(self.config, self.root)
        self._lock = asyncio.Lock()
        self._serial = 0
        self._run_id = uuid.uuid4().hex
        self.active_rollout_version = self.active_route = self.active_lora_id = None
        self._metadata = {}
        self._closed = False
        self._published_snapshots = []
        self._pending_generation = []
        self._flush_task = None
        self.in_flight_generations = 0
        self.cache_capacity = max(32, getattr(getattr(args, "limits", None), "group_size", 4) * 8)

    def _snapshot(self, policy_version):
        """Publish adapter-only files atomically and check exact saved values."""
        import torch
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file

        configurations = getattr(self.model, "peft_config", {})
        if set(configurations) != {"default"}:
            raise EpisodeExecutionError(
                "vLLM synchronization requires one ordinary default PEFT adapter"
            )
        config = configurations["default"]
        declared = getattr(config, "base_model_name_or_path", None)
        if not declared or str(Path(declared).resolve()) != self.base_path:
            raise EpisodeExecutionError("trainer adapter declares a different base model")
        if set(getattr(config, "target_modules", ())) != {"q_proj", "k_proj", "v_proj", "o_proj"}:
            raise EpisodeExecutionError("vLLM profile requires ordinary language q/k/v/o LoRA")
        if (
            getattr(config, "use_dora", False)
            or getattr(config, "modules_to_save", None)
            or getattr(config, "rank_pattern", None)
            or getattr(config, "alpha_pattern", None)
            or getattr(config, "use_rslora", False)
            or getattr(config, "lora_bias", False)
            or getattr(config, "fan_in_fan_out", False)
            or getattr(config, "bias", "none") != "none"
        ):
            raise EpisodeExecutionError("unsupported PEFT variant for the vLLM rollout profile")
        self._serial += 1
        route = f"coview-{self._run_id}-policy-{policy_version}-load-{self._serial}"
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        staging = self.snapshot_root / (route + ".partial")
        final = self.snapshot_root / route
        staging.mkdir(exist_ok=False)
        self.model.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
        self.processor.save_pretrained(staging)
        expected = get_peft_model_state_dict(self.model)
        actual = load_file(str(staging / "adapter_model.safetensors"), device="cpu")
        if set(actual) != set(expected) or any(
            not torch.equal(actual[name], value.detach().cpu()) for name, value in expected.items()
        ):
            raise EpisodeExecutionError(
                "published rollout adapter differs from the complete trainer adapter"
            )
        if any(any(part in name.lower() for part in ("visual", "vision")) for name in actual):
            raise EpisodeExecutionError("vision LoRA is outside the source-reviewed vLLM profile")
        metadata = {
            "route": route,
            "lora_id": self._serial,
            "actor_version": policy_version,
            "path": str(final),
            "base_model": self.base_path,
            "rank": config.r,
            "alpha": config.lora_alpha,
            "tensor_structure": [
                {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in actual.items()
            ],
            "saved_values_equal_trainer": True,
        }
        (staging / "rollout-policy.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(final)
        return metadata

    async def start(self):
        try:
            async with self._lock:
                from .vllm_worker import preprocessing_versions

                snapshot = self._snapshot(self.actor_version)
                initialization = {
                    "config": self.config,
                    "model": self.base_path,
                    "tokenizer": snapshot["path"],
                    "seed": self.seed,
                    "eos_token_ids": list(generation_eos_ids(self.model, self.tokenizer)),
                    "preprocessing_versions": preprocessing_versions(),
                    "processor_config": self.processor.image_processor.to_dict(),
                }
                self._metadata = await asyncio.to_thread(self.worker.start, initialization)
                return await self._activate(snapshot, same_weight_reload=False)
        except BaseException:
            await self.close()
            raise

    async def _activate(self, snapshot, *, same_weight_reload):
        result = await asyncio.to_thread(
            self.worker.call, {"command": "synchronize", "snapshot": snapshot}
        )
        if (
            result.get("active_rollout_version") != self.actor_version
            or result.get("active_adapter_route") != snapshot["route"]
            or result.get("active_lora_id") != snapshot["lora_id"]
        ):
            raise EpisodeExecutionError(
                "vLLM did not activate the complete requested policy version"
            )
        self.active_rollout_version = self.actor_version
        self.active_route, self.active_lora_id = snapshot["route"], snapshot["lora_id"]
        self._metadata.update(result)
        self._published_snapshots.append(snapshot["path"])
        # Retain the initialization tokenizer source and two most recent LoRA
        # snapshots, rather than retaining one adapter file per future update.
        protected = {self._published_snapshots[0], *self._published_snapshots[-2:]}
        for old_path in self._published_snapshots[:-2]:
            old = Path(old_path)
            if old_path not in protected and old.parent == self.snapshot_root and old.is_dir():
                shutil.rmtree(old)
        self._published_snapshots = [
            path for path in self._published_snapshots if path in protected
        ]
        from .debug import emit

        event = {
            **self.backend_info(),
            "snapshot": snapshot["path"],
            "saved_values_equal_trainer": True,
            "same_weight_reload": same_weight_reload,
            "parameter_update_executed_by_sync": False,
            "snapshot_retention": "initial tokenizer source plus latest two adapters",
        }
        emit("debug_rollout_synchronization", output=event)
        return event

    async def synchronize(self, policy_version, *, force=False):
        if type(policy_version) is not int or policy_version != self.actor_version:
            raise EpisodeExecutionError(
                "synchronization version must equal the trainer actor version"
            )
        async with self._lock:
            if self._closed:
                raise EpisodeExecutionError("vLLM backend is closed")
            if self.active_rollout_version == policy_version and not force:
                return {**self.backend_info(), "synchronization": "already_current"}
            same_weights = self.active_rollout_version == policy_version
            snapshot = self._snapshot(policy_version)
            # No request can run while the complete snapshot is loaded.
            self.active_rollout_version = self.active_route = self.active_lora_id = None
            return await self._activate(snapshot, same_weight_reload=same_weights)

    def backend_info(self):
        return {
            "requested_backend": "vllm",
            "actual_backend": "vllm",
            "backend_version": self._metadata.get("vllm_version"),
            "fallback_reason": None,
            "source_reviewed_version": "0.11.0",
            "actor_version": self.actor_version,
            "active_rollout_version": self.active_rollout_version,
            "active_adapter_route": self.active_route,
            "active_lora_id": self.active_lora_id,
            "active_policy_version": self.active_rollout_version,
            "active_adapter_identity": self.active_route,
            "logprob_convention": "processed_sampling",
            "separate_rollout_model": True,
            "worker_pid": self.worker.process.pid if self.worker.process else None,
            "gpu_allocation": self.config["cuda_visible_devices"],
            "memory_utilization": self.config["gpu_memory_utilization"],
            "attention_backend_requested": self.config["attention_backend"],
            "vision_attention_backend_requested": self.config["vision_attention_backend"],
            "image_max_pixels": self.config["image_max_pixels"],
            "max_images_per_prompt": self.config["max_images_per_prompt"],
            "skip_mm_profiling": self.config["skip_mm_profiling"],
            "actual_attention_layout": self._metadata.get("attention_layout"),
            "in_flight_generations": self.in_flight_generations,
            "sampling_seed_source": "checkpointed trainer Python RNG; explicit per-request seed",
            "engine": self._metadata,
        }

    async def generate(self, request_id, prompt, sampling):
        if self._closed:
            raise EpisodeExecutionError("vLLM backend is closed")
        # Same-question rollouts can reach this await together.  A single loop
        # yield combines compatible contract/answer requests for LLM.generate.
        future = asyncio.get_running_loop().create_future()
        self._pending_generation.append(((request_id, prompt, sampling), future))
        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._flush_generation_queue())
        return await future

    async def _flush_generation_queue(self):
        await asyncio.sleep(0)
        pending, self._pending_generation = self._pending_generation, []
        self._flush_task = None
        active = [(request, future) for request, future in pending if not future.cancelled()]
        if not active:
            return
        try:
            self.in_flight_generations += len(active)
            outputs = await self.generate_batch([request for request, _ in active])
            for (_, future), output in zip(active, outputs):
                if not future.done():
                    future.set_result(output)
        except BaseException as error:
            for _, future in active:
                if not future.done():
                    future.set_exception(error)
        finally:
            self.in_flight_generations -= len(active)

    async def generate_batch(self, requests):
        if not requests:
            return []
        async with self._lock:
            if (
                self._closed
                or self.active_rollout_version != self.actor_version
                or self.active_route is None
            ):
                raise EpisodeExecutionError(
                    "vLLM generation is blocked until the current trainer policy is synchronized"
                )
            payload = []
            for request_id, prompt, sampling in requests:
                if prompt.prompt_text is None:
                    raise EpisodeExecutionError("vLLM requires the original unexpanded chat text")
                if set(sampling) - {"temperature", "top_p", "top_k", "max_tokens", "constraint"}:
                    raise EpisodeExecutionError("unsupported generation sampling option")
                if sampling.get("constraint") is not None:
                    from .action_constraints import validate_constraint

                    validate_constraint(sampling["constraint"])
                params = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, **sampling}
                if (
                    type(params.get("max_tokens")) is not int
                    or params["max_tokens"] < 1
                    or len(prompt.token_ids) + params["max_tokens"] > self.config["max_model_len"]
                ):
                    raise EpisodeExecutionError(
                        "vLLM context/generation bound exceeded; evidence is never truncated"
                    )
                temperature = params["temperature"]
                if (
                    type(temperature) not in (int, float)
                    or not math.isfinite(temperature)
                    or temperature < 0
                ):
                    raise EpisodeExecutionError("invalid vLLM temperature")
                if temperature > 0 and (
                    temperature != 1 or params["top_p"] != 1 or params["top_k"] != 0
                ):
                    raise EpisodeExecutionError(
                        "vLLM RL initially supports full-support temperature=1/top_p=1/top_k=0 only"
                    )
                # Trainer checkpoints already preserve random.getstate().  Give
                # each request its own logged engine seed rather than relying
                # on a separate vLLM RNG that resets when a worker is resumed.
                params["seed"] = random.getrandbits(63)
                payload.append(
                    {
                        "request_id": request_id,
                        "prompt": prompt.prompt_text,
                        "expected_prompt_ids": list(prompt.token_ids),
                        "images": list(prompt.images),
                        "mm_processor_kwargs": small_policy_image_kwargs(
                            dict(prompt.mm_processor_kwargs),
                            max_pixels=self.config["image_max_pixels"],
                        ),
                        "sampling": params,
                    }
                )
            result = await asyncio.to_thread(
                self.worker.call,
                {
                    "command": "generate",
                    "requests": payload,
                    "actor_version": self.actor_version,
                    "adapter_route": self.active_route,
                },
            )
            if len(result) != len(requests):
                raise EpisodeExecutionError("vLLM batch response count differs from requests")
            if any(
                row.get("request_id") != entry["request_id"] for row, entry in zip(result, payload)
            ):
                raise EpisodeExecutionError("vLLM batch response order/request mapping changed")
            return [
                checked_vllm_output(
                    row,
                    prompt.token_ids,
                    actor_version=self.actor_version,
                    route=self.active_route,
                    sampling=entry["sampling"],
                    version=self._metadata["vllm_version"],
                )
                for row, (_, prompt, _), entry in zip(result, requests, payload)
            ]

    async def close(self):
        if not self._closed:
            self._closed = True
            for _, future in self._pending_generation:
                if not future.done():
                    future.set_exception(
                        EpisodeExecutionError("vLLM backend closed before generation")
                    )
            self._pending_generation = []
            # Do not wait for a hung generation to release the async lock:
            # the owned worker's close path interrupts an in-flight RPC safely.
            await asyncio.to_thread(self.worker.close)


async def create_generation_backend(model, processor, args, root, *, actor_version=None):
    actor_version = getattr(args, "actor_version", 0) if actor_version is None else actor_version
    requested = getattr(args, "generation_backend", "transformers")
    if requested == "transformers":
        backend = HFBackend(model, processor, actor_version=actor_version)
        backend.cache_capacity = max(
            32, getattr(getattr(args, "limits", None), "group_size", 4) * 8
        )
        return backend
    if requested != "vllm":
        raise ValueError("generation_backend must be vllm or transformers")
    backend = VLLMBackend(model, processor, args, root, actor_version=actor_version)
    await backend.start()
    return backend
