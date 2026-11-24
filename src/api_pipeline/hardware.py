"""Inspect the explicitly selected CUDA allocation without starting GPU work."""

from __future__ import annotations

import importlib.metadata
import os


def hardware_info(args):
    import torch

    physical = getattr(args, "cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if not physical or os.environ.get("CUDA_VISIBLE_DEVICES") != physical:
        raise ValueError(
            "set CUDA_VISIBLE_DEVICES to the configured trainer allocation before importing CUDA"
        )
    expected = 2 if args.model_parallel else 1
    if (
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != expected
    ):
        raise ValueError(
            "the trainer requires its explicit one-actor CUDA allocation; no CPU/MPS fallback"
        )
    if args.model_precision == "bf16" and any(
        torch.cuda.get_device_capability(index)[0] < 8 for index in range(expected)
    ):
        raise ValueError("BF16 requires a supported CUDA compute capability")
    devices = []
    for index in range(expected):
        free, total = torch.cuda.mem_get_info(index)
        devices.append(
            {
                "device": f"cuda:{index}",
                "physical_index": physical.split(",")[index],
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": total,
                "free_memory_bytes": free,
                "compute_capability": list(torch.cuda.get_device_capability(index)),
            }
        )
    versions = {}
    for package in ("torch", "transformers", "peft", "vllm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "device": args.device,
        "physical_GPU_index": physical,
        "visible_devices": devices,
        "versions": versions,
        "CUDA_version": torch.version.cuda,
        "Apple_GPU_used": False,
        "model_precision": args.model_precision,
        "model_parallel": args.model_parallel,
        "generation_backend_requested": getattr(args, "generation_backend", "transformers"),
    }


def memory_metrics():
    import torch

    if not torch.cuda.is_available():
        return []
    return [
        {
            "device": f"cuda:{index}",
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "reserved_bytes": torch.cuda.memory_reserved(index),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
        }
        for index in range(torch.cuda.device_count())
    ]
