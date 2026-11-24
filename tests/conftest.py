"""Keep CPU tests independent of private model/data files and the GPU runtime."""

import importlib
import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests; missing requested prerequisites are errors, not skips.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: requires explicit opt-in and declared external prerequisites"
    )


def pytest_runtest_setup(item):
    if item.get_closest_marker("integration") and not item.config.getoption("--run-integration"):
        pytest.skip(
            "integration test: opt in with --run-integration and configure its prerequisites"
        )


def _artifact_dir(variable, required_files=()):
    value = os.environ.get(variable)
    if not value:
        pytest.fail(f"requested integration requires {variable}", pytrace=False)
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        pytest.fail(f"{variable} must name an existing directory: {path}", pytrace=False)
    missing = [name for name in required_files if not (path / name).is_file()]
    if missing:
        pytest.fail(f"{variable} is incomplete; missing: {', '.join(missing)}", pytrace=False)
    return path


@pytest.fixture(autouse=True)
def integration_prerequisites(request, monkeypatch):
    marker = request.node.get_closest_marker("integration")
    if marker is None:
        return
    prerequisites = marker.kwargs
    source = None
    if prerequisites.get("verl") or prerequisites.get("verl_source"):
        # The recovered repository contains only a partial verl patch tree. A
        # namespace package or an incidental installed verl is not the pinned source.
        source = _artifact_dir(
            "COVIEW_VERL_SOURCE",
            (
                "verl/__init__.py",
                "verl/trainer/config/ppo_trainer.yaml",
                "verl/workers/fsdp_workers.py",
                "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
            ),
        )
        monkeypatch.syspath_prepend(str(source))
    if prerequisites.get("model"):
        _artifact_dir("COVIEW_MODEL_PATH", ("tokenizer_config.json", "tokenizer.json"))
    if prerequisites.get("bundle"):
        _artifact_dir("COVIEW_DATA_BUNDLE", ("train.jsonl", "train-schedule.json"))
    for package in prerequisites.get("packages", ()):
        try:
            importlib.import_module(package)
        except Exception as exc:
            pytest.fail(f"requested integration cannot import {package}: {exc}", pytrace=False)
    if prerequisites.get("verl"):
        try:
            module = importlib.import_module("verl")
        except Exception as exc:
            pytest.fail(f"requested integration cannot import verl: {exc}", pytrace=False)
        origin = getattr(module, "__file__", None)
        if not origin or Path(origin).resolve() != source / "verl" / "__init__.py":
            pytest.fail(
                "verl must load from the complete COVIEW_VERL_SOURCE checkout", pytrace=False
            )
        if not hasattr(module, "DataProto"):
            pytest.fail("configured verl does not expose DataProto", pytrace=False)
