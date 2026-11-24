"""Launch provenance: seeds, exact input hashes and a config snapshot per launch.

Every launch into a run root (fresh start or resume) writes
provenance/launch-<time>-pid<pid>/ with the resolved verl config, the method
config, the source diff and manifest.json, and appends that manifest to
provenance.jsonl. A later launch into the same root must declare the same
schedule, inputs and training protocol; only the stage bounds, checkpoint
location and declared output-invariant runtime knobs may differ, so a resume can
never silently continue another run.
"""

from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


# Fields a resumed stage may change; everything else is the run's protocol.
_STAGE_FIELDS = (
    ("trainer", "total_training_steps"),
    ("trainer", "resume_mode"),
    ("trainer", "resume_from_path"),
    ("actor_rollout_ref", "actor", "optim", "total_training_steps"),
    ("actor_rollout_ref", "coview", "driver_pid"),
)
# Engine memoisation knobs a resumed stage may change: a cache hit returns the tensors a
# miss recomputes, so no model input or output depends on them. Each launch records
# their values under "runtime". vLLM 0.11.0's processor cache had to be disabled mid-run
# (expV-l32-full270, step 11): merging one prompt can evict an item that prompt was told
# is cached -> AssertionError "Expected a cached item for mm_hash".
_RUNTIME_FIELDS = (
    ("actor_rollout_ref", "rollout", "engine_kwargs", "vllm", "mm_processor_cache_gb"),
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    """Hash of the canonical JSON text, independent of file formatting."""
    text = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256_bytes(text.encode())


def schedule_identity(schedule_path, method, batch_size):
    """The exact visit order; the method config must embed the same list."""
    visits = json.loads(Path(schedule_path).read_text())
    embedded = method.get("training", {}).get("train_schedule")
    if embedded is not None and embedded != visits:
        raise ValueError("method-config train_schedule differs from the data bundle schedule")
    if len(visits) % batch_size:
        raise ValueError("schedule does not fill whole steps")
    identity = {
        "path": str(Path(schedule_path).resolve()),
        "file_sha256": sha256_file(schedule_path),
        "visits_sha256": sha256_json(visits),
        "visits": len(visits),
        "unique_questions": len(set(visits)),
        "steps": len(visits) // batch_size,
    }
    report = Path(schedule_path).with_name("schedule-report.json")
    if report.is_file():
        value = json.loads(report.read_text())
        identity.update(
            report_sha256=sha256_file(report),
            builder_seed=value.get("seed"),
            report_valid=value.get("valid"),
            passes_by_level=value.get("passes_by_level"),
        )
    return identity


def training_protocol(config):
    """The resolved config with only the declared stage and runtime fields removed."""
    value = deepcopy(config)
    for path in _STAGE_FIELDS + _RUNTIME_FIELDS:
        node = value
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    return value


def runtime_fields(config):
    """The declared runtime knobs this launch sets, by dotted path (absent ones omitted)."""
    found = {}
    for path in _RUNTIME_FIELDS:
        node = config
        for key in path:
            if not isinstance(node, dict) or key not in node:
                break
            node = node[key]
        else:
            found[".".join(path)] = node
    return found


def _git(source, *args):
    try:
        return subprocess.run(
            ["git", "-C", str(source), *args], check=True, capture_output=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _source_state(source, folder):
    commit = _git(source, "rev-parse", "HEAD")
    diff = _git(source, "diff", "HEAD", "--", ".")
    untracked = _git(source, "ls-files", "--others", "--exclude-standard", "--", "src", "tests")
    state = {"root": str(source), "commit": commit.decode().strip() if commit else None}
    if diff is not None:
        (folder / "source.diff").write_bytes(diff)
        state["diff_sha256"] = sha256_bytes(diff)
    if untracked is not None:
        names = sorted(n for n in untracked.decode().splitlines() if n and "__pycache__" not in n)
        state["untracked_sha256"] = {
            n: sha256_file(source / n) for n in names if (source / n).is_file()
        }
    return state


def _versions():
    from importlib import metadata

    found = {"python": sys.version.split()[0]}
    for name in ("torch", "verl", "vllm", "transformers", "peft"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def seeds(config, method, schedule):
    """Every seed the run consumes, by where it is read."""
    rollout = config["actor_rollout_ref"]["rollout"]
    return {
        "schedule_builder_seed": schedule.get("builder_seed"),
        "method_seed": method.get("seed"),
        "data_seed": config["data"].get("seed"),
        "data_shuffle": config["data"].get("shuffle"),
        "rollout_seed": rollout.get("seed"),
        "rollout_temperature": rollout.get("temperature"),
        "validation_do_sample": rollout.get("val_kwargs", {}).get("do_sample"),
        "selector_temperature": method.get("selector_api", {}).get("temperature"),
    }


def _source_root(source):
    if source is not None:
        return Path(source).resolve()
    module = Path(__file__).resolve()
    root = module.parents[2]
    if root / "src/coview_verl/provenance.py" != module:
        raise RuntimeError(
            "Training provenance requires an editable CoView checkout; install with pip install -e ."
        )
    return root


def write_launch_snapshot(config, config_path, *, now=None, source=None):
    """Write this launch's snapshot; refuse a launch that changes the run protocol."""
    source = _source_root(source)
    root = Path(config["actor_rollout_ref"]["coview"]["output_root"]).resolve()
    method_path = Path(config["actor_rollout_ref"]["coview"]["config_path"])
    method = json.loads(method_path.read_text())
    schedule = schedule_identity(
        config["data"]["coview_train_schedule"], method, int(config["data"]["train_batch_size"])
    )
    inputs = {
        str(Path(p).resolve()): sha256_file(p)
        for p in list(config["data"]["train_files"]) + list(config["data"]["val_files"])
    }
    protocol = training_protocol(config)
    at = (now or datetime.now(timezone(timedelta(hours=8)))).isoformat()
    folder = root / "provenance" / f"launch-{at.replace(':', '')}-pid{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, folder / "verl-config.yaml")
    shutil.copyfile(method_path, folder / "method-config.json")
    manifest = {
        "at": at,
        "pid": os.getpid(),
        "launch_config": str(Path(config_path).resolve()),
        "snapshot": str(folder),
        "stage": {
            "total_training_steps": config["trainer"]["total_training_steps"],
            "resume_mode": config["trainer"]["resume_mode"],
            "resume_from_path": config["trainer"].get("resume_from_path"),
        },
        "runtime": runtime_fields(config),
        "seeds": seeds(config, method, schedule),
        "schedule": schedule,
        "inputs_sha256": inputs,
        "method_config_sha256": sha256_file(method_path),
        "training_protocol_sha256": sha256_json(protocol),
        "source": _source_state(source, folder),
        "versions": _versions(),
    }
    ledger = root / "provenance.jsonl"
    if ledger.is_file():
        first = json.loads(ledger.read_text().splitlines()[0])
        for key in ("training_protocol_sha256", "method_config_sha256", "inputs_sha256"):
            if first[key] != manifest[key]:
                raise ValueError(f"launch changes the run's {key}; start a new run root instead")
        if first["schedule"]["visits_sha256"] != schedule["visits_sha256"]:
            raise ValueError("launch changes the run's schedule; start a new run root instead")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with ledger.open("a") as stream:
        stream.write(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest
