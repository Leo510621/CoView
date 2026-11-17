"""Configurable train-only GRPO, with explicit warm starts and full resumes.

This module does not run SFT, evaluation, reports, independent audit tools or a
full frozen-base export. Checkpoints retain the adapter, processor, optimizer,
random states and next dataset position. The frozen evidence selector's future replies are
not guaranteed to reproduce an uninterrupted run, even with restored RNGs.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import uuid

from .debug import emit, require, scope


@dataclass(frozen=True)
class LoopConfig:
    max_updates: int = 2
    epochs: int = 1
    group_size: int = 4
    max_groups_per_question: int = 2
    train_episode_ids: list[str] | None = None
    shuffle: bool = True
    checkpoint_every: int = 1  # Milestone label cadence; every update still has a full checkpoint.
    advantage_mode: str = "grpo"
    questions_per_update: int = 1
    advantage_variance_floor: float = 1e-4
    advantage_task_weight: float = 1.0
    advantage_collaboration_weight: float = 1.0
    train_schedule: list[str] | None = None

    def __post_init__(self):
        for name in ("max_updates", "epochs", "max_groups_per_question", "checkpoint_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if type(self.group_size) is not int or not 2 <= self.group_size <= 64:
            raise ValueError("GRPO group_size must be in 2..64")
        if type(self.shuffle) is not bool:
            raise ValueError("shuffle must be a boolean")
        if self.train_episode_ids is not None and (type(self.train_episode_ids) is not list or
                not self.train_episode_ids or any(type(value) is not str or not value for value in self.train_episode_ids)
                or len(self.train_episode_ids) != len(set(self.train_episode_ids))):
            raise ValueError("train_episode_ids must be null or a nonempty unique list")
        if self.advantage_mode not in {"grpo", "gdpo_two_channel"}:
            raise ValueError("unsupported advantage_mode")
        if type(self.questions_per_update) is not int or self.questions_per_update < 1:
            raise ValueError("questions_per_update must be a positive integer")
        for name in ("advantage_variance_floor", "advantage_task_weight", "advantage_collaboration_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if self.advantage_mode == "gdpo_two_channel":
            if self.max_groups_per_question != 1:
                raise ValueError("GDPO requires exactly one predeclared group/question")
        elif self.questions_per_update != 1 or self.train_schedule is not None:
            raise ValueError("multi-question schedules require gdpo_two_channel")
        if self.train_schedule is not None and (type(self.train_schedule) is not list or
                not self.train_schedule or any(type(value) is not str or not value for value in self.train_schedule)):
            raise ValueError("train_schedule must be null or a nonempty list of training IDs; duplicates are explicit visits")


def loop_config(args):
    supplied = args.loop
    loop = supplied if isinstance(supplied, LoopConfig) else LoopConfig(**supplied)
    if loop.group_size != args.limits.group_size or loop.max_groups_per_question != args.limits.max_groups:
        raise ValueError("loop and runtime group sizes/retry limits must agree")
    if args.limits.profile != "qwen7b-grpo":
        raise ValueError("normal training requires the qwen7b-grpo runtime profile")
    if loop.advantage_mode == "gdpo_two_channel" and args.limits.contrast_metric != "signed_linear":
        raise ValueError("GDPO requires signed_linear collaboration reward")
    return loop


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w") as stream:
            stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _log_group(root, row, advantages, std):
    """Sample-trace group hook. Side effect only; returns None in every case."""
    from .sample_log import active
    logger = active()
    if logger is None:
        return None
    logger.log_group(row["group_id"], row["episode_id"], row["rewards"],
                     advantages.tolist() if hasattr(advantages, "tolist") else list(advantages),
                     std, row["selected"], epoch=row.get("epoch"),
                     position=row.get("position"), actor_version=row.get("actor_version"),
                     valid_requests=row.get("valid_requests"))
    return None


def append_log(root, row):
    with (Path(root) / "training-log.jsonl").open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def retain_latest_skipped_checkpoints(root, *, keep=2):
    """Retain two complete same-weight cursor checkpoints, plus every cursor log.

    Called only after a newer complete skip checkpoint has been saved. Normal
    update/final/failure checkpoints and earlier run directories are untouched.
    """
    root = Path(root)
    folders = sorted(path for path in root.glob("cursor-checkpoint-batch-*")
                     if path.is_dir() and not path.is_symlink()
                     and (path / "trainer-state.json").is_file()
                     and read_checkpoint_marker(path).get("checkpoint_complete") is True)
    if len(folders) <= keep:
        return
    for path in folders[-keep:]:
        if read_checkpoint_marker(path).get("checkpoint_complete") is not True:
            raise ValueError("cannot prune skips before newer complete checkpoints exist")
    for path in folders[:-keep]:
        marker = read_checkpoint_marker(path)
        if marker.get("checkpoint_complete") is not True:
            # An incomplete write is a failure artifact, not a disposable copy.
            continue
        write_json(root / "cursor-history" / (path.name + ".json"), {
            "original_directory": str(path), "cursor": marker["cursor"],
            "checkpoint_complete_when_archived": True,
            "retention": "duplicate same-weight optimizer/adapter payload removed after newer complete skip checkpoints",
            "compatibility_source": str(root / "trainer-config.json"), "retained_latest_complete_skip_checkpoints": keep})
        shutil.rmtree(path)


def read_checkpoint_marker(path):
    return json.loads((Path(path) / "trainer-state.json").read_text())


def select_training_episodes(episodes, identities=None):
    by_id = {episode.episode_id: episode for episode in episodes}
    if identities is None:
        selected = [episode for episode in episodes if episode.split == "train"]
    else:
        if any(identity not in by_id for identity in identities):
            raise ValueError("selected training episode is absent from the source inventory")
        selected = [by_id[identity] for identity in identities]
    if not selected or any(episode.split != "train" for episode in selected):
        raise ValueError("only declared training episodes can enter GRPO")
    groups = {episode.source_group for episode in episodes if episode.split == "train"}
    if any(not groups - {episode.source_group} for episode in selected):
        raise ValueError("each training question requires a different-case training donor group")
    return selected


class GroupRegionHelper:
    """Keep exact-request reuse inside one group without a corpus-sized cache."""
    def __init__(self, client, episodes, root, *, factory=None):
        from .live_training import RegionHelper
        self.client, self.episodes, self.root = client, tuple(episodes), Path(root)
        if factory is None and getattr(client, "local_evidence_mode", "single_v1") in {"multi_v2", "tiles_v3"}:
            from .multi_region_helper import MultiRegionHelper
            factory = MultiRegionHelper
        self.factory, self.current = factory or RegionHelper, None

    def begin_group(self, group_id):
        self.current = self.factory(self.client, self.episodes, self.root / group_id)

    def retrieve(self, episode, contract):
        if self.current is None:
            raise ValueError("start a same-question group before image retrieval")
        return self.current.retrieve(episode, contract)

    def retrieve_original(self, episode, contract):
        if self.current is None:
            raise ValueError("start a same-question group before image retrieval")
        return self.current.retrieve_original(episode, contract)

    def complete_replacements(self, episode, contract, *evidence_args):
        if self.current is None:
            raise ValueError("start a same-question group before image retrieval")
        # Legacy single-region helpers accept (conditions, metadata); the
        # native multi-local path accepts (locals, remote, metadata).
        return self.current.complete_replacements(episode, contract, *evidence_args)


def compatibility_record(args, loop, episodes, selected):
    limits = asdict(args.limits) if is_dataclass(args.limits) else dict(vars(args.limits))
    from collab_vlm.research_plan.prompts import PROMPT_POLICY_VERSION
    record = {"schema": "coview-grpo-resume-v2",
        "model": str(Path(args.model).resolve()), "device": args.device,
        "model_precision": args.model_precision, "model_parallel": args.model_parallel,
        "attention": args.attention, "lora_rank": args.lora_rank, "seed": args.seed,
        "generation_backend": getattr(args, "generation_backend", "transformers"),
        "local_evidence_mode": getattr(args, "local_evidence_mode", "single_v1"),
        "vllm": getattr(args, "vllm", None),
        "evidence_selector": getattr(args, "evidence_selector", None),
        "retrieval_profile": getattr(args, "retrieval", None),
        "source_validation": getattr(args, "source_validation", "canonical_pixels"),
        "dataset_source": getattr(args, "dataset_source", None),
        "prompt_policy_version": PROMPT_POLICY_VERSION,
        "limits": limits, "shuffle": loop.shuffle,
        "max_groups_per_question": loop.max_groups_per_question,
        "selected_episode_ids": [episode.episode_id for episode in selected],
        "source_inventory": [episode.as_dict() for episode in episodes],
        "algorithm": {"advantage": "FP64 same-question mean/sample-std with epsilon 1e-6",
                      "reward_gate_policy": "human_needs_collaboration_v1",
                      "counterfactual_evaluation": "skip_wrong_answer_v1",
                      "policy_loss": "clipped token mean over generated contract/answer actions",
                      "KL_coefficient": 0.0}}
    if record["local_evidence_mode"] == "tiles_v3":
        from .action_constraints import VERSION as ACTION_CONSTRAINT_VERSION
        from collab_vlm.research_plan.multi_local import PROTOCOL_VERSION, PLANNER_INPUT_LAYOUT, PROMPT_POLICY_VERSION
        from .selector_protocol import SELECTOR_PROMPT_VERSION
        from .tagged_scoring import SCORE_PROTOCOL
        record["algorithm"]["counterfactual_evaluation"] = "all_reliable_answers_own_tagged_prefix_v1"
        record.update(prompt_policy_version=PROMPT_POLICY_VERSION,
            selector_prompt_version=SELECTOR_PROMPT_VERSION,
            evidence_protocol_version=PROTOCOL_VERSION, planner_input_layout=PLANNER_INPUT_LAYOUT,
            answer_scoring_protocol=SCORE_PROTOCOL,
            local_evidence_overflow_policy="first_eight_in_original_order",
            action_constraint_version=ACTION_CONSTRAINT_VERSION,
            action_constraint_profile={"local_grid": [4, 4], "maximum_local_tiles": 8,
                                       "prose": "nonempty_json_string; English_prompt_guidance",
                                       "prose_max_characters": None,
                                       "answer": "think_tags_then_exact_supplied_label"})
    if loop.advantage_mode == "gdpo_two_channel":
        record["algorithm"].update(advantage="gdpo_two_channel_fp64_group_then_complete_batch",
            questions_per_update=loop.questions_per_update,
            advantage_variance_floor=loop.advantage_variance_floor,
            advantage_task_weight=loop.advantage_task_weight,
            advantage_collaboration_weight=loop.advantage_collaboration_weight,
            collaboration_channel="needs_collaboration * answer_correct * signed_linear_J; NONE explicitly zero",
            normalization_standard_deviation_correction=1,
            floor_interpretation="engineering amplification bound; not a measured noise floor")
        record["train_schedule"] = list(loop.train_schedule) if loop.train_schedule is not None else None
    return record


def adapter_configuration(model):
    """Bind effective PEFT settings as well as tensors when restoring a trainer."""
    from enum import Enum
    def plain(value):
        if isinstance(value, Enum):
            return plain(value.value)
        if isinstance(value, dict):
            return {str(key): plain(child) for key, child in value.items()}
        if isinstance(value, (set, frozenset)):
            return sorted((plain(child) for child in value), key=str)
        if isinstance(value, (list, tuple)):
            return [plain(child) for child in value]
        return value
    return plain({name: config.to_dict() for name, config in model.peft_config.items()})


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [cpu_tree(child) for child in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(child) for child in value)
    return value


def exact_state_tree(left, right):
    """Compare restored state directly, including tensor dtype/shape and values."""
    import torch
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
            and left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.detach().cpu(), right.detach().cpu()))
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
            and all(exact_state_tree(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
            and all(exact_state_tree(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def capture_rng():
    import numpy as np
    import torch
    numpy = np.random.get_state()
    return {"python": random.getstate(),
        "numpy": {"kind": numpy[0], "keys": numpy[1].tolist(), "position": int(numpy[2]),
                  "has_gauss": int(numpy[3]), "cached_gaussian": float(numpy[4])},
        "torch": torch.get_rng_state(),
        "CUDA": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    numpy = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((numpy["kind"], np.asarray(numpy["keys"], dtype=np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch"])
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(state["CUDA"]) != count:
        raise ValueError("resume requires the same CUDA RNG device inventory")
    if state["CUDA"]:
        torch.cuda.set_rng_state_all(state["CUDA"])


def optimizer_parameter_names(model, optimizer):
    names = {id(value): name for name, value in model.named_parameters() if value.requires_grad}
    actual = [[names.get(id(value)) for value in group["params"]] for group in optimizer.param_groups]
    flattened = [name for group in actual for name in group]
    if None in flattened or len(flattened) != len(set(flattened)) or set(flattened) != set(names.values()):
        raise ValueError("optimizer must own every trainable adapter exactly once")
    return actual


def bind_warm_start(model, adapter):
    """Check the actual PEFT load against the canonical saved training tensors."""
    import torch

    adapter = Path(adapter).resolve(strict=True)
    expected = torch.load(adapter / "trainable-state.pt", map_location="cpu", weights_only=True)
    actual = {name: value for name, value in model.named_parameters() if value.requires_grad}
    same_names = isinstance(expected, dict) and bool(actual) and set(expected) == set(actual)
    exact = same_names and all(isinstance(expected[name], torch.Tensor)
        and expected[name].shape == value.shape and expected[name].dtype == value.dtype
        and torch.equal(expected[name], value.detach().cpu()) for name, value in actual.items())
    receipt = {"source_adapter": str(adapter), "state_tensors": len(actual),
               "comparison": "direct exact trainable tensor names, shapes, dtypes and values"}
    require("debug_initial_adapter_binding", {"exact_trainable_names": same_names,
        "every_loaded_adapter_value_exact": exact}, input={"source_adapter": str(adapter)}, output=receipt)
    return receipt


def save_checkpoint(model, processor, optimizer, folder, state, compatibility, sampler):
    """Durably publish one immutable complete boundary by an atomic directory rename.

    Staging failures retain their evidence but never replace a published checkpoint.
    The latest pointer is advisory: only a verified complete directory can resume.
    """
    import torch
    from .qwen_runtime import save_adapter

    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError("refusing to overwrite checkpoint: " + str(folder))
    staging = folder.with_name("." + folder.name + "." + uuid.uuid4().hex + ".incomplete")
    saved_rng = capture_rng()
    save_adapter(model, processor, staging)
    payload = {"schema_version": 1, "compatibility": compatibility, "cursor": deepcopy(state),
        "optimizer_parameter_names": optimizer_parameter_names(model, optimizer),
        "optimizer_state_dict": cpu_tree(optimizer.state_dict()), "rng": saved_rng,
        "sampler_rng_state": sampler.getstate()}
    temporary = staging / ".trainer-runtime.pt.incomplete"
    torch.save(payload, temporary)
    temporary.replace(staging / "trainer-runtime.pt")
    manifest = {str(path.relative_to(staging)): path.stat().st_size
                for path in sorted(staging.rglob("*")) if path.is_file()}
    write_json(staging / "trainer-state.json", {"schema_version": 1, "checkpoint_complete": True,
        "cursor": state, "compatibility": compatibility, "runtime_file": "trainer-runtime.pt",
        "publication": "atomic_directory_rename", "file_sizes": manifest,
        "boundary": "complete_update_or_explicit_whole_batch_skip",
        "resume_scope": "adapter, optimizer, RNG and next dataset position; evidence-selector replies/cache are not bitwise replayed"})
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for path in sorted((path for path in staging.rglob("*") if path.is_dir()),
                       key=lambda path: len(path.parts), reverse=True):
        _fsync_directory(path)
    _fsync_directory(staging)
    staging.rename(folder)
    _fsync_directory(folder.parent)
    write_json(folder.parent / "latest-checkpoint.json", {"checkpoint": str(folder.resolve()),
        "cursor": state, "checkpoint_complete": True})
    # Serialization must not change the next rollout's random stream.
    restore_rng(saved_rng)
    emit("debug_grpo_checkpoint", output={"directory": str(folder), "optimizer_steps": state["updates"],
         "actor_version": state["actor_version"], "next_epoch": state["epoch"], "next_position": state["position"]})
    return str(folder)


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _CommittedBoundary:
    """Working counters are provisional until the full payload is published."""
    def __init__(self, root, backend, processor, optimizer, compatibility, sampler, checkpoint):
        self.root, self.backend, self.processor = root, backend, processor
        self.optimizer, self.compatibility, self.sampler = optimizer, compatibility, sampler
        self.checkpoint, self.cursor, self.path = checkpoint, None, None

    def publish(self, state, name):
        path = self.checkpoint(self.backend.model, self.processor, self.optimizer,
            self.root / name, deepcopy(state), self.compatibility, self.sampler)
        self.cursor, self.path = deepcopy(state), str(path or self.root / name)
        self.progress(state, "boundary_committed")
        return self.path

    def progress(self, working, status, **details):
        write_json(self.root / "progress.json", {"status": status,
            **(self.cursor or {}), "committed_cursor": deepcopy(self.cursor),
            "working_cursor": deepcopy(working), "checkpoint": self.path, **details})

    def failed(self, working, error):
        timings = deepcopy(getattr(error, "rollout_timings", None))
        record = {"kind": "training_failure", "error_type": type(error).__name__,
            "committed_cursor": self.cursor, "working_cursor": deepcopy(working),
            "live_actor_version": self.backend.actor_version,
            "timings": timings,
            "checkpoint": self.path, "resume_from_committed_checkpoint_only": True}
        append_log(self.root, record)
        self.progress(working, "failed_at_safe_boundary", error_type=type(error).__name__,
                      live_actor_version=self.backend.actor_version, timings=timings)


def _permanent_selector_failure(error):
    """Match the HTTP client's nonretryable 4xx classification, without guessing."""
    reason = getattr(error, "reason", "")
    if not isinstance(reason, str) or not reason.startswith("http_"):
        return False
    status = reason.removeprefix("http_")
    return status.isdigit() and 400 <= int(status) < 500 and int(status) != 429


def load_resume(checkpoint, compatibility, model, optimizer, loop):
    import torch

    checkpoint = Path(checkpoint)
    marker = json.loads((checkpoint / "trainer-state.json").read_text())
    if marker.get("checkpoint_complete") is not True or marker.get("schema_version") != 1:
        raise ValueError("resume checkpoint has no complete trainer-state marker")
    if marker.get("publication") == "atomic_directory_rename":
        manifest = marker.get("file_sizes")
        if not isinstance(manifest, dict) or not {"trainable-state.pt", "trainer-runtime.pt"} <= set(manifest):
            raise ValueError("resume checkpoint has an incomplete integrity manifest")
        actual_files = {str(path.relative_to(checkpoint)) for path in checkpoint.rglob("*")
                        if path.is_file() and path.name != "trainer-state.json"}
        if actual_files != set(manifest):
            raise ValueError("resume checkpoint payload inventory differs from its manifest")
        for name, size in manifest.items():
            path = checkpoint / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise ValueError("resume checkpoint payload size mismatch: " + name)
    runtime = torch.load(checkpoint / "trainer-runtime.pt", map_location="cpu", weights_only=True)
    saved_compatibility = deepcopy(runtime["compatibility"])
    requested_compatibility = deepcopy(compatibility)
    saved_call_bound = saved_compatibility.get("limits", {}).pop("max_helper_calls", None)
    requested_call_bound = requested_compatibility.get("limits", {}).pop("max_helper_calls", None)
    if (runtime.get("schema_version") != 1 or saved_compatibility != requested_compatibility
            or marker["compatibility"] != runtime["compatibility"]):
        raise ValueError("resume model, algorithm settings, dataset inventory or ordering is incompatible")
    if saved_call_bound != requested_call_bound:
        emit("debug_resume_operational_limit_change", output={"old_max_helper_calls": saved_call_bound,
            "new_max_helper_calls": requested_call_bound,
            "model_optimizer_dataset_and_sampling_settings_unchanged": True})
    state = runtime["cursor"]
    if state != marker["cursor"]:
        raise ValueError("resume JSON and runtime cursor disagree")
    for name in ("updates", "actor_version", "epoch", "position", "questions_seen", "groups_sampled",
                 "zero_variance_groups", "skipped_questions", "nonzero_change_steps", "zero_change_steps"):
        if type(state[name]) is not int or state[name] < 0:
            raise ValueError("resume cursor counters must be nonnegative integers")
    identities = compatibility.get("train_schedule") or compatibility["selected_episode_ids"]
    if (state["actor_version"] != state["updates"] or state["updates"] > loop.max_updates
            or state["epoch"] > loop.epochs or not 0 <= state["position"] <= len(identities)
            or Counter(state["order"]) != Counter(identities)
            or state["nonzero_change_steps"] + state["zero_change_steps"] != state["updates"]
            or state["questions_seen"] != state["epoch"] * len(identities) + state["position"]
            or not state["questions_seen"] <= state["groups_sampled"] <= state["questions_seen"] * loop.max_groups_per_question
            or state["epoch"] == loop.epochs and state["position"] != 0):
        raise ValueError("resume cursor is inconsistent with the requested training bounds")
    if loop.advantage_mode == "gdpo_two_channel":
        # Earlier complete checkpoints did not count recoverable selector failures.
        state.setdefault("selector_failed_batches", 0)
        state.setdefault("selector_failed_groups", 0)
        state.setdefault("consecutive_selector_failed_batches", 0)
        for name in ("updated_questions", "batches_sampled", "skipped_batches", "unmeasured_groups",
                     "unmeasured_batches", "zero_variance_batches", "incomplete_question_batches",
                     "selector_failed_batches", "selector_failed_groups", "consecutive_selector_failed_batches"):
            if type(state.get(name)) is not int or state[name] < 0:
                raise ValueError("GDPO resume counters must be nonnegative integers")
        if (state["updated_questions"] != state["updates"] * loop.questions_per_update
                or state["skipped_questions"] + state["updated_questions"] != state["questions_seen"]
                or state["groups_sampled"] != state["questions_seen"]
                or state["batches_sampled"] != state["updates"] + state["skipped_batches"]
                or state["skipped_batches"] != state["unmeasured_batches"] + state["zero_variance_batches"] + state["incomplete_question_batches"] + state["selector_failed_batches"]
                or state["selector_failed_groups"] > state["unmeasured_groups"]
                or state["consecutive_selector_failed_batches"] > state["selector_failed_batches"]
                or state["zero_variance_groups"] + state["unmeasured_groups"] > state["groups_sampled"]):
            raise ValueError("GDPO checkpoint must be a completed multi-question batch boundary")
    elif (state["skipped_questions"] + state["updates"] != state["questions_seen"]
            or state["zero_variance_groups"] + state.get("unmeasured_groups", 0) + state["updates"] != state["groups_sampled"]):
        raise ValueError("GRPO single-question cursor counters are inconsistent")
    names = optimizer_parameter_names(model, optimizer)
    if runtime["optimizer_parameter_names"] != names:
        raise ValueError("resume optimizer parameter ordering differs from the loaded adapter")
    expected = torch.load(checkpoint / "trainable-state.pt", map_location="cpu", weights_only=True)
    actual = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if set(expected) != set(actual) or any(expected[name].shape != value.shape or expected[name].dtype != value.dtype
            or not torch.equal(expected[name], value.detach().cpu()) for name, value in actual.items()):
        raise ValueError("resume model values differ from its saved adapter state")
    saved_groups = runtime["optimizer_state_dict"]["param_groups"]
    current_groups = optimizer.state_dict()["param_groups"]
    if len(saved_groups) != len(current_groups) or any(
            {key: value for key, value in saved.items() if key != "params"} !=
            {key: value for key, value in current.items() if key != "params"}
            for saved, current in zip(saved_groups, current_groups)):
        raise ValueError("resume optimizer hyperparameters differ from the configured optimizer")
    optimizer.load_state_dict(runtime["optimizer_state_dict"])
    if not exact_state_tree(optimizer.state_dict(), runtime["optimizer_state_dict"]):
        raise ValueError("restored optimizer values differ from the saved complete runtime")
    parameters = [value for group in optimizer.param_groups for value in group["params"]]
    if state["updates"] == 0:
        if optimizer.state:
            raise ValueError("zero-step resume contains optimizer moments")
    elif set(optimizer.state) != set(parameters):
        raise ValueError("resume is missing optimizer moments for owned parameters")
    for parameter, slots in optimizer.state.items():
        if set(slots) != {"step", "exp_avg", "exp_avg_sq"} or float(slots["step"]) != state["updates"]:
            raise ValueError("resume optimizer moments do not match its cumulative update step")
        if any(not isinstance(slots[key], torch.Tensor) or slots[key].shape != parameter.shape
                or slots[key].dtype != parameter.dtype or not bool(torch.isfinite(slots[key]).all())
                for key in ("exp_avg", "exp_avg_sq")):
            raise ValueError("resume optimizer moments have invalid shape, dtype or values")
        if bool((slots["exp_avg_sq"] < 0).any()):
            raise ValueError("resume second moments must be nonnegative")
    restore_rng(runtime["rng"])
    if not exact_state_tree(capture_rng(), runtime["rng"]):
        raise ValueError("restored random state differs from the saved complete runtime")
    random.Random().setstate(runtime["sampler_rng_state"])
    runtime["restoration_audit"] = {"source_checkpoint": str(checkpoint.resolve()),
        "adapter_exact_names_shapes_dtypes_values": True,
        "optimizer_parameter_order_and_hyperparameters_match": True,
        "optimizer_moments_valid_and_loaded": True, "rng_restored": True,
        "optimizer_state_directly_equal_to_saved": True, "rng_directly_equal_to_saved": True,
        "sampler_state_present": "sampler_rng_state" in runtime,
        "actor_version": state["actor_version"], "committed_cursor": deepcopy(state),
        "payload_inventory_and_sizes_verified": marker.get("publication") == "atomic_directory_rename",
        "new_optimizer_steps": 0}
    return runtime


def complete_resume_backend_audit(backend, runtime, root):
    """Bind a newly initialized worker to the restored actor before any rollout."""
    actor = runtime["cursor"]["actor_version"]
    information = backend.backend_info()
    separate = information.get("separate_rollout_model", False) or information.get("actual_backend") == "vllm"
    if backend.actor_version != actor or (separate and information.get("active_rollout_version") != actor):
        raise ValueError("restored generation worker is not synchronized to the committed actor")
    if separate and not information.get("active_adapter_route"):
        raise ValueError("restored generation worker has no verified active adapter route")
    # Model/worker startup may consume randomness after load_resume. Restore it
    # at the actual first-rollout boundary as well as at the load boundary.
    restore_rng(runtime["rng"])
    report = {**runtime["restoration_audit"], "worker_started": True,
        "generation_backend": information, "worker_actor_matches_committed_cursor": True,
        "rng_restored_after_worker_startup": True, "optimizer_steps_executed_by_restore": 0}
    write_json(Path(root) / "resume-audit.json", report)
    return report


async def train_loop_gdpo(backend, processor, helper, selected, limits, loop, root, optimizer, *,
                          compatibility, seed=123, resume_state=None, save_update_evidence=False,
                          rollout=None, updater=None, checkpoint_saver=None):
    """One scheduled group per visit; complete configured batches per update.

    Checkpoints are written only after a batch is either updated or explicitly
    skipped. No in-memory pending trajectories are silently lost by a resume.
    A crash before that boundary resumes the previous checkpoint's actor/RNG/
    cursor; any already-written failed-attempt logs remain in the old run.
    """
    import asyncio
    import time
    from .live_training import (episode_rollout, group_advantages,
                                gdpo_group_components, gdpo_batch_advantages)
    from .hardware import memory_metrics
    from .qwen_runtime import update_grpo
    from .common import SelectorOperationalError
    from collab_vlm.research_plan.collaboration_labels import require_collaboration_labels

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if len(selected) < loop.questions_per_update or any(episode.split != "train" for episode in selected):
        raise ValueError("GDPO requires the configured number of distinct declared TRAIN episodes")
    require_collaboration_labels(selected)
    by_id = {episode.episode_id: episode for episode in selected}
    schedule = list(loop.train_schedule) if loop.train_schedule is not None else list(by_id)
    if any(identity not in by_id for identity in schedule):
        raise ValueError("train_schedule can only reference the selected TRAIN pool")
    sampler = random.Random(seed)
    if resume_state is None:
        order = list(schedule)
        if loop.shuffle:
            sampler.shuffle(order)
        state = {"updates": 0, "actor_version": 0, "epoch": 0, "position": 0, "order": order,
            "questions_seen": 0, "groups_sampled": 0, "zero_variance_groups": 0, "skipped_questions": 0,
            "nonzero_change_steps": 0, "zero_change_steps": 0, "updated_questions": 0,
            "batches_sampled": 0, "skipped_batches": 0, "unmeasured_groups": 0,
            "unmeasured_batches": 0, "zero_variance_batches": 0, "incomplete_question_batches": 0,
            "selector_failed_batches": 0, "selector_failed_groups": 0,
            "consecutive_selector_failed_batches": 0}
    else:
        state = deepcopy(resume_state["cursor"])
        sampler.setstate(resume_state["sampler_rng_state"])
    if backend.actor_version != state["actor_version"]:
        raise ValueError("loaded actor version and resume cursor disagree")
    initial_updates = state["updates"]
    checkpoint = checkpoint_saver or save_checkpoint
    state.setdefault("selector_failed_batches", 0)
    state.setdefault("selector_failed_groups", 0)
    state.setdefault("consecutive_selector_failed_batches", 0)
    boundary = _CommittedBoundary(root, backend, processor, optimizer, compatibility, sampler, checkpoint)
    boundary.publish(state, "initial-checkpoint")
    try:
        while state["epoch"] < loop.epochs and state["updates"] < loop.max_updates:
            if state["position"] == len(state["order"]):
                state["epoch"] += 1
                state["position"] = 0
                state["order"] = list(schedule)
                if loop.shuffle:
                    sampler.shuffle(state["order"])
                if state["epoch"] >= loop.epochs:
                    break
            batch_id = f"epoch-{state['epoch'] + 1:04d}-batch-{state['batches_sampled'] + 1:08d}"
            groups, rows, components = [], [], []
            # Never fill a short batch by sampling additional responses to an
            # already-visited question, nor cross an epoch boundary to hide a skip.
            count = min(loop.questions_per_update, len(state["order"]) - state["position"])
            for _ in range(count):
                episode = by_id[state["order"][state["position"]]]
                group_id = f"epoch-{state['epoch'] + 1:04d}-question-{state['position'] + 1:08d}-group-0001"
                if callable(getattr(helper, "begin_group", None)):
                    helper.begin_group(group_id)

                async def sample(index):
                    rollout_id = group_id + f"-rollout-{index + 1:04d}"
                    with scope(stage="grpo_rollout", batch_id=batch_id, group_id=group_id,
                               rollout_id=rollout_id, episode_id=episode.episode_id,
                               actor_version=backend.actor_version):
                        try:
                            item = await (rollout or episode_rollout)(backend, helper, episode, limits)
                        except SelectorOperationalError as error:
                            append_log(root, {"kind": "trajectory_failure", "episode_id": episode.episode_id,
                                "group_id": group_id, "batch_id": batch_id, "trajectory_id": rollout_id,
                                "actor_version": backend.actor_version, "reward": None, "J": None,
                                "training_eligible": False, "selector_failure": error.public(),
                                "timings": getattr(error, "rollout_timings", None)})
                            return error
                        except BaseException as error:
                            append_log(root, {"kind": "trajectory_failure", "episode_id": episode.episode_id,
                                "group_id": group_id, "batch_id": batch_id, "trajectory_id": rollout_id,
                                "actor_version": backend.actor_version, "reward": None, "J": None,
                                "training_eligible": False, "error_type": type(error).__name__,
                                "timings": getattr(error, "rollout_timings", None)})
                            raise
                        item.extra["rollout_id"] = rollout_id
                        append_log(root, {"kind": "trajectory", "episode_id": episode.episode_id,
                            "group_id": group_id, "batch_id": batch_id, "trajectory_id": rollout_id,
                            "actor_version": item.actor_version, **item.extra})
                        return item

                started = time.perf_counter()
                if getattr(backend, "supports_concurrent_generation", False):
                    outcomes = await asyncio.gather(*(sample(index) for index in range(limits.group_size)),
                                                    return_exceptions=True)
                else:
                    outcomes = [await sample(index) for index in range(limits.group_size)]
                for outcome in outcomes:
                    if isinstance(outcome, BaseException) and not isinstance(outcome, SelectorOperationalError):
                        raise outcome
                    if isinstance(outcome, SelectorOperationalError) and _permanent_selector_failure(outcome):
                        # Authentication/configuration failures cannot heal by
                        # silently consuming the rest of the scheduled dataset.
                        append_log(root, {"kind": "selector_repair_required", "batch_id": batch_id,
                            "group_id": group_id, "reason": "nonretryable_http_client_error",
                            "selector_failure": outcome.public(), "batch_committed": False,
                            "committed_cursor": deepcopy(boundary.cursor), "checkpoint": boundary.path})
                        raise outcome
                selector_failures = [outcome for outcome in outcomes if isinstance(outcome, SelectorOperationalError)]
                group = [outcome for outcome in outcomes if not isinstance(outcome, BaseException)]
                measured = len(group) == limits.group_size and not any(
                    item.extra.get("training_eligible") is False or item.reward is None for item in group)
                component = gdpo_group_components(group, variance_floor=loop.advantage_variance_floor,
                    task_weight=loop.advantage_task_weight,
                    collaboration_weight=loop.advantage_collaboration_weight) if measured else None
                raw_advantages, raw_std = group_advantages([item.reward for item in group]) if measured else (None, None)
                row = {"kind": "group_collected", "batch_id": batch_id, "group_id": group_id,
                    "episode_id": episode.episode_id, "epoch": state["epoch"], "position": state["position"],
                    "actor_version": backend.actor_version,
                    "rewards": [None if isinstance(item, BaseException) else item.reward for item in outcomes],
                    "sample_reward_std": raw_std,
                    "raw_reward_advantages_diagnostic": raw_advantages.tolist() if measured else None,
                    "valid_requests": [None if isinstance(item, BaseException) else item.extra["contract_valid"] for item in outcomes],
                    "member_status": ["selector_operational_failure" if isinstance(item, BaseException)
                                      else item.extra.get("replacement_status") for item in outcomes],
                    "selector_failures": [error.public() for error in selector_failures],
                    "measured": measured, "gdpo_channels": component, "advantages": None,
                    "denominator": limits.group_size, "completed_trajectories": len(group),
                    "rollout_seconds": time.perf_counter() - started,
                    "artificial_variance": False, "advantage_mode": loop.advantage_mode}
                append_log(root, row)
                groups.append(group)
                rows.append(row)
                components.append(component)
                state["groups_sampled"] += 1
                state["questions_seen"] += 1
                state["position"] += 1
                if not measured:
                    state["unmeasured_groups"] += 1
                    if selector_failures:
                        state["selector_failed_groups"] += 1
                elif component["zero_variance_channels"] == 2:
                    state["zero_variance_groups"] += 1
            state["batches_sampled"] += 1
            advantages, diagnostic = None, None
            if any(row["selector_failures"] for row in rows):
                skip_reason, skip_counter = "selector_operational_failure_entire_batch_discarded", "selector_failed_batches"
                state["consecutive_selector_failed_batches"] += 1
            elif any(component is None for component in components):
                skip_reason, skip_counter = "unmeasured_controls_in_batch", "unmeasured_batches"
            elif count < loop.questions_per_update or len({row["episode_id"] for row in rows}) != count:
                skip_reason, skip_counter = "incomplete_or_duplicate_question_batch", "incomplete_question_batches"
            else:
                advantages, diagnostic = gdpo_batch_advantages(components, variance_floor=loop.advantage_variance_floor)
                skip_reason = None if diagnostic["usable_signal"] else "zero_combined_advantage_variance"
                skip_counter = "zero_variance_batches"
            if not any(row["selector_failures"] for row in rows):
                # Semantic rejection or zero variance is not a provider outage.
                state["consecutive_selector_failed_batches"] = 0
            for index, row in enumerate(rows):
                row.update(kind="group", selected=skip_reason is None, reason=skip_reason,
                    advantages=None if advantages is None else advantages[index * limits.group_size:(index + 1) * limits.group_size])
                append_log(root, row)
                if row["advantages"] is not None:
                    _log_group(root, row, row["advantages"], row["sample_reward_std"])
            batch_record = {"kind": "advantage_batch", "batch_id": batch_id,
                "group_ids": [row["group_id"] for row in rows],
                "episode_ids": [row["episode_id"] for row in rows],
                "actor_version": backend.actor_version, "selected": skip_reason is None,
                "reason": skip_reason, "diagnostic": diagnostic,
                "sampled_question_denominator": count, "sampled_trajectory_denominator": count * limits.group_size,
                "completed_trajectories": sum(len(group) for group in groups),
                "whole_batch_discarded": skip_reason is not None,
                "committed_cursor_before_batch": deepcopy(boundary.cursor)}
            append_log(root, batch_record)
            if skip_reason is not None:
                state["skipped_batches"] += 1
                state["skipped_questions"] += count
                state[skip_counter] += 1
                boundary.publish(state, f"cursor-checkpoint-batch-{state['batches_sampled']:08d}")
                if state["consecutive_selector_failed_batches"] >= 3:
                    append_log(root, {"kind": "selector_repair_required", "batch_id": batch_id,
                        "reason": "three_consecutive_selector_failed_batches", "batch_committed": True,
                        "consecutive_selector_failed_batches": state["consecutive_selector_failed_batches"],
                        "committed_cursor": deepcopy(boundary.cursor), "checkpoint": boundary.path})
                    raise RuntimeError("persistent selector outage: at least three consecutive complete batches "
                                       "failed; repair the selector before resuming the committed checkpoint")
            else:
                flattened = [item for group in groups for item in group]
                with scope(stage="grpo_update", batch_id=batch_id, group_id=batch_id,
                           actor_version=backend.actor_version):
                    started = time.perf_counter()
                    update = (updater or update_grpo)(backend, flattened, limits, root / "update-evidence", batch_id,
                        optimizer=optimizer, step=state["updates"] + 1, retain_evidence=save_update_evidence,
                        advantage_batch=diagnostic)
                    update["backward_update_seconds"] = time.perf_counter() - started
                state["updates"] += 1
                state["actor_version"] = backend.actor_version
                state["updated_questions"] += count
                require("debug_grpo_actor_advanced", {"one_actor_advance_per_update": backend.actor_version == state["updates"]})
                state["nonzero_change_steps" if update["changed_elements"] > 0 else "zero_change_steps"] += 1
                # Every real update becomes recoverable before any fallible worker RPC.
                committed = boundary.publish(state, f"checkpoint-{state['updates']:08d}")
                append_log(root, {"kind": "update_committed", "batch_id": batch_id,
                    "optimizer_step": state["updates"], "actor_version": backend.actor_version,
                    "checkpoint": committed, "milestone": state["updates"] % loop.checkpoint_every == 0,
                    "committed_cursor": deepcopy(boundary.cursor), **update})
                synchronize = getattr(backend, "synchronize", None)
                if callable(synchronize):
                    started = time.perf_counter()
                    try:
                        synchronization = await synchronize(state["actor_version"])
                    except BaseException as error:
                        append_log(root, {"kind": "update", "batch_id": batch_id,
                            "optimizer_step": state["updates"], "actor_version": backend.actor_version,
                            **update, "rollout_synchronization_failed": True, "checkpoint": committed})
                        boundary.progress(state, "rollout_synchronization_failed", error_type=type(error).__name__)
                        raise
                    update["rollout_synchronization_seconds"] = time.perf_counter() - started
                    update["rollout_synchronization"] = synchronization
                update["GPU_memory"] = memory_metrics()
                update["learning_rate"] = limits.grpo_learning_rate
                append_log(root, {"kind": "update", "batch_id": batch_id, "group_id": batch_id,
                    "episode_ids": batch_record["episode_ids"], "group_ids": batch_record["group_ids"],
                    "optimizer_step": state["updates"], "actor_version": backend.actor_version, **update})
                del flattened
            boundary.progress(state, "running")
            del groups, rows, components, group
            gc.collect()
        final = root / "final-adapter"
        boundary.publish(state, "final-adapter")
        result = {"status": "training_complete", "stop_reason": "max_updates_reached" if state["updates"] >= loop.max_updates else "epochs_exhausted",
            "optimizer_steps": state["updates"], "new_optimizer_steps": state["updates"] - initial_updates,
            "actor_version": backend.actor_version, "final_checkpoint": str(final), "cursor": state,
            "loop": asdict(loop), "SFT_steps": 0, "evaluation_performed": False,
            "independent_verification_performed": False, "report_generated": False,
            "artificial_variance": False, "performance_claim": False, "save_update_evidence": save_update_evidence,
            "reward_gate_policy": "human_needs_collaboration_v1", "advantage_mode": loop.advantage_mode,
            "resume_scope": "adapter, optimizer, RNG and next completed multi-question batch boundary; selector future replies are not guaranteed identical"}
        from .sample_log import active
        logger = active(root)
        if logger is not None:
            result["sample_log"] = logger.summary()
        boundary.progress(state, "training_complete")
        write_json(root / "training-result.json", result)
        emit("debug_grpo_training_complete", output=result)
        return result

    except BaseException as error:
        boundary.failed(state, error)
        raise


async def train_loop(backend, processor, helper, selected, limits, loop, root, optimizer, *,
                     compatibility, seed=123, resume_state=None, save_update_evidence=False,
                     rollout=None, updater=None, checkpoint_saver=None):
    """Dispatch legacy single-question GRPO or explicit multi-question GDPO."""
    if loop.advantage_mode == "gdpo_two_channel":
        return await train_loop_gdpo(backend, processor, helper, selected, limits, loop, root, optimizer,
            compatibility=compatibility, seed=seed, resume_state=resume_state,
            save_update_evidence=save_update_evidence, rollout=rollout, updater=updater,
            checkpoint_saver=checkpoint_saver)
    import asyncio
    import time
    from .live_training import episode_rollout, group_advantages
    from .hardware import memory_metrics
    from .qwen_runtime import update_grpo

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if not selected or any(episode.split != "train" for episode in selected):
        raise ValueError("only declared training episodes can enter the training loop")
    from collab_vlm.research_plan.collaboration_labels import require_collaboration_labels
    require_collaboration_labels(selected)
    by_id = {episode.episode_id: episode for episode in selected}
    sampler = random.Random(seed)
    if resume_state is None:
        order = list(by_id)
        if loop.shuffle:
            sampler.shuffle(order)
        state = {"updates": 0, "actor_version": 0, "epoch": 0, "position": 0, "order": order,
            "questions_seen": 0, "groups_sampled": 0, "zero_variance_groups": 0, "skipped_questions": 0,
            "nonzero_change_steps": 0, "zero_change_steps": 0}
    else:
        state = deepcopy(resume_state["cursor"])
        sampler.setstate(resume_state["sampler_rng_state"])
    if backend.actor_version != state["actor_version"]:
        raise ValueError("loaded actor version and resume cursor disagree")
    initial_updates = state["updates"]
    checkpoint = checkpoint_saver or save_checkpoint
    boundary = _CommittedBoundary(root, backend, processor, optimizer, compatibility, sampler, checkpoint)
    boundary.publish(state, "initial-checkpoint")
    try:
        while state["epoch"] < loop.epochs and state["updates"] < loop.max_updates:
            if state["position"] == len(state["order"]):
                state["epoch"] += 1
                state["position"] = 0
                state["order"] = list(by_id)
                if loop.shuffle:
                    sampler.shuffle(state["order"])
                if state["epoch"] >= loop.epochs:
                    break
            episode = by_id[state["order"][state["position"]]]
            updated = False
            for attempt in range(loop.max_groups_per_question):
                group_id = f"epoch-{state['epoch'] + 1:04d}-question-{state['position'] + 1:08d}-group-{attempt + 1:04d}"
                if callable(getattr(helper, "begin_group", None)):
                    helper.begin_group(group_id)
                async def sample(index):
                    rollout_id = group_id + f"-rollout-{index + 1:04d}"
                    with scope(stage="grpo_rollout", group_id=group_id, rollout_id=rollout_id,
                               episode_id=episode.episode_id, actor_version=backend.actor_version):
                        try:
                            item = await (rollout or episode_rollout)(backend, helper, episode, limits)
                        except BaseException as error:
                            append_log(root, {"kind": "trajectory_failure", "episode_id": episode.episode_id,
                                "group_id": group_id, "trajectory_id": rollout_id,
                                "actor_version": backend.actor_version, "reward": None, "J": None,
                                "training_eligible": False, "error_type": type(error).__name__,
                                "timings": getattr(error, "rollout_timings", None)})
                            raise
                        item.extra["rollout_id"] = rollout_id
                        append_log(root, {"kind": "trajectory", "episode_id": episode.episode_id,
                            "group_id": group_id, "trajectory_id": rollout_id, "actor_version": item.actor_version,
                            **item.extra})
                        return item
                group_started = time.perf_counter()
                if getattr(backend, "supports_concurrent_generation", False):
                    outcomes = await asyncio.gather(*(sample(index) for index in range(limits.group_size)), return_exceptions=True)
                    for outcome in outcomes:
                        if isinstance(outcome, BaseException):
                            raise outcome
                    group = list(outcomes)
                else:
                    group = [await sample(index) for index in range(limits.group_size)]
                state["groups_sampled"] += 1
                if any(item.extra.get("training_eligible") is False or item.reward is None for item in group):
                    state["unmeasured_groups"] = state.get("unmeasured_groups", 0) + 1
                    append_log(root, {"kind": "group", "group_id": group_id, "episode_id": episode.episode_id,
                        "rewards": [item.reward for item in group], "selected": False,
                        "reason": "unmeasured_controls", "advantages": None, "sample_reward_std": None,
                        "member_status": [item.extra.get("replacement_status") for item in group],
                        "actor_version": backend.actor_version, "denominator": len(group),
                        "rollout_seconds": time.perf_counter() - group_started})
                    del group
                    continue
                advantages, std = group_advantages([item.reward for item in group])
                row = {"kind": "group", "group_id": group_id, "episode_id": episode.episode_id,
                    "epoch": state["epoch"], "position": state["position"], "actor_version": backend.actor_version,
                    "rewards": [item.reward for item in group], "sample_reward_std": std,
                    "advantages": advantages.tolist(), "valid_requests": [item.extra["contract_valid"] for item in group],
                    "selected": std > 1e-8, "artificial_variance": False,
                    "rollout_seconds": time.perf_counter() - group_started}
                from .qwen_runtime import group_collaboration_diagnostic
                row["collaboration_signal"] = group_collaboration_diagnostic(group, advantages, std)
                append_log(root, row)
                _log_group(root, row, advantages, std)     # SAMPLE-LOG HOOK 3: group outcome
                if std <= 1e-8:
                    state["zero_variance_groups"] += 1
                    del group
                    continue
                with scope(stage="grpo_update", group_id=group_id, episode_id=episode.episode_id,
                           actor_version=backend.actor_version):
                    update_started = time.perf_counter()
                    update = (updater or update_grpo)(backend, group, limits, root / "update-evidence", group_id,
                        optimizer=optimizer, step=state["updates"] + 1, retain_evidence=save_update_evidence)
                    update["backward_update_seconds"] = time.perf_counter() - update_started
                state["updates"] += 1
                state["actor_version"] = backend.actor_version
                require("debug_grpo_actor_advanced", {"one_actor_advance_per_update": backend.actor_version == state["updates"]})
                nonzero = update["changed_elements"] > 0
                state["nonzero_change_steps" if nonzero else "zero_change_steps"] += 1
                state["questions_seen"] += 1
                state["position"] += 1
                committed = boundary.publish(state, f"checkpoint-{state['updates']:08d}")
                append_log(root, {"kind": "update_committed", "group_id": group_id,
                    "optimizer_step": state["updates"], "actor_version": backend.actor_version,
                    "checkpoint": committed, "milestone": state["updates"] % loop.checkpoint_every == 0,
                    "committed_cursor": deepcopy(boundary.cursor), **update})
                synchronize = getattr(backend, "synchronize", None)
                if callable(synchronize):
                    sync_started = time.perf_counter()
                    try:
                        synchronization = await synchronize(state["actor_version"])
                    except BaseException as error:
                        boundary.progress(state, "rollout_synchronization_failed", error_type=type(error).__name__)
                        emit("debug_rollout_synchronization_failed", output={"actor_version": state["actor_version"],
                            "checkpoint": committed, "error_type": type(error).__name__})
                        raise
                    update["rollout_synchronization_seconds"] = time.perf_counter() - sync_started
                    update["rollout_synchronization"] = synchronization
                update["GPU_memory"] = memory_metrics()
                update["learning_rate"] = limits.grpo_learning_rate
                append_log(root, {"kind": "update", "episode_id": episode.episode_id, "group_id": group_id,
                    "optimizer_step": state["updates"], "actor_version": backend.actor_version, **update})
                updated = True
                del group
                break
            if not updated:
                state["questions_seen"] += 1
                state["position"] += 1
                state["skipped_questions"] += 1
                append_log(root, {"kind": "skipped_question", "episode_id": episode.episode_id,
                    "reason": "no eligible nonzero-variance group; see preserved group records", "optimizer_steps": state["updates"]})
            if not updated:
                boundary.publish(state, f"cursor-checkpoint-question-{state['questions_seen']:08d}")
            boundary.progress(state, "running")
            gc.collect()
        final = root / "final-adapter"
        boundary.publish(state, "final-adapter")
        reason = "max_updates_reached" if state["updates"] >= loop.max_updates else "epochs_exhausted"
        result = {"status": "training_complete", "stop_reason": reason, "optimizer_steps": state["updates"],
            "new_optimizer_steps": state["updates"] - initial_updates, "actor_version": backend.actor_version,
            "final_checkpoint": str(final), "cursor": state, "loop": asdict(loop),
            "SFT_steps": 0, "evaluation_performed": False, "independent_verification_performed": False,
            "report_generated": False, "artificial_variance": False, "performance_claim": False,
            "save_update_evidence": save_update_evidence,
            "reward_gate_policy": "human_needs_collaboration_v1",
            "resume_scope": "adapter, optimizer, RNG and next dataset position; evidence-selector replies/cache are not bitwise replayed"}
        boundary.progress(state, "training_complete")
        # SAMPLE-LOG HOOK 4: write the trace-log summary alongside the result.
        from .sample_log import active as _active_sample_log
        _logger = _active_sample_log(root)
        if _logger is not None:
            result["sample_log"] = _logger.summary()
        write_json(root / "training-result.json", result)
        emit("debug_grpo_training_complete", output=result)
        return result

    except BaseException as error:
        boundary.failed(state, error)
        raise


async def run_grpo(args, client):
    """Public normal-trainer entry point; caller owns credentials and CLI routing."""
    import torch
    from transformers import set_seed
    from collab_vlm.research_plan.data import load_episodes
    from .vllm_backend import create_generation_backend
    from .live_training import validate_sources
    from .qwen_runtime import (make_model, make_optimizer, release_model, restore_trainability,
                               trainable_parameters)
    from .hardware import hardware_info

    loop = loop_config(args)
    source_adapter, resume = getattr(args, "source_adapter", None), getattr(args, "resume", None)
    if source_adapter and resume:
        raise ValueError("source_adapter is a weights-only warm start; it cannot be combined with full resume")
    if resume or source_adapter:
        configuration = json.loads((Path(resume or source_adapter) / "adapter_config.json").read_text())
        if type(configuration.get("r")) is not int or configuration["r"] != args.lora_rank:
            raise ValueError("source adapter LoRA rank differs from configured lora_rank")
    hardware = hardware_info(args)
    set_seed(args.seed)
    torch.set_num_threads(4)
    metadata_only = getattr(args, "source_validation", "canonical_pixels") == "working_metadata"
    if metadata_only:
        from .working_dataset import DEFAULT_SOURCE, audit_working_dataset
        audit_working_dataset(Path(args.episodes).parent, expected_source=DEFAULT_SOURCE)
    episodes = load_episodes(args.episodes, check_images=not metadata_only,
                             collaboration_labels=getattr(args, "collaboration_labels", None))
    validate_sources(episodes, check_pixels=not metadata_only)
    selected = select_training_episodes(episodes, loop.train_episode_ids)
    from collab_vlm.research_plan.collaboration_labels import require_collaboration_labels
    label_inventory = require_collaboration_labels(selected)
    emit("debug_grpo_human_collaboration_labels", output=label_inventory)
    compatibility = compatibility_record(args, loop, episodes, selected)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # SAMPLE-LOG HOOK 0: activate per-sample trace logging for this run.
    if getattr(args, "sample_log", True):
        from .sample_log import install
        install(root, run_id=root.name,
                high_reward=getattr(args, "sample_log_high_reward", None),
                quality_threshold=getattr(args, "sample_log_quality_threshold", 0.75))
    if (root / "training-result.json").exists() or (root / "progress.json").exists():
        raise ValueError("normal training output must be fresh; resume into a new output directory")
    model, processor = make_model(args, resume or source_adapter)
    backend = None
    try:
        if source_adapter:
            bind_warm_start(model, source_adapter)
        compatibility["adapter_configuration"] = adapter_configuration(model)
        write_json(root / "trainer-config.json", {"loop": asdict(loop), "compatibility": compatibility,
            "source_adapter": str(source_adapter) if source_adapter else None, "resume": str(resume) if resume else None,
            "hardware": hardware, "SFT_steps": 0})
        names = set(trainable_parameters(model))
        optimizer = make_optimizer(trainable_parameters(model), args.limits.grpo_learning_rate,
            betas=(args.limits.adam_beta1, args.limits.adam_beta2), eps=args.limits.adam_eps,
            weight_decay=args.limits.weight_decay)
        resumed = load_resume(resume, compatibility, model, optimizer, loop) if resume else None
        if resumed is not None:
            write_json(root / "resume-audit.json", {**resumed["restoration_audit"], "worker_started": False})
        args.actor_version = resumed["cursor"]["actor_version"] if resumed else 0
        backend = await create_generation_backend(model, processor, args, root)
        restore_trainability(model, names)
        if resumed is not None:
            complete_resume_backend_audit(backend, resumed, root)
        write_json(root / "generation-backend.json", backend.backend_info())
        emit("debug_generation_backend", output=backend.backend_info())
        retrieval_profile = getattr(args, "retrieval", {})
        client.semantic_quality_gate = retrieval_profile.get("reject_contradictions", False)
        client.geometry_profile = retrieval_profile.get("geometry_profile", "legacy_rectangles_v1")
        client.region_max_attempts = retrieval_profile.get("max_attempts", 3)
        client.multi_region_options = {"image_binding": retrieval_profile.get("image_binding", False),
            "final_crop_audit": retrieval_profile.get("final_crop_audit", False)}
        helper = GroupRegionHelper(client, [episode for episode in episodes if episode.split == "train"], root / "regions")
        return await train_loop(backend, processor, helper, selected, args.limits, loop, root, optimizer,
            compatibility=compatibility, seed=args.seed, resume_state=resumed,
            save_update_evidence=getattr(args, "save_update_evidence", False))
    finally:
        try:
            if backend is not None:
                await backend.close()
        finally:
            release_model(model)
            del model
            gc.collect()
