"""Compose CoView's recipe from the installed official verl v0.6.1 config.

The recipe adds method metadata; optimizer, FSDP, rollout and checkpoint fields
remain official configuration options. Pure mapping helpers do not import a
model, CUDA, Ray, Hydra or verl and can be reviewed on a CPU-only host.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from collab_vlm.research_plan.protocol import SIGNED_CONTRAST_METRICS

from .advantages import DEFAULT_COLLABORATION_RANGE_FLOOR, collaboration_range_floor
from .storage import DEFAULT_KEEP_STEPS, DEFAULT_MIN_FREE_GIB
from api_pipeline.vllm_worker import VISION_ATTENTION_PROFILE, VISION_WORKER_CLASS


OFFICIAL_RELEASE = "v0.6.1"
CAMPAIGN_SECONDS = 7 * 24 * 60 * 60
LORA_TARGET_REGEX = r".*\.(q_proj|k_proj|v_proj|o_proj)$"


def _read_method(value):
    if isinstance(value, dict):
        return deepcopy(value)
    with Path(value).expanduser().open() as stream:
        return json.load(stream)


def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _bundle_dimensions(bundle):
    path = bundle / "data-manifest.json"
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"train": 1200, "val": 150, "test": 150}, 1948
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: invalid dataset receipt") from error
    if not isinstance(receipt, dict) or receipt.get("schema") != "coview-verl-data-v1":
        raise ValueError(f"{path}: expected a coview-verl-data-v1 dataset receipt")
    counts = receipt.get("counts")
    if not isinstance(counts, dict) or set(counts) != {"train", "val", "test"}:
        raise ValueError(f"{path}: expected train, val and test counts")
    for split, count in counts.items():
        _positive_integer(count, f"{path}: {split} count")
    visits = _positive_integer(receipt.get("scheduled_train_visits"), f"{path}: training visits")
    if visits < counts["train"]:
        raise ValueError(f"{path}: fewer visits than unique training questions")
    return counts, visits


def _check_selector_backend(method):
    # The hosted selector was removed; only the local vLLM server is accepted.
    if method["selector_backend"] != "local_vllm":
        raise ValueError("selector_backend must be local_vllm")


def build_rollout_limits(method):
    """Build the existing rollout contract without the retired launcher.

    The official worker only needs Limits, not the legacy two-GPU/local-72B
    namespace. Read every relevant method setting explicitly; in particular,
    an unlimited selector budget stays None rather than inheriting 32 calls.
    """
    _check_selector_backend(method)
    if method.get("sft", {}).get("enabled", False):
        raise ValueError("the official CoView rollout does not run SFT")
    from api_pipeline.live_training import Limits, check_tagged_answer_budget

    rl, training, reward = method["rl"], method["training"], method["reward"]
    limits = Limits(
        profile="qwen7b-grpo",
        sft_steps=0,
        group_size=training["group_size"],
        max_groups=training["max_groups_per_question"],
        max_helper_calls=method["selector_api"]["max_calls"],
        grpo_learning_rate=rl["learning_rate"],
        replay_tolerance=0.001,
        **{
            key: rl[key]
            for key in (
                "planner_tokens",
                "answer_tokens",
                "max_context",
                "max_response",
                "clip_range",
                "max_grad_norm",
                "adam_beta1",
                "adam_beta2",
                "adam_eps",
                "weight_decay",
                "temperature",
                "top_p",
                "top_k",
            )
        },
        reward_collaboration_weight=reward["collaboration"],
        reward_cost_weight=reward["communication"],
        reward_format_weight=reward["format"],
        contrast_metric=reward["contrast_metric"],
        planner_credit=reward.get("planner_credit", "replacement"),
        repeat_score_reads=method["logging"]["repeat_score_reads"],
        replay_policy=method["replay_policy"],
    )
    check_tagged_answer_budget(limits)
    return limits


def _validate_method(method, max_steps):
    training, rl = method["training"], method["rl"]
    _check_selector_backend(method)
    if method.get("source_adapter") is not None or method.get("resume") is not None:
        raise ValueError(
            "v012 starts from the base model; use official checkpoint resume separately"
        )
    if method.get("sft", {}).get("enabled", False):
        raise ValueError("this migration is reinforcement learning, not SFT")
    if training["group_size"] < 2 or training["questions_per_update"] < 1:
        raise ValueError("group_size must be >=2 and questions_per_update >=1")
    if training["epochs"] != 1:
        raise ValueError("the schedule defines the epoch; do not stack epochs")
    # Two accepted advantage recipes. "gdpo_two_channel" is the historical
    # per-channel standardised form; "mean_only" is the official GRPO estimator
    # with norm_adv_by_std_in_grpo=False, i.e. A = R - mean(R) over the question
    # group, with no per-channel or batch standardisation.
    if training["advantage_mode"] not in ("gdpo_two_channel", "mean_only"):
        raise ValueError("advantage_mode must be gdpo_two_channel or mean_only")
    if training["advantage_mode"] == "gdpo_two_channel":
        if (
            training["advantage_task_weight"] != 1.0
            or training["advantage_collaboration_weight"] != 2.0
            or training["advantage_variance_floor"] != 1e-4
        ):
            raise ValueError(
                "do not change CoView's accepted advantage formula during framework migration"
            )
    if rl["top_p"] != 1.0 or rl["top_k"] != 0 or rl["temperature"] <= 0:
        raise ValueError("v012 retains the full-support constrained training sampler")
    if rl["kl_coefficient"] != 0.0:
        raise ValueError("the current migration does not introduce a KL objective")
    reward = method["reward"]
    keys = {"collaboration", "communication", "format", "contrast_metric"}
    if (
        set(reward) - {"planner_credit"} != keys
        or reward["collaboration"] not in (0.5, 2.0)
        or reward["communication"] != 0.05
        or reward["format"] != 0.1
        or reward["contrast_metric"] not in SIGNED_CONTRAST_METRICS
        or reward.get("planner_credit", "replacement") not in ("replacement", "no_remote")
    ):
        raise ValueError("the accepted reward weights and signed linear contrast must be retained")
    limit = (
        training["max_updates"] if max_steps is None else _positive_integer(max_steps, "max_steps")
    )
    if limit > training["max_updates"]:
        raise ValueError("max_steps cannot expand the approved schedule")
    return limit


def build_method_config(method_config, bundle_dir, output_root, *, max_steps=None):
    """Keep the method unchanged, relocating fresh-run artifacts and TRAIN data."""
    method = _read_method(method_config)
    _validate_method(method, max_steps)
    bundle, output = (
        Path(bundle_dir).expanduser().resolve(),
        Path(output_root).expanduser().resolve(),
    )
    method["episodes"] = str(bundle / "train.jsonl")
    method["output_root"] = str(output)
    method["source_adapter"] = None
    method["resume"] = None
    method["cuda_visible_devices"] = "0"
    method["vllm"]["cuda_visible_devices"] = "0"
    # Each stage sets its own trainer cap while retaining the full method schedule.
    method["training"]["checkpoint_every"] = 1
    method["training"]["collaboration_range_floor"] = collaboration_range_floor(
        method["training"].get("collaboration_range_floor", DEFAULT_COLLABORATION_RANGE_FLOOR)
    )
    # The selector provider may change mid-run; keep the switch on disk so a
    # finished run can still say which backend produced which steps.
    history = method.setdefault("provider_history", [])
    entry = {
        "from_step": int(method.get("resume_from_step", 0)),
        "backend": method["selector_backend"],
        "model": method["selector_api"]["model"],
    }
    if not history or history[-1] != entry:
        history.append(entry)
    return method


def build_options(
    method_config,
    bundle_dir,
    output_root,
    *,
    max_steps=None,
    resume_mode="disable",
    resume_from_path=None,
    deadline_unix=None,
    saved_complete_batch=None,
):
    """Return typed dotted-path assignments to official ppo_trainer defaults."""
    method = _read_method(method_config)
    limit = _validate_method(method, max_steps)
    if resume_mode not in ("disable", "auto", "resume_path"):
        raise ValueError("resume_mode must be disable, auto, or resume_path")
    if (resume_mode == "resume_path") != (resume_from_path is not None):
        raise ValueError("resume_from_path is required only for resume_mode=resume_path")
    if saved_complete_batch is not None and (
        resume_mode != "resume_path" or Path(resume_from_path).name != "global_step_0"
    ):
        raise ValueError(
            "saved_complete_batch requires explicit restore of checkpoint global_step_0"
        )
    if resume_from_path is not None:
        resume_from_path = str(Path(resume_from_path).expanduser().resolve())
    if deadline_unix is None:
        deadline_unix = time.time() + CAMPAIGN_SECONDS
    if (
        isinstance(deadline_unix, bool)
        or not math.isfinite(float(deadline_unix))
        or deadline_unix <= 0
    ):
        raise ValueError("deadline_unix must be a finite positive timestamp")
    bundle, output = (
        Path(bundle_dir).expanduser().resolve(),
        Path(output_root).expanduser().resolve(),
    )
    rl, vllm, training = method["rl"], method["vllm"], method["training"]
    expected_counts, expected_visits = _bundle_dimensions(bundle)
    max_context = _positive_integer(rl["max_context"], "max_context")
    response_tokens = _positive_integer(rl["planner_tokens"], "planner_tokens") + _positive_integer(
        rl["answer_tokens"], "answer_tokens"
    )
    options = {
        "data.train_files": [str(bundle / "train.jsonl")],
        "data.val_files": [str(bundle / "val.jsonl")],
        "data.train_max_samples": -1,
        "data.val_max_samples": -1,
        "data.train_batch_size": training["questions_per_update"],
        # Pinned verl v0.6.1 sends the whole validation split in one batch if unset.
        # The CoView worker issues the evidence requests in a validation batch concurrently.
        "data.val_batch_size": 1,
        "data.max_prompt_length": max_context,
        "data.max_response_length": response_tokens,
        "data.return_raw_chat": True,
        "data.return_raw_input_ids": True,
        "data.return_multi_modal_inputs": False,
        "data.shuffle": False,
        "data.validation_shuffle": False,
        "data.seed": method["seed"],
        "data.dataloader_num_workers": 0,
        "data.filter_overlong_prompts": False,
        "data.truncation": "error",
        "data.custom_cls.path": "pkg://coview_verl.data",
        "data.custom_cls.name": "CoViewDataset",
        "data.coview_train_schedule": str(bundle / "train-schedule.json"),
        "data.coview_expected_train_visits": expected_visits,
        "data.coview_expected_counts": expected_counts,
        "actor_rollout_ref.model.path": method["model"],
        "actor_rollout_ref.model.lora_adapter_path": None,
        "actor_rollout_ref.model.lora_rank": method["lora_rank"],
        "actor_rollout_ref.model.lora_alpha": 2 * method["lora_rank"],
        # v0.6.1 HFModelConfig declares this as Optional[str], so a ListConfig
        # fails dataclass conversion. PEFT supports this equivalent suffix regex.
        "actor_rollout_ref.model.target_modules": LORA_TARGET_REGEX,
        "actor_rollout_ref.model.exclude_modules": ".*visual.*",
        "actor_rollout_ref.model.override_config.attn_implementation": "flash_attention_2",
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.model.enable_activation_offload": False,
        "actor_rollout_ref.model.use_remove_padding": False,
        "actor_rollout_ref.model.use_fused_kernels": False,
        "actor_rollout_ref.actor.strategy": "fsdp",
        "actor_rollout_ref.actor.freeze_vision_tower": True,
        # verl multiplies this question count by rollout.n. Use the full rollout
        # batch for the single optimizer update required by the fused replay.
        "actor_rollout_ref.actor.ppo_mini_batch_size": training["questions_per_update"],
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.ppo_micro_batch_size": None,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.shuffle": False,
        "actor_rollout_ref.actor.use_dynamic_bsz": False,
        "actor_rollout_ref.actor.use_torch_compile": False,
        "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-mean",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
        "actor_rollout_ref.actor.clip_ratio": rl["clip_range"],
        "actor_rollout_ref.actor.clip_ratio_low": rl["clip_range"],
        "actor_rollout_ref.actor.clip_ratio_high": rl["clip_range"],
        "actor_rollout_ref.actor.grad_clip": rl["max_grad_norm"],
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        # Despite the name, upstream reads old_log_probs here. In decoupled
        # mode these are the frozen pre-update HF probabilities; true vLLM
        # behavior LPs supply the independent sequence importance correction.
        "actor_rollout_ref.actor.use_rollout_log_probs": True,
        "actor_rollout_ref.actor.optim.lr": rl["learning_rate"],
        "actor_rollout_ref.actor.optim.betas": [rl["adam_beta1"], rl["adam_beta2"]],
        "actor_rollout_ref.actor.optim.weight_decay": rl["weight_decay"],
        "actor_rollout_ref.actor.optim.override_optimizer_config": {"eps": rl["adam_eps"]},
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
        "actor_rollout_ref.actor.optim.lr_warmup_steps": 0,
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.0,
        "actor_rollout_ref.actor.optim.total_training_steps": limit,
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.actor.fsdp_config.model_dtype": "bf16",
        "actor_rollout_ref.actor.fsdp_config.dtype": "bfloat16",
        "actor_rollout_ref.actor.fsdp_config.use_orig_params": True,
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile": False,
        "actor_rollout_ref.actor.checkpoint.save_contents": ["model", "optimizer", "extra"],
        "actor_rollout_ref.actor.checkpoint.load_contents": ["model", "optimizer", "extra"],
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.mode": "sync",
        "actor_rollout_ref.rollout.dtype": "bfloat16",
        "actor_rollout_ref.rollout.n": training["group_size"],
        "actor_rollout_ref.rollout.temperature": rl["temperature"],
        "actor_rollout_ref.rollout.top_p": rl["top_p"],
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.do_sample": True,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": vllm["gpu_memory_utilization"],
        "actor_rollout_ref.rollout.max_model_len": vllm["max_model_len"],
        "actor_rollout_ref.rollout.max_num_seqs": vllm["max_num_seqs"],
        "actor_rollout_ref.rollout.max_num_batched_tokens": vllm["max_num_batched_tokens"],
        "actor_rollout_ref.rollout.enforce_eager": bool(vllm.get("enforce_eager", True)),
        "actor_rollout_ref.rollout.free_cache_engine": True,
        # Official vLLM sleep level 2 discards inference weights and reloads
        # base + LoRA on wake. Sleep level 1 keeps a second full pinned CPU
        # copy, which exhausted this 64 GiB host during run-04 initialization.
        "actor_rollout_ref.rollout.layered_summon": False,
        "actor_rollout_ref.rollout.load_format": "safetensors",
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        # The eight siblings of a question share one planner prompt and image.
        # verl resets the prefix cache before every sleep, so no cached block
        # outlives the actor weights that produced it.
        "actor_rollout_ref.rollout.enable_prefix_caching": True,
        "actor_rollout_ref.rollout.skip_tokenizer_init": False,
        "actor_rollout_ref.rollout.engine_kwargs.vllm": {
            "logprobs_mode": "processed_logprobs",
            "generation_config": "vllm",
            "structured_outputs_config": {"backend": "xgrammar"},
            "worker_cls": VISION_WORKER_CLASS,
            "additional_config": {"coview_vision_attention_profile": VISION_ATTENTION_PROFILE},
            "mm_processor_kwargs": {
                "use_fast": False,
                "min_pixels": 3136,
                "max_pixels": vllm["image_max_pixels"],
                "size": {"shortest_edge": 3136, "longest_edge": vllm["image_max_pixels"]},
            },
            "limit_mm_per_prompt": {"image": vllm["max_images_per_prompt"], "video": 0},
            "skip_mm_profiling": vllm["skip_mm_profiling"],
            # vLLM 0.11.0's processor cache can evict, while merging one prompt, an
            # item it reported cached for that prompt (multimodal/processing.py
            # _merge_mm_kwargs) -> AssertionError "Expected a cached item for mm_hash".
            # 0 disables both mirrored caches; prefix caching still content-hashes.
            "mm_processor_cache_gb": 0,
        },
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 0.0,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 1.0,
        "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
        "algorithm.adv_estimator": (
            "grpo" if method["training"]["advantage_mode"] == "mean_only" else "coview_gdpo"
        ),
        "algorithm.use_kl_in_reward": False,
        "algorithm.kl_ctrl.kl_coef": 0.0,
        # Official GRPO divides by the group std by default; Dr. GRPO shows that
        # inflates low-variance groups, so the mean-only recipe disables it.
        "algorithm.norm_adv_by_std_in_grpo": method["training"]["advantage_mode"] != "mean_only",
        "algorithm.coview_task_weight": 1.0,
        "algorithm.coview_collaboration_weight": 2.0,
        "algorithm.coview_variance_floor": 1e-4,
        "algorithm.coview_collaboration_range_floor": collaboration_range_floor(
            method["training"].get("collaboration_range_floor", DEFAULT_COLLABORATION_RANGE_FLOOR)
        ),
        "algorithm.coview_zero_variance": "skip_update",
        "algorithm.rollout_correction.bypass_mode": False,
        "algorithm.rollout_correction.use_policy_gradient": False,
        "algorithm.rollout_correction.rollout_is": "sequence",
        "algorithm.rollout_correction.rollout_is_threshold": 1e30,
        "algorithm.rollout_correction.rollout_rs": None,
        "algorithm.rollout_correction.rollout_token_veto_threshold": None,
        "algorithm.rollout_correction.rollout_is_batch_normalize": False,
        "reward_model.enable": False,
        "reward_model.reward_manager": "coview",
        "reward_model.launch_reward_fn_async": False,
        "trainer.total_epochs": 1,
        "trainer.total_training_steps": limit,
        "trainer.project_name": "coview",
        "trainer.experiment_name": "v012-official-verl-fresh",
        "trainer.logger": ["console", "tensorboard", "wandb"],
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": 1,
        "trainer.balance_batch": False,
        "trainer.save_freq": 1,
        "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.resume_mode": resume_mode,
        "trainer.resume_from_path": resume_from_path,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.default_hdfs_dir": None,
        "trainer.del_local_ckpt_after_load": False,
        "trainer.val_before_train": False,
        "trainer.test_freq": -1,
        "trainer.use_legacy_worker_impl": "enable",
        "trainer.rollout_data_dir": str(output / "official-rollout-records"),
        "trainer.validation_data_dir": str(output / "official-validation-records"),
        "actor_rollout_ref.coview": {
            "min_free_disk_gib": _positive_integer(
                training.get("min_free_disk_gib", DEFAULT_MIN_FREE_GIB), "min_free_disk_gib"
            ),
            "rollout_keep_steps": _positive_integer(
                training.get("rollout_keep_steps", DEFAULT_KEEP_STEPS), "rollout_keep_steps"
            ),
            "config_path": str(output / "method-config.json"),
            "output_root": str(output),
            "deadline_unix": float(deadline_unix),
            "official_release": OFFICIAL_RELEASE,
            "test_manifest": str(bundle / "test.jsonl"),
        },
    }
    if saved_complete_batch is not None:
        options["actor_rollout_ref.coview"]["saved_complete_batch"] = {
            "source_attempt": str(Path(saved_complete_batch).expanduser().resolve()),
            "checkpoint": str(Path(resume_from_path).expanduser().resolve()),
        }
    return options


def build_config(
    method_config,
    bundle_dir,
    output_root,
    *,
    max_steps=None,
    resume_mode="disable",
    resume_from_path=None,
    deadline_unix=None,
    official_config_dir=None,
    saved_complete_batch=None,
):
    """Compose the pinned upstream YAML, then apply the typed recipe options.

    This does not write files, initialize a model, start Ray or run any request.
    The corresponding method-config.json is written only by the CLI below.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    if official_config_dir is None:
        spec = importlib.util.find_spec("verl")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("install the pinned official verl v0.6.1 source before composing")
        official_config_dir = (
            Path(next(iter(spec.submodule_search_locations))) / "trainer" / "config"
        )
    official_config_dir = Path(official_config_dir).resolve()
    if not (official_config_dir / "ppo_trainer.yaml").is_file():
        raise ValueError("official_config_dir must contain upstream ppo_trainer.yaml")
    with initialize_config_dir(config_dir=str(official_config_dir), version_base=None):
        config = compose(config_name="ppo_trainer")
    options = build_options(
        method_config,
        bundle_dir,
        output_root,
        max_steps=max_steps,
        resume_mode=resume_mode,
        resume_from_path=resume_from_path,
        deadline_unix=deadline_unix,
        saved_complete_batch=saved_complete_batch,
    )
    # Only explicit CoView additions and the documented official dataclass field
    # omitted from its YAML may create new keys. This catches accidental typos.
    extra_paths = {"actor_rollout_ref.actor.use_rollout_log_probs", "actor_rollout_ref.coview"}
    with open_dict(config):
        for key, value in options.items():
            may_add = key in extra_paths or key.startswith(
                ("data.coview_", "algorithm.coview_", "actor_rollout_ref.model.override_config.")
            )
            parent_key, field = key.rsplit(".", 1)
            parent = OmegaConf.select(config, parent_key)
            # DictConfig membership treats mandatory values ("???") as
            # missing. They are declared schema keys and must be assignable.
            if not may_add and (parent is None or field not in parent.keys()):
                raise KeyError(f"{key} is absent from the pinned official config")
            OmegaConf.update(config, key, value, merge=False, force_add=may_add)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-config", required=True)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--resume-mode", choices=("disable", "auto", "resume_path"), default="disable"
    )
    parser.add_argument("--resume-from-path")
    parser.add_argument(
        "--saved-complete-batch", help="One preserved, unupdated step-one rollout directory"
    )
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--official-config-dir")
    args = parser.parse_args(argv)
    output = Path(args.output_root).expanduser().resolve()
    yaml_path, method_path = output / "verl-config.yaml", output / "method-config.json"
    if yaml_path.exists() or method_path.exists():
        raise FileExistsError(
            "keep existing run configs immutable; use them for resume or choose a fresh output root"
        )
    # Compose both files from the same snapshot, even if the input path changes.
    args.method_config = _read_method(args.method_config)
    config = build_config(**vars(args))
    method = build_method_config(
        args.method_config, args.bundle_dir, args.output_root, max_steps=args.max_steps
    )
    from omegaconf import OmegaConf

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".compose-") as temporary:
        staged_method = Path(temporary) / method_path.name
        staged_yaml = Path(temporary) / yaml_path.name
        staged_method.write_text(
            json.dumps(method, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        OmegaConf.save(config, staged_yaml, resolve=True)
        # Publish the launchable YAML last. link() atomically refuses existing
        # names, including a config published since the initial existence check.
        os.link(staged_method, method_path)
        try:
            os.link(staged_yaml, yaml_path)
        except OSError:
            method_path.unlink()
            raise
    print(
        json.dumps(
            {
                "method_config": str(method_path),
                "verl_config": str(yaml_path),
                "official_release": OFFICIAL_RELEASE,
                "optimizer_step_limit": config.trainer.total_training_steps,
                "training_started": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
