"""CPU checks for model/method preservation and official configuration wiring."""

from copy import deepcopy
import ast
import json
import os

import pytest
from pathlib import Path
import re
import tempfile
import unittest

from coview_verl.config import (
    build_config,
    build_method_config,
    build_options,
    build_rollout_limits,
    LORA_TARGET_REGEX,
)


SOURCE = Path(__file__).resolve().parents[1]
METHOD = SOURCE / "tests" / "fixtures" / "method.json"


def official_config_dir():
    return (
        Path(os.environ["COVIEW_VERL_SOURCE"]).expanduser().resolve()
        / "verl"
        / "trainer"
        / "config"
    )


class ConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.method = json.loads(METHOD.read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bundle = Path(self.temp.name).resolve() / "data"
        self.output = Path(self.temp.name).resolve() / "new-run"

    def options(self, **kwargs):
        return build_options(
            self.method, self.bundle, self.output, deadline_unix=2000000000, **kwargs
        )

    def test_fixture_method_builds_rollout_limits_without_legacy_selector_defaults(self):
        from api_pipeline.live_training import Limits

        self.assertNotIn("evidence_selector", self.method)
        before = deepcopy(self.method)
        limits = build_rollout_limits(self.method)
        self.assertIsInstance(limits, Limits)
        self.assertEqual(self.method, before)
        self.assertIsNone(limits.max_helper_calls)
        self.assertEqual(
            (
                limits.reward_collaboration_weight,
                limits.reward_format_weight,
                limits.reward_cost_weight,
            ),
            (2.0, 0.1, 0.05),
        )
        self.assertEqual((limits.temperature, limits.top_p, limits.top_k), (1.0, 1.0, 0))
        self.assertEqual((limits.group_size, limits.max_groups, limits.sft_steps), (4, 1, 0))
        self.assertEqual((limits.planner_tokens, limits.answer_tokens), (512, 128))
        self.assertEqual((limits.max_context, limits.max_response), (8192, 8192))
        self.assertEqual(limits.grpo_learning_rate, 1e-5)
        self.assertEqual(limits.contrast_metric, "signed_linear")
        self.assertEqual(limits.replay_policy, "trajectory_importance")
        self.assertFalse(limits.repeat_score_reads)
        altered = deepcopy(self.method)
        altered["selector_backend"] = "local_72b"
        with self.assertRaisesRegex(ValueError, "selector_backend must be local_vllm"):
            build_rollout_limits(altered)
        altered = deepcopy(self.method)
        del altered["selector_api"]["max_calls"]
        with self.assertRaises(KeyError):
            build_rollout_limits(altered)

    def test_named_replacement_baselines_and_planner_credit_reach_rollout_limits(self):
        for metric in ("signed_linear_max", "signed_linear_mean", "signed_linear_min"):
            with self.subTest(metric=metric):
                self.method["reward"].update(contrast_metric=metric, planner_credit="no_remote")
                self.options()
                limits = build_rollout_limits(self.method)
                self.assertEqual(
                    (limits.contrast_metric, limits.planner_credit), (metric, "no_remote")
                )
        self.method["reward"]["planner_credit"] = "typo"
        with self.assertRaises(ValueError):
            self.options()

    def test_non_local_selector_backend_is_rejected(self):
        from api_pipeline.selector import EvidenceClient, SelectorError, build_payload

        for backend in ("model_studio", "openrouter", "local_72b", None):
            altered = deepcopy(self.method)
            altered["selector_backend"] = backend
            with self.subTest(backend=backend):
                for build in (
                    build_rollout_limits,
                    self.options_for,
                    lambda method: build_method_config(method, self.bundle, self.output),
                ):
                    with self.assertRaisesRegex(ValueError, "selector_backend must be local_vllm"):
                        build(altered)
                with self.assertRaisesRegex(SelectorError, "local_vllm"):
                    EvidenceClient({**altered["selector_api"], "backend": backend}, self.temp.name)
                with self.assertRaisesRegex(SelectorError, "local_vllm"):
                    build_payload(
                        {**altered["selector_api"], "backend": backend},
                        {"messages": [], "response_format": {"json_schema": {"schema": {}}}},
                    )
        self.assertFalse(self.output.exists())
        client = EvidenceClient(
            {**self.method["selector_api"], "backend": "local_vllm"}, self.temp.name
        )
        self.assertEqual(client.start()["backend"], "local_vllm_openai")

    def options_for(self, method):
        return build_options(method, self.bundle, self.output, deadline_unix=2000000000)

    def test_collaboration_range_floor_is_persisted_and_configurable(self):
        for specified, expected in ((None, 0.0125), (0, 0.0), (0.02, 0.02)):
            method = deepcopy(self.method)
            if specified is not None:
                method["training"]["collaboration_range_floor"] = specified
            self.assertEqual(
                build_method_config(method, self.bundle, self.output)["training"][
                    "collaboration_range_floor"
                ],
                expected,
            )
            self.assertEqual(
                build_options(method, self.bundle, self.output)[
                    "algorithm.coview_collaboration_range_floor"
                ],
                expected,
            )

    def test_optimizer_minibatch_is_eight_trajectories_not_thirty_two(self):
        cfg = self.options()
        self.assertEqual(cfg["data.train_batch_size"], 2)
        self.assertEqual(
            cfg["actor_rollout_ref.actor.ppo_mini_batch_size"] * cfg["actor_rollout_ref.rollout.n"],
            8,
        )
        self.assertEqual(cfg["actor_rollout_ref.actor.ppo_epochs"], 1)
        self.assertEqual(cfg["actor_rollout_ref.actor.optim.lr"], 1e-5)
        self.assertEqual(
            cfg["actor_rollout_ref.actor.optim.override_optimizer_config"], {"eps": 1e-8}
        )
        self.assertEqual(cfg["trainer.total_training_steps"], 974)

    def test_method_channels_and_probability_correction_are_preserved(self):
        cfg = self.options()
        self.assertEqual(cfg["algorithm.adv_estimator"], "coview_gdpo")
        self.assertEqual(cfg["algorithm.coview_collaboration_weight"], 2.0)
        self.assertEqual(cfg["algorithm.coview_variance_floor"], 1e-4)
        self.assertEqual(cfg["algorithm.coview_zero_variance"], "skip_update")
        self.assertFalse(cfg["algorithm.rollout_correction.bypass_mode"])
        self.assertEqual(cfg["algorithm.rollout_correction.rollout_is"], "sequence")
        self.assertEqual(cfg["algorithm.rollout_correction.rollout_is_threshold"], 1e30)
        self.assertTrue(cfg["actor_rollout_ref.actor.use_rollout_log_probs"])
        self.assertFalse(cfg["algorithm.rollout_correction.rollout_is_batch_normalize"])
        self.assertEqual(cfg["actor_rollout_ref.actor.loss_agg_mode"], "seq-mean-token-mean")
        self.assertFalse(cfg["actor_rollout_ref.actor.use_kl_loss"])

    def test_optimizer_minibatch_covers_the_configured_question_batch(self):
        self.method["training"].update(group_size=8, questions_per_update=16)
        cfg = self.options()
        self.assertEqual(cfg["actor_rollout_ref.actor.ppo_mini_batch_size"], 16)
        self.assertEqual(cfg["data.train_batch_size"] * cfg["actor_rollout_ref.rollout.n"], 128)
        self.assertEqual(cfg["actor_rollout_ref.actor.ppo_epochs"], 1)

    def test_present_invalid_bundle_receipt_cannot_use_historical_defaults(self):
        self.bundle.mkdir()
        path = self.bundle / "data-manifest.json"
        counts = {"train": 2, "val": 1, "test": 1}
        receipt = {"schema": "coview-verl-data-v1", "counts": counts, "scheduled_train_visits": 4}
        for data in (
            {},
            {**receipt, "schema": "unknown"},
            {**receipt, "counts": {"train": 2, "val": 1}},
            {**receipt, "counts": {**counts, "test": True}},
            {**receipt, "scheduled_train_visits": 1},
            {**receipt, "scheduled_train_visits": "4"},
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "data-manifest"):
                path.write_text(json.dumps(data))
                self.options()

    def test_fresh_lora_sampler_sleep_and_full_checkpoint(self):
        cfg = self.options(max_steps=2)
        self.assertEqual(cfg["actor_rollout_ref.model.path"], self.method["model"])
        self.assertIsNone(cfg["actor_rollout_ref.model.lora_adapter_path"])
        self.assertEqual(cfg["actor_rollout_ref.model.lora_rank"], 8)
        self.assertEqual(cfg["actor_rollout_ref.model.lora_alpha"], 16)
        self.assertEqual(cfg["actor_rollout_ref.model.target_modules"], LORA_TARGET_REGEX)
        self.assertEqual(cfg["actor_rollout_ref.rollout.mode"], "sync")
        self.assertEqual(cfg["actor_rollout_ref.rollout.load_format"], "safetensors")
        self.assertEqual(cfg["actor_rollout_ref.rollout.gpu_memory_utilization"], 0.74)
        self.assertTrue(cfg["actor_rollout_ref.actor.fsdp_config.param_offload"])
        self.assertTrue(cfg["actor_rollout_ref.actor.fsdp_config.optimizer_offload"])
        self.assertTrue(cfg["actor_rollout_ref.rollout.free_cache_engine"])
        self.assertFalse(cfg["actor_rollout_ref.rollout.layered_summon"])
        engine = cfg["actor_rollout_ref.rollout.engine_kwargs.vllm"]
        self.assertEqual(engine["logprobs_mode"], "processed_logprobs")
        self.assertEqual(engine["mm_processor_cache_gb"], 0)
        self.assertEqual(engine["generation_config"], "vllm")
        self.assertEqual(engine["structured_outputs_config"], {"backend": "xgrammar"})
        self.assertEqual(
            engine["worker_cls"], "api_pipeline.vllm_vision_worker.QwenVisionFlashWorker"
        )
        self.assertEqual(
            engine["additional_config"],
            {"coview_vision_attention_profile": "qwen2_5_vl_upstream_flash_attn_v011"},
        )
        self.assertEqual(engine["limit_mm_per_prompt"], {"image": 2, "video": 0})
        self.assertFalse(engine["mm_processor_kwargs"]["use_fast"])
        self.assertEqual(
            cfg["actor_rollout_ref.actor.checkpoint.save_contents"], ["model", "optimizer", "extra"]
        )
        self.assertEqual(cfg["trainer.save_freq"], 1)
        self.assertEqual(cfg["trainer.max_actor_ckpt_to_keep"], 2)
        self.assertEqual(cfg["trainer.total_training_steps"], 2)

    @pytest.mark.integration(verl_source=True)
    def test_engine_extras_do_not_duplicate_official_llm_constructor_keywords(self):
        source = (
            official_config_dir().parents[1]
            / "workers"
            / "rollout"
            / "vllm_rollout"
            / "vllm_rollout_spmd.py"
        )
        tree = ast.parse(source.read_text())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "LLM"
        ]
        self.assertEqual(len(calls), 1)
        explicit = {keyword.arg for keyword in calls[0].keywords if keyword.arg is not None}
        extras = self.options()["actor_rollout_ref.rollout.engine_kwargs.vllm"]
        self.assertFalse(set(extras) & explicit)

    def test_lora_regex_retains_only_the_four_language_projection_suffixes(self):
        target = self.options()["actor_rollout_ref.model.target_modules"]
        intended = {"q_proj", "k_proj", "v_proj", "o_proj"}
        for leaf in intended | {
            "qkv",
            "gate_proj",
            "up_proj",
            "down_proj",
            "q_proj_extra",
            "lm_head",
        }:
            name = "model.language_model.layers.4.self_attn." + leaf
            self.assertEqual(bool(re.fullmatch(target, name)), leaf in intended, name)

    def test_heldout_test_is_not_a_training_or_validation_input(self):
        cfg = self.options()
        self.assertEqual(cfg["data.val_batch_size"], 1)
        self.assertEqual(cfg["actor_rollout_ref.coview"]["min_free_disk_gib"], 20)
        self.assertEqual(cfg["actor_rollout_ref.coview"]["rollout_keep_steps"], 5)
        self.assertEqual(cfg["data.train_files"], [str(self.bundle / "train.jsonl")])
        self.assertEqual(cfg["data.val_files"], [str(self.bundle / "val.jsonl")])
        self.assertEqual(cfg["data.custom_cls.path"], "pkg://coview_verl.data")
        self.assertFalse(cfg["data.shuffle"])
        self.assertFalse(cfg["data.filter_overlong_prompts"])
        self.assertEqual(cfg["data.truncation"], "error")
        self.assertFalse(cfg["trainer.val_before_train"])
        self.assertEqual(cfg["trainer.test_freq"], -1)
        self.assertEqual(cfg["data.coview_expected_train_visits"], 1948)
        self.assertEqual(
            cfg["actor_rollout_ref.coview"]["test_manifest"], str(self.bundle / "test.jsonl")
        )

    def test_method_copy_preserves_rewards_schedule_and_campaign_spend(self):
        before = deepcopy(self.method)
        copied = build_method_config(self.method, self.bundle, self.output, max_steps=2)
        self.assertEqual(self.method, before)
        for key in ("reward", "rl", "retrieval", "logging"):
            self.assertEqual(copied[key], before[key])
        self.assertEqual(copied["training"]["train_schedule"], before["training"]["train_schedule"])
        self.assertEqual(len(copied["training"]["train_schedule"]), 1948)
        self.assertEqual(len(set(copied["training"]["train_schedule"])), 1200)
        self.assertEqual(copied["selector_api"], before["selector_api"])
        self.assertEqual(copied["selector_api"]["model"], "qwen32b")
        self.assertIsNone(copied["selector_api"]["max_calls"])
        self.assertEqual(copied["selector_backend"], "local_vllm")
        self.assertEqual(copied["selector_api"]["prompt_usd_per_million"], 0.0)
        self.assertEqual(copied["selector_api"]["completion_usd_per_million"], 0.0)
        self.assertFalse(self.output.exists(), "mapping preparation must not write or launch a run")

    def test_rejects_expanded_schedule_incompatible_resume_or_method_changes(self):
        for kwargs in (
            {"max_steps": 975},
            {"max_steps": 0},
            {"max_steps": True},
            {"resume_mode": "resume_path"},
            {"resume_from_path": "/old"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.options(**kwargs)
        self.method["reward"]["collaboration"] = 100
        with self.assertRaisesRegex(ValueError, "reward weights"):
            self.options()

    @pytest.mark.integration(verl_source=True, packages=("hydra", "omegaconf"))
    def test_compose_real_official_yaml(self):
        config = build_config(
            self.method,
            self.bundle,
            self.output,
            max_steps=2,
            deadline_unix=2000000000,
            official_config_dir=official_config_dir(),
        )
        from omegaconf import OmegaConf

        result = OmegaConf.to_container(config, resolve=True)
        self.assertEqual(
            result["actor_rollout_ref"]["actor"]["_target_"], "verl.workers.config.FSDPActorConfig"
        )
        self.assertEqual(result["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"], 2)
        self.assertEqual(result["actor_rollout_ref"]["rollout"]["name"], "vllm")
        self.assertEqual(result["algorithm"]["rollout_correction"]["rollout_is"], "sequence")
        self.assertEqual(result["actor_rollout_ref"]["coview"]["deadline_unix"], 2000000000)

    @pytest.mark.integration(verl=True, packages=("hydra", "transformers", "peft"))
    def test_actual_hf_model_dataclass_and_peft_accept_regex_without_loading_weights(self):
        from omegaconf import OmegaConf
        from transformers import Qwen2_5_VLConfig, GenerationConfig
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.model import HFModelConfig
        from peft import LoraConfig, TaskType
        from peft.tuners.tuners_utils import check_target_module_exists

        # Exercise the real structured-config conversion with only local config
        # files. No tokenizer, policy weights, network or GPU is constructed.
        model_dir = Path(self.temp.name).resolve() / "config-only-model"
        hf_config = Qwen2_5_VLConfig()
        hf_config.architectures = ["Qwen2_5_VLForConditionalGeneration"]
        hf_config.save_pretrained(model_dir)
        GenerationConfig().save_pretrained(model_dir)
        model_config = omega_conf_to_dataclass(
            OmegaConf.create(
                {
                    "path": str(model_dir),
                    "load_tokenizer": False,
                    "target_modules": LORA_TARGET_REGEX,
                    "exclude_modules": ".*visual.*",
                    "override_config": {"attn_implementation": "sdpa"},
                }
            ),
            HFModelConfig,
        )
        self.assertEqual(model_config.target_modules, LORA_TARGET_REGEX)
        self.assertIsNone(model_config.tokenizer)
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            target_modules=model_config.target_modules,
            exclude_modules=model_config.exclude_modules,
        )
        self.assertEqual(peft_config.target_modules, LORA_TARGET_REGEX)
        self.assertTrue(
            check_target_module_exists(
                peft_config, "model.language_model.layers.0.self_attn.q_proj"
            )
        )
        self.assertFalse(
            check_target_module_exists(peft_config, "model.language_model.layers.0.mlp.gate_proj")
        )
        self.assertFalse(check_target_module_exists(peft_config, "model.visual.blocks.0.q_proj"))


if __name__ == "__main__":
    unittest.main()
