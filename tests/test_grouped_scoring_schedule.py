"""CPU execution-order tests; all model outputs and API work are injected.

Exercise the real rollout/reward path and the real CoView residency context.
These fixtures do not establish GPU numerical equivalence or speedup.
"""

import asyncio
from contextlib import asynccontextmanager, nullcontext
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from api_pipeline.multi_rollout import episode_rollout
from api_pipeline.live_training import Limits
from api_pipeline.tagged_scoring import TaggedAnswerScoringError
from collab_vlm.research_plan.agent_loop import Generation, Rendered


class Backend:
    actor_version = 7
    request = "Show the cabinet handle beside the shelf."

    def __init__(self, *, fail=None, session=True):
        self.events, self.generated, self.readings, self.texts = [], [], [], {}
        self.fail = fail
        if not session:
            self.scoring_session = None

    async def render(self, messages):
        images = tuple(
            part["image"]
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image"
        )
        text = "\n".join(
            message["content"]
            if isinstance(message["content"], str)
            else "\n".join(part["text"] for part in message["content"] if part["type"] == "text")
            for message in messages
        )
        planner = "CURRENT_EPISODE_DATA_JSON" in text
        return Rendered((10, 11) if planner else (20, 21), images, {}, text)

    def _inputs(self, prompt, ids=None):
        return {"input_ids": np.array([prompt.token_ids if ids is None else ids])}

    async def generate(self, request_id, prompt, sampling):
        name = request_id.rsplit("/", 1)[-1]
        self.events.append("generate:" + name)
        ordinal = len(self.generated) + 1
        if name == "contract":
            raw = json.dumps(
                {
                    "local_observation": "T06 shows the visible cabinet.",
                    "local_evidence": ["T06"],
                    "missing_information": "The handle is hidden.",
                    "collaborator": "UAV1",
                    "request": self.request,
                    "budget": "1/8",
                }
            )
        else:
            raw = "<think>The visible evidence supports this choice.</think><answer>B</answer>"
        self.texts[ordinal] = raw
        result = Generation(
            (ordinal,),
            (-0.2 * ordinal,),
            7,
            raw_text=raw,
            finish_reason="stop",
            sampling={**sampling, "seed": 100 + ordinal},
            backend="cpu_fixture",
            prompt_token_ids=prompt.token_ids,
        )
        self.generated.append((request_id, prompt, result))
        return result

    def decode(self, ids):
        return self.texts[ids[0]]

    @asynccontextmanager
    async def scoring_session(self):
        self.events.append("score_enter")
        try:
            yield
        finally:
            self.events.append("score_release")

    async def tagged_answer_option_scores(self, request_id, prompt, generation, labels, sampling):
        name = request_id.rsplit("/", 1)[-1]
        self.events.append("score:" + name)
        self.readings.append((request_id, prompt, generation, labels, sampling))
        if name == self.fail:
            raise TaggedAnswerScoringError("generation has no reliable answer label: fixture")
        probability = {"original": 0.8, "local": 0.4, "cross": 0.2, "same": 0.3, "no_remote": 0.9}[
            name
        ]
        return {
            "actor_version": 7,
            "log_likelihoods": {"A": math.log(1 - probability), "B": math.log(probability)},
        }


class Helper:
    def __init__(self, root):
        self.root = root
        self.client = SimpleNamespace(calls=[])

    def retrieve_original(self, episode, parsed):
        locals_ = [np.full((128, 128, 3), 40, dtype=np.uint8)]
        remote = np.full((128, 256, 3), 80, dtype=np.uint8)
        meta = {
            "region_folder": str(self.root / "selection-1"),
            "remote_cells": 32,
            "selections": {},
            "semantic_reviews": {},
        }
        return locals_, remote, meta

    def complete_replacements(self, episode, parsed, locals_, remote, meta):
        conditions = {
            "original": (locals_, remote),
            "local": ([np.full_like(locals_[0], 20)], remote),
            "cross": (locals_, np.full_like(remote, 120)),
            "same": (locals_, np.full_like(remote, 160)),
        }
        return conditions, {**meta, "controls_valid": True, "controls_status": "computed"}


class RolloutScheduleTests(unittest.TestCase):
    def test_placeholder_request_stops_before_retrieval_or_answer(self):
        for request in ("NONE/NONE", "NONE for local-only answering."):
            with self.subTest(request=request), patch.object(Backend, "request", request):
                with patch.object(
                    Helper, "retrieve_original", side_effect=AssertionError("retrieved")
                ):
                    result, backend = self.run_rollout()
                self.assertFalse(result.extra["contract_valid"])
                self.assertEqual(result.extra["retrieval_calls"], 0)
                self.assertEqual(result.extra["reward"]["communication_penalty"], 0)
                self.assertGreater(result.extra["reward"]["format_penalty"], 0)
                self.assertEqual(backend.events, ["generate:contract"])

    def run_rollout(
        self,
        *,
        necessity=True,
        target="B",
        fail=None,
        session=True,
        credit="replacement",
        accuracy_only=False,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "source.png"
            Image.fromarray(np.full((512, 512, 3), 40, dtype=np.uint8)).save(image)
            episode = SimpleNamespace(
                episode_id="fixture-train",
                question="Is the handle visible?",
                local_image=str(image),
                collaborators=(SimpleNamespace(id="UAV1", description="Opposite view"),),
                options={"A": "No", "B": "Yes"},
                answer=target,
                source_group="fixture-group",
                split="train",
                annotations={"local_view_id": "UAV2", "needs_collaboration": necessity},
            )
            backend = Backend(fail=fail, session=session)
            limits = Limits(
                planner_tokens=512,
                answer_tokens=256,
                reward_collaboration_weight=2,
                contrast_metric="signed_linear",
                planner_credit=credit,
            )
            result = asyncio.run(
                episode_rollout(backend, Helper(root), episode, limits, accuracy_only=accuracy_only)
            )
            return result, backend

    def test_all_generations_precede_scores_and_preserve_actions_and_reward(self):
        result, backend = self.run_rollout()
        self.assertEqual(
            backend.events,
            [
                "generate:contract",
                "generate:answer",
                "generate:local",
                "generate:cross",
                "generate:same",
                "score_enter",
                "score:original",
                "score:local",
                "score:cross",
                "score:same",
                "score_release",
            ],
        )
        self.assertEqual(
            [generation.sampling["seed"] for _, _, generation in backend.generated],
            [101, 102, 103, 104, 105],
        )
        self.assertEqual(result.response_ids, [1, 20, 21, 2])
        self.assertEqual(result.mask, [1, 0, 0, 1])
        self.assertEqual(result.old_logprobs, [-0.2, 0.0, 0.0, -0.4])
        self.assertAlmostEqual(result.extra["reward"]["Jswap"], 0.4)
        self.assertAlmostEqual(result.reward, 1 - 0.05 / 8 + 2 * 0.4)
        self.assertEqual(result.extra["scores_complete"], True)
        for index, (_, prompt, generation, labels, sampling) in enumerate(backend.readings):
            self.assertIs(generation, backend.generated[index + 1][2])
            self.assertEqual(prompt.prompt_text, backend.readings[0][1].prompt_text)
            self.assertEqual(
                sampling, {k: v for k, v in generation.sampling.items() if k != "seed"}
            )
            self.assertEqual(labels, ("A", "B"))

    def test_no_remote_credit_uses_only_original_local_pixels_and_replaces_j(self):
        from coview_verl.advantages import channels_from_reward
        from api_pipeline.live_training import gdpo_group_components

        result, backend = self.run_rollout(credit="no_remote")
        orig = backend.readings[0][1]
        name, prompt, generated, labels, sampling = backend.readings[-1]
        self.assertTrue(name.endswith("/no_remote"))
        self.assertEqual(len(prompt.images), 1)
        np.testing.assert_array_equal(prompt.images[0], orig.images[0])
        self.assertNotIn("Image 2:", prompt.prompt_text)
        self.assertIn("Is the handle visible?", prompt.prompt_text)
        self.assertEqual(backend.generated[-1][2], generated)
        self.assertEqual(len(backend.generated), 6)
        self.assertEqual(result.extra["diagnostic_answer_generations"], 4)
        self.assertFalse(result.extra["condition_answers"]["no_remote"]["training_action"])
        reward = result.extra["reward"]
        self.assertAlmostEqual(reward["Jswap"], 0.4)
        self.assertAlmostEqual(reward["D_no_remote"], -0.1)
        self.assertAlmostEqual(reward["collaboration_reward"], -0.2)
        self.assertAlmostEqual(result.reward, 1 - 0.05 / 8 - 0.2)
        self.assertAlmostEqual(channels_from_reward(reward)[1], -0.1)
        self.assertAlmostEqual(
            gdpo_group_components([result] * 2)["collaboration_channel"][0], -0.1
        )
        self.assertEqual(result.mask, [1, 0, 0, 1])
        self.assertEqual(result.extra["retrieval_calls"], 0)

    def test_legacy_scalar_actor_cannot_apply_no_remote_credit_to_answer_tokens(self):
        from api_pipeline.qwen_runtime import update_grpo

        with self.assertRaisesRegex(ValueError, "stage-specific"):
            update_grpo(
                None,
                [],
                Limits(contrast_metric="signed_linear", planner_credit="no_remote"),
                None,
                0,
            )

    def test_sample_report_uses_active_credit_for_budget_and_contested_rewards(self):
        from api_pipeline.sample_log import assess_quality

        result, _ = self.run_rollout(credit="no_remote")
        reward = result.extra["reward"]
        reward["budget"] = "1/2"
        result.extra["retrieval"]["unresolved_control_contradictions"] = ["unclear"]
        self.assertIn("budget_inflation", assess_quality(result.extra)["flags"])
        self.assertNotIn(
            "positive_bonus_with_contested_control", assess_quality(result.extra)["flags"]
        )

    def test_no_remote_credit_is_recomputed_from_condition_scores_in_audit(self):
        from coview_verl.audit import trajectory_audit, InvalidEvidence

        result, backend = self.run_rollout(credit="no_remote")
        row = {
            "extra": result.extra,
            "actor_version": backend.actor_version,
            "reward": result.reward,
            "_source": "fixture",
            "_line": 1,
            "at": "fixture",
        }
        with patch("coview_verl.audit.generation_audit", return_value={}):
            checked = trajectory_audit(row, expected_credit="no_remote")
            self.assertAlmostEqual(checked["C"], -0.1)
            self.assertAlmostEqual(checked["J"], 0.4)
            with self.assertRaisesRegex(InvalidEvidence, "planner credit"):
                trajectory_audit(row, expected_credit="replacement")
            result.extra["reward"]["D_no_remote"] = 0.4
            with self.assertRaisesRegex(InvalidEvidence, "no-remote decision contrast"):
                trajectory_audit(row)

    def test_accuracy_evaluation_does_not_run_decision_counterfactual(self):
        result, backend = self.run_rollout(credit="no_remote", accuracy_only=True)
        self.assertFalse(backend.readings)
        self.assertFalse(result.extra["training_eligible"])
        self.assertEqual(len(backend.generated), 2)

    def test_missing_no_remote_reading_is_ineligible_and_zero_gate_skips_it(self):
        result, backend = self.run_rollout(fail="no_remote", credit="no_remote")
        self.assertIsNone(result.reward)
        self.assertFalse(result.extra["training_eligible"])
        self.assertEqual(result.extra["option_score_audits"]["no_remote"]["status"], "unmeasured")
        self.assertAlmostEqual(result.extra["reward"]["Jswap"], 0.4)
        self.assertIsNone(result.extra["reward"]["D_no_remote"])
        self.assertEqual(result.extra["replacement_status"], "computed")
        self.assertEqual(
            result.extra["reward"]["counterfactual_status"], "unmeasured_no_remote_score"
        )
        for kwargs in ({"target": "A"}, {"necessity": False}):
            result, backend = self.run_rollout(credit="no_remote", **kwargs)
            self.assertFalse(any(name.endswith("no_remote") for name in backend.events))
            self.assertEqual(result.extra["reward"]["collaboration_reward"], 0)
            self.assertIsNone(result.extra["reward"].get("D_no_remote"))

    def test_necessity_gate_still_measures_every_condition(self):
        # A correct answer keeps all four conditions even when the necessity
        # gate zeroes the bonus, because J stays auditable.
        result, backend = self.run_rollout(necessity=False, target="B")
        self.assertEqual(len(backend.readings), 4)
        self.assertAlmostEqual(result.extra["reward"]["Jswap"], 0.4)
        self.assertEqual(result.extra["reward"]["collaboration_reward"], 0.0)

    def test_wrong_answer_skips_counterfactuals(self):
        # The correctness gate already zeroes the collaboration term, so a wrong
        # answer cannot be changed by the replacement selections. Skip them.
        result, backend = self.run_rollout(necessity=True, target="A")
        # No option score is needed either: J never reaches the reward.
        self.assertEqual(len(backend.readings), 0)
        self.assertIsNone(result.extra["reward"]["Jswap"])
        self.assertEqual(result.extra["reward"]["collaboration_reward"], 0.0)
        self.assertEqual(result.extra["replacement_status"], "skipped_wrong_answer")
        self.assertAlmostEqual(result.reward, -0.05 / 8)

    def test_unmeasured_control_preserves_other_scores_and_releases_session(self):
        result, backend = self.run_rollout(fail="cross")
        self.assertIsNone(result.reward)
        self.assertEqual(result.extra["option_score_audits"]["cross"]["status"], "unmeasured")
        self.assertEqual(set(result.extra["probabilities"]), {"original", "local", "same"})
        self.assertEqual(backend.events[-1], "score_release")
        self.assertEqual(len(backend.readings), 4)

    def test_backend_without_session_remains_supported(self):
        result, backend = self.run_rollout(session=False)
        self.assertEqual(len(backend.readings), 4)
        self.assertAlmostEqual(result.reward, 1 - 0.05 / 8 + 2 * 0.4)
        self.assertNotIn("score_enter", backend.events)

    def test_policy_version_changes_remain_rejected(self):
        original_generate = Backend.generate
        captured = []

        async def changed_generation(backend, request_id, prompt, sampling):
            generation = await original_generate(backend, request_id, prompt, sampling)
            if request_id.endswith("/local"):
                backend.actor_version += 1
                captured.append(backend)
            return generation

        with patch.object(Backend, "generate", changed_generation):
            with self.assertRaisesRegex(ValueError, "same frozen actor"):
                self.run_rollout()
        self.assertFalse(captured[0].readings)

        original_score = Backend.tagged_answer_option_scores

        async def changed_score(backend, *args):
            reading = await original_score(backend, *args)
            captured.append(backend)
            return {**reading, "actor_version": 8}

        with patch.object(Backend, "tagged_answer_option_scores", changed_score):
            with self.assertRaisesRegex(ValueError, "same finite frozen policy"):
                self.run_rollout()
        self.assertEqual(captured[-1].events[-1], "score_release")


class CoViewResidencyTests(unittest.TestCase):
    def test_real_residency_context_loads_and_releases_once_even_on_error(self):
        # Torch is unnecessary for this state-machine check. If unavailable,
        # provide only the autocast context used at the injected score boundary.
        try:
            module = importlib.import_module("coview_verl.backend")
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
                module = importlib.import_module("coview_verl.backend")
        for failure in (False, True):
            events = []
            backend = module.CoViewBackend.__new__(module.CoViewBackend)
            backend._scoring_session_active = False
            backend.worker = SimpleNamespace(
                actor=SimpleNamespace(device_name="cpu", param_dtype=None)
            )

            async def enter():
                events.append("load")

            backend.enter_scoring = enter
            backend._release_scoring_views = lambda: events.append("release")

            async def score(self, index):
                events.append("score:" + str(index))
                if failure and index == 1:
                    raise RuntimeError("fixture scoring failure")
                return index

            async def run():
                async with backend.scoring_session():
                    for i in range(4):
                        await backend.tagged_answer_option_scores(i)

            with (
                patch.object(module, "torch", SimpleNamespace(autocast=lambda **kw: nullcontext())),
                patch.object(module.HFBackend, "tagged_answer_option_scores", score),
            ):
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "fixture scoring failure"):
                        asyncio.run(run())
                else:
                    asyncio.run(run())
                self.assertFalse(backend._scoring_session_active)
                self.assertEqual(events.count("load"), 1)
                self.assertEqual(events.count("release"), 1)
                self.assertEqual(events[-1], "release")
                events.clear()
                self.assertEqual(asyncio.run(backend.tagged_answer_option_scores(0)), 0)
                self.assertEqual(events, ["load", "score:0", "release"])


if __name__ == "__main__":
    unittest.main()
