"""Concurrent CoView rollout: continuous batching, deferred scoring, call attribution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import unittest

from collab_vlm.research_plan.agent_loop import Rendered


def _output(request_id, prompt_ids):
    token = SimpleNamespace(logprob=-0.5)
    sample = SimpleNamespace(
        token_ids=(81, 99),
        logprobs=[{81: token}, {99: token}],
        text="ok",
        finish_reason="stop",
        stop_reason=None,
    )
    return SimpleNamespace(
        request_id=request_id, finished=True, prompt_token_ids=list(prompt_ids), outputs=[sample]
    )


class FakeLLMEngine:
    """Minimal LLMEngine surface used by the CoView step driver."""

    def __init__(self, steps_per_request=3):
        self.steps, self.added, self.finished_at = 0, [], {}
        self.remaining, self.prompts, self.aborted = {}, {}, []
        self.steps_per_request = steps_per_request

    def list_loras(self):
        return [1]

    def add_request(self, request_id, prompt, params, lora_request=None):
        self.added.append((self.steps, request_id, params.seed))
        self.remaining[request_id] = self.steps_per_request
        self.prompts[request_id] = prompt

    def step(self):
        self.steps += 1
        done = []
        for request_id in list(self.remaining):
            self.remaining[request_id] -= 1
            if not self.remaining[request_id]:
                del self.remaining[request_id]
                self.finished_at[request_id] = self.steps
                done.append(_output(request_id, (7, 8)))
        return done

    def abort_request(self, request_ids):
        self.aborted += list(request_ids)


def driver_backend(engine):
    from coview_verl.backend import CoViewBackend

    backend = object.__new__(CoViewBackend)
    backend.worker = SimpleNamespace(
        rollout=SimpleNamespace(inference_engine=SimpleNamespace(llm_engine=engine))
    )
    backend.actor_version, backend.seed, backend.serial = 3, 1000, 300000
    backend.mode, backend._rollout_actor_version, backend._active_lora_id = "rollout", 3, 1
    backend._engine_checked, backend.engine_evidence = True, {"vllm_version": "0.11.0"}
    backend.image_kwargs = {"max_pixels": 1920 * 1080}
    backend.eos_ids = (2,)
    backend._pending, backend._flush_task = [], None
    backend._lock_loop = backend._lock = None
    backend._score_gate = None
    backend._cache, backend.cache_capacity = {}, 16
    return backend


SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_tokens": 4}


class DriverFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_engine_dependency_failure_reaches_every_waiting_request(self):
        from unittest.mock import patch

        backend = driver_backend(FakeLLMEngine())
        prompt = Rendered((7, 8), (), {}, "chat")
        with patch.dict("sys.modules", {"vllm": None}):
            outcomes = await asyncio.wait_for(
                asyncio.gather(
                    backend.generate("first", prompt, SAMPLING),
                    backend.generate("second", prompt, SAMPLING),
                    return_exceptions=True,
                ),
                timeout=0.2,
            )
        self.assertTrue(all(isinstance(error, ModuleNotFoundError) for error in outcomes))
        self.assertIsNone(backend._flush_task)


class ContinuousBatchingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Exercise CoView's scheduler with a fake engine; these tests do not
        # import vLLM or claim coverage of its CUDA implementation.
        from unittest.mock import patch

        class SamplingParams(SimpleNamespace):
            pass

        class LoRARequest:
            def __init__(self, name, identifier, path):
                self.lora_name = name
                self.lora_int_id = identifier
                self.lora_path = path

        modules = {
            "vllm": SimpleNamespace(SamplingParams=SamplingParams),
            "vllm.sampling_params": SimpleNamespace(
                RequestOutputKind=SimpleNamespace(FINAL_ONLY="final_only"),
                StructuredOutputsParams=SamplingParams,
            ),
            "vllm.lora": SimpleNamespace(),
            "vllm.lora.request": SimpleNamespace(LoRARequest=LoRARequest),
        }
        mocked = patch.dict("sys.modules", modules)
        mocked.start()
        self.addCleanup(mocked.stop)

    async def test_engine_failure_still_reaches_callers_when_abort_also_fails(self):
        engine = FakeLLMEngine()
        backend = driver_backend(engine)
        prompt = Rendered((7, 8), (), {}, "chat")

        def fail_step():
            raise ValueError("engine step failed")

        def fail_abort(request_ids):
            raise RuntimeError("engine abort failed")

        engine.step = fail_step
        engine.abort_request = fail_abort
        outcomes = await asyncio.wait_for(
            asyncio.gather(
                backend.generate("first", prompt, SAMPLING),
                backend.generate("second", prompt, SAMPLING),
                return_exceptions=True,
            ),
            timeout=0.2,
        )
        self.assertTrue(all(isinstance(error, ValueError) for error in outcomes))
        self.assertEqual([str(error) for error in outcomes], ["engine step failed"] * 2)
        self.assertIsNone(backend._flush_task)

    async def test_later_request_joins_while_earlier_is_in_flight(self):
        engine = FakeLLMEngine()
        backend = driver_backend(engine)
        prompt = Rendered((7, 8), (), {}, "chat")

        async def late():
            while engine.steps < 1:
                await asyncio.sleep(0)
            return await backend.generate("b", prompt, SAMPLING)

        first, second = await asyncio.gather(backend.generate("a", prompt, SAMPLING), late())
        added = {request_id: step for step, request_id, _ in engine.added}
        # LLM.generate would only add "b" after "a" finished at step 3.
        self.assertLess(added["verl-v3-300002"], engine.finished_at["verl-v3-300001"])
        # Seeds and per-request IDs still follow submission order exactly.
        self.assertEqual([seed for *_, seed in engine.added], [1000 + 300001, 1000 + 300002])
        self.assertEqual(first.sampling["seed"], 1000 + 300001)
        self.assertEqual(first.generation_batch_id, "verl-v3-300001")
        self.assertEqual(second.generation_batch_id, "verl-v3-300002")
        self.assertEqual(first.token_ids, (81, 99))
        self.assertIsNone(backend._flush_task)

    async def test_images_are_content_addressed_not_request_unique(self):
        engine = FakeLLMEngine(steps_per_request=1)
        backend = driver_backend(engine)
        import numpy as np

        image = np.zeros((28, 28, 3), dtype=np.uint8)
        prompt = Rendered((7, 8), (image,), {}, "chat")
        await asyncio.gather(*(backend.generate(f"q{i}", prompt, SAMPLING) for i in range(2)))
        for payload in engine.prompts.values():
            self.assertNotIn("multi_modal_uuids", payload)
            self.assertEqual(len(payload["multi_modal_data"]["image"]), 1)

    async def test_prompt_mismatch_fails_only_that_request(self):
        engine = FakeLLMEngine(steps_per_request=1)
        backend = driver_backend(engine)
        good, bad = Rendered((7, 8), (), {}, "chat"), Rendered((9,), (), {}, "chat")
        results = await asyncio.gather(
            backend.generate("g", good, SAMPLING),
            backend.generate("b", bad, SAMPLING),
            return_exceptions=True,
        )
        self.assertEqual(results[0].token_ids, (81, 99))
        self.assertIsInstance(results[1], RuntimeError)

    async def test_generation_waits_for_a_running_scoring_round(self):
        engine = FakeLLMEngine(steps_per_request=1)
        backend = driver_backend(engine)
        events = []
        original_add = engine.add_request
        engine.add_request = lambda *a, **k: (
            events.append("generation_added"),
            original_add(*a, **k),
        )

        async def enter_scoring():
            events.append("enter_scoring")

        backend.enter_scoring = enter_scoring
        backend._release_scoring_views = lambda: events.append("release")
        backend.begin_rollout_batch(2)
        backend.SCORING_ROUND_MIN = 1

        async def scorer():
            async with backend.scoring_session():
                events.append("score_start")
                await asyncio.sleep(0.005)
                events.append("score_end")
            backend.end_trajectory()

        async def generator():
            while "score_start" not in events:
                await asyncio.sleep(0)
            result = await backend.generate("late", Rendered((7, 8), (), {}, "chat"), SAMPLING)
            backend.end_trajectory()
            return result

        _, generated = await asyncio.gather(scorer(), generator())
        self.assertEqual(generated.token_ids, (81, 99))
        self.assertEqual(
            events, ["enter_scoring", "score_start", "score_end", "release", "generation_added"]
        )
        backend.end_rollout_batch()
        self.assertEqual(backend.last_scoring_rounds, 1)


class DeferredScoringTests(unittest.IsolatedAsyncioTestCase):
    async def test_scores_wait_for_all_generation_and_share_one_engine_switch(self):
        from coview_verl.backend import CoViewBackend

        backend = object.__new__(CoViewBackend)
        backend._lock_loop = backend._lock = None
        backend._cache, backend.cache_capacity = {}, 16
        events = []

        async def enter_scoring():
            events.append("enter_scoring")

        backend.enter_scoring = enter_scoring
        backend._release_scoring_views = lambda: events.append("release")
        backend.begin_rollout_batch(3)

        async def scorer(name, delay):
            await asyncio.sleep(delay)
            async with backend.scoring_session():
                events.append("score:" + name)
                async with backend.scoring_session():  # nested reads reuse the session
                    events.append("nested:" + name)
            backend.end_trajectory()

        async def generator():
            for _ in range(5):
                await asyncio.sleep(0.001)
            events.append("last_generation")
            backend.end_trajectory()

        await asyncio.gather(scorer("a", 0), scorer("b", 0.002), generator())
        backend.end_rollout_batch()
        self.assertEqual(events[0], "last_generation")
        self.assertEqual(events.count("enter_scoring"), 1)
        self.assertEqual(events.count("release"), 1)
        self.assertEqual(events[-1], "release")
        self.assertEqual(
            sorted(e for e in events if e.startswith("score:")), ["score:a", "score:b"]
        )

    async def test_failed_trajectory_still_releases_waiting_scorers(self):
        from coview_verl.backend import CoViewBackend

        backend = object.__new__(CoViewBackend)
        backend._lock_loop = backend._lock = None
        backend._cache, backend.cache_capacity = {}, 16
        events = []

        async def enter_scoring():
            events.append("enter_scoring")

        backend.enter_scoring = enter_scoring
        backend._release_scoring_views = lambda: events.append("release")
        backend.begin_rollout_batch(2)

        async def scorer():
            async with backend.scoring_session():
                events.append("score")
            backend.end_trajectory()

        async def failing():
            try:
                await asyncio.sleep(0.001)
                raise ValueError("selector failed")
            finally:
                backend.end_trajectory()

        results = await asyncio.wait_for(
            asyncio.gather(scorer(), failing(), return_exceptions=True), 2
        )
        self.assertIsInstance(results[1], ValueError)
        self.assertEqual(events, ["enter_scoring", "score", "release"])


class RenderCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_sized_cache_and_early_planner_release(self):
        from collections import OrderedDict
        from coview_verl.backend import CoViewBackend

        backend = object.__new__(CoViewBackend)
        backend._cache, backend.cache_capacity = OrderedDict(), 16
        backend.begin_rollout_batch(128)
        self.assertEqual(backend.cache_capacity, 640)
        planner, other = Rendered((1,), (), {}, "p"), Rendered((2,), (), {}, "a")
        backend._cache[id(planner)] = (planner, {})
        backend._cache[id(other)] = (other, {})
        backend.release_render(planner)
        backend.release_render(Rendered((1,), (), {}, "p"))  # equal but not the same render
        self.assertEqual(list(backend._cache), [id(other)])
        backend.end_rollout_batch()
        self.assertEqual((len(backend._cache), backend.cache_capacity), (0, 16))

    async def test_identical_sibling_renders_share_one_processor_call(self):
        from collections import OrderedDict
        import numpy as np
        from PIL import Image
        from collab_vlm.research_plan.inference import HFBackend
        from coview_verl.backend import CoViewBackend

        calls = []

        class Processor:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "|".join(
                    part.get("text", "<img>") for m in messages for part in m["content"]
                )

            def __call__(self, text, images=None, return_tensors="pt"):
                import torch

                calls.append(text)
                return {
                    "input_ids": torch.tensor([[len(text), 7]]),
                    "pixel_values": torch.tensor([[float(np.asarray(images[0]).sum())]]),
                }

        backend = object.__new__(CoViewBackend)
        import torch

        backend.processor, backend._cache, backend.cache_capacity = Processor(), OrderedDict(), 16
        backend.device = torch.device("cpu")

        def messages(value):
            image = Image.fromarray(np.full((4, 4, 3), value, dtype=np.uint8))
            return [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": image}, {"type": "text", "text": "q"}],
                }
            ]

        unbatched = await backend.render(messages(3))  # outside a batch: base behaviour
        backend.begin_rollout_batch(8)
        first = await backend.render(messages(3))
        second = await backend.render(messages(3))  # sibling: new PIL object, same pixels
        third = await backend.render(messages(4))  # different pixels must miss
        self.assertEqual(len(calls), 3)
        self.assertIsNot(first, second)
        self.assertEqual(
            (first.token_ids, first.prompt_text), (second.token_ids, second.prompt_text)
        )
        self.assertIs(
            backend._inputs(first)["pixel_values"], backend._inputs(second)["pixel_values"]
        )
        self.assertTrue(
            np.array_equal(
                np.asarray(second.images[0]), np.asarray(messages(3)[0]["content"][0]["image"])
            )
        )
        self.assertNotEqual(
            backend._inputs(third)["pixel_values"].item(),
            backend._inputs(first)["pixel_values"].item(),
        )
        self.assertEqual(unbatched.token_ids, first.token_ids)
        backend.end_rollout_batch()
        await backend.render(messages(3))
        self.assertEqual(len(calls), 4)  # cache does not outlive the batch
        self.assertTrue(issubclass(CoViewBackend, HFBackend))


class ScoringRoundTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_engine_opens_a_mid_batch_round_and_the_rest_score_last(self):
        from coview_verl.backend import CoViewBackend

        backend = object.__new__(CoViewBackend)
        backend._lock_loop = backend._lock = None
        backend._cache, backend.cache_capacity = {}, 16
        events = []

        async def enter_scoring():
            events.append("enter_scoring")

        backend.enter_scoring = enter_scoring
        backend._release_scoring_views = lambda: events.append("release")
        backend.begin_rollout_batch(4)
        backend.SCORING_ROUND_MIN = 2

        async def scorer(name, delay):
            await asyncio.sleep(delay)
            async with backend.scoring_session():
                events.append("score:" + name)
            backend.end_trajectory()

        async def generator():
            await asyncio.sleep(0.01)
            events.append("last_generation")
            backend.end_trajectory()

        await asyncio.wait_for(
            asyncio.gather(scorer("a", 0), scorer("b", 0), scorer("c", 0.005), generator()), 2
        )
        backend.end_rollout_batch()
        self.assertEqual(backend.last_scoring_rounds, 2)
        self.assertEqual((events.count("enter_scoring"), events.count("release")), (2, 2))
        first_release = events.index("release")
        self.assertEqual(sorted(events[1:first_release]), ["score:a", "score:b"])
        self.assertEqual(events[-3:], ["enter_scoring", "score:c", "release"])
        self.assertLess(events.index("last_generation"), events.index("score:c"))


class SelectorPriorityTests(unittest.TestCase):
    def test_waiting_donor_calls_are_admitted_before_waiting_original_calls(self):
        import threading
        from api_pipeline.selector import _PrioritySlots

        slots, order, started = _PrioritySlots(1), [], threading.Event()
        release = threading.Event()

        def holder():
            with slots.acquire(1):
                started.set()
                release.wait(2)

        def caller(name, priority):
            with slots.acquire(priority):
                order.append(name)

        first = threading.Thread(target=holder)
        first.start()
        started.wait(2)
        threads = [
            threading.Thread(target=caller, args=args)
            for args in (("remote-a", 1), ("remote-b", 1), ("donor", 0))
        ]
        for thread in threads:
            thread.start()
        while len(slots._waiting) < 3:
            threading.Event().wait(0.001)
        release.set()
        for thread in [first, *threads]:
            thread.join(2)
        self.assertEqual(order, ["donor", "remote-a", "remote-b"])


class CallAttributionTests(unittest.TestCase):
    def test_concurrent_groups_with_equal_selection_numbers_are_attributed_separately(self):
        from api_pipeline.multi_region_helper import call_stage_prefix
        from api_pipeline.multi_rollout import _retrieval_call_counts

        first = Path("/run/regions/question-0001/selection-3")
        second = Path("/run/regions/question-0002/selection-3")
        self.assertEqual(call_stage_prefix(first), "question-0001-selection-3-")
        records = [
            {
                "stage": call_stage_prefix(folder) + "select-remote",
                "backend": "local_vllm",
                "attempt": 1,
                "status": "ok",
            }
            for folder in (first, second, second)
        ]
        retrieval = {
            "region_folder": str(first),
            "selections": {"remote": {}},
            "semantic_reviews": {},
            "final_crop_audit": {},
        }
        counts = _retrieval_call_counts(records, retrieval)
        self.assertEqual(counts["retrieval_calls"], 1)
        self.assertEqual(counts["retrieval_call_records"], 1)


if __name__ == "__main__":
    unittest.main()
