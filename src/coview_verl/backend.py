"""Use verl's resident actor and vLLM engine, with independent CoView turns.

No model, optimizer, inference engine, or weight transfer is constructed here.
Mode changes delegate to ActorRolloutRefWorker. Only one engine occupies the
GPU at a time; fixed-answer scoring uses the same resident actor weights.
"""

from collections import OrderedDict
import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
import importlib.metadata
import math
import logging
import time

import torch

from collab_vlm.research_plan.inference import HFBackend
from collab_vlm.research_plan.agent_loop import Generation
from collab_vlm.decoding import generation_eos_ids


_IN_SCORING = ContextVar("coview_in_scoring_session", default=False)


class CoViewBackend(HFBackend):
    def __init__(self, worker, processor, seed):
        # HFBackend.__init__ freezes every parameter. Do NOT call it on a
        # framework-owned training model: preserve verl's trainability map.
        self.worker = worker
        self.model = worker.actor_module_fsdp
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model._coview_constraint_tokenizer = self.tokenizer
        self.actor_version = 0
        self.checkpoint_path = "verl-resident-actor"
        self.frozen_context = None
        self.requested_backend = self.actual_backend = "vllm"
        self.fallback_reason = None
        self.device = torch.device("cpu")
        self._cache = OrderedDict()
        self.cache_capacity = 16
        self.seed = seed
        self.serial = 0
        self.mode = "trainer"
        self._scoring_session_active = False
        self._pending = []
        self._flush_task = None
        self._lock_loop = None
        self._lock = None
        self._engine_checked = False
        self._rollout_actor_version = None
        self._active_lora_id = None
        from api_pipeline.processor_profile import small_policy_image_kwargs

        image_processor = self.processor.image_processor
        configured_pixels = worker.method.get("vllm", {}).get("image_max_pixels")
        if configured_pixels is None:
            raise ValueError("CoView must declare its shared small-policy image cap")
        # Validate the already-loaded HF processor instead of changing it here.
        # The same explicit bounds are passed to every vLLM multimodal request.
        self.image_kwargs = small_policy_image_kwargs(
            {
                "use_fast": False,
                "min_pixels": image_processor.min_pixels,
                "max_pixels": image_processor.max_pixels,
                "size": dict(image_processor.size),
            },
            max_pixels=configured_pixels,
        )
        if "Fast" in type(image_processor).__name__:
            raise ValueError("CoView requires its audited slow image processor on both paths")
        self.eos_ids = tuple(int(x) for x in generation_eos_ids(self.model, self.tokenizer))
        if not self.eos_ids or any(x < 0 for x in self.eos_ids):
            raise ValueError("the actor must expose its actual generation stop token IDs")

    def _check_engine(self):
        """Check runtime facts before claiming processed behavior probabilities."""
        engine = self.worker.rollout.inference_engine
        if not self._engine_checked:
            installed = importlib.metadata.version("vllm")
            if installed.split("+", 1)[0] != "0.11.0":
                raise RuntimeError("the CoView rollout/replay adapter is pinned to vLLM 0.11.0")
            declared = getattr(engine.llm_engine.model_config, "logprobs_mode", None)
            if declared != "processed_logprobs":
                raise RuntimeError("actual vLLM engine must use logprobs_mode=processed_logprobs")
            actual_tokenizer = engine.get_tokenizer()
            if (
                actual_tokenizer.get_vocab() != self.tokenizer.get_vocab()
                or actual_tokenizer.all_special_ids != self.tokenizer.all_special_ids
            ):
                raise RuntimeError(
                    "vLLM and replay tokenizers have different vocabulary or special IDs"
                )
            self.engine_evidence = {
                "vllm_version": installed,
                "logprobs_mode": declared,
                "tokenizer_vocabulary_and_special_tokens_equal": True,
                "eos_token_ids": list(self.eos_ids),
                "image_processor_kwargs": dict(self.image_kwargs),
            }
            # vLLM INFO logging is off inside the Ray worker; record capacity here.
            config = engine.llm_engine.vllm_config
            blocks = config.cache_config.num_gpu_blocks
            self.engine_evidence["engine_capacity"] = {
                "kv_cache_blocks": blocks,
                "kv_block_size": config.cache_config.block_size,
                "kv_cache_tokens": None
                if blocks is None
                else blocks * config.cache_config.block_size,
                "enable_prefix_caching": config.cache_config.enable_prefix_caching,
                "max_num_seqs": config.scheduler_config.max_num_seqs,
                "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
                "enforce_eager": config.model_config.enforce_eager,
            }
            root = getattr(self.worker, "root", None)
            if root is not None:
                from coview_verl.worker import _receipt

                _receipt(
                    root / "framework.jsonl",
                    {"event": "rollout_engine_capacity", **self.engine_evidence["engine_capacity"]},
                )
            self._engine_checked = True
        return engine

    async def enter_rollout(self):
        if self.mode != "rollout":
            await self.worker.rollout_mode()
            self.mode = "rollout"
            engine = self._check_engine()
            active = list(engine.llm_engine.list_loras())
            if len(active) != 1:
                raise RuntimeError(
                    "official verl sync must register exactly one current LoRA adapter; "
                    "use safetensors base loading so the first sync includes the adapter"
                )
            self._active_lora_id = int(active[0])
            self._rollout_actor_version = self.actor_version
        if self._rollout_actor_version != self.actor_version:
            raise RuntimeError("the actor changed without a subsequent official vLLM weight sync")
        self.device = torch.device("cpu")

    async def enter_scoring(self):
        from verl.utils.fsdp_utils import load_fsdp_model_to_gpu

        if self.mode == "rollout":
            await self.worker.trainer_mode()
            self.mode = "trainer"
        if self.worker._is_offload_param:
            load_fsdp_model_to_gpu(self.model)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.model.eval()

    async def finish(self):
        from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

        if self.mode == "rollout":
            await self.worker.trainer_mode()
            self.mode = "trainer"
        if self.worker._is_offload_param:
            offload_fsdp_model_to_cpu(self.model)
        self.device = torch.device("cpu")
        torch.cuda.empty_cache()

    def _engine_lock(self):
        loop = asyncio.get_running_loop()
        if getattr(self, "_lock_loop", None) is not loop:
            self._lock_loop, self._lock = loop, asyncio.Lock()
        return self._lock

    async def generate(self, request_id, prompt, sampling):
        """Submit one request to the continuously batched vLLM engine."""
        future = asyncio.get_running_loop().create_future()
        if not hasattr(self, "_pending"):
            self._pending, self._flush_task = [], None
        self._pending.append(((request_id, prompt, sampling), future))
        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._drive())
        return await future

    def _request(self, request_id, prompt, sampling):
        """Build one engine request; the seed follows submission order as before."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
        from api_pipeline.action_constraints import validate_constraint
        from api_pipeline.processor_profile import small_policy_image_kwargs

        if sampling["top_p"] != 1 or sampling["top_k"] != 0:
            raise ValueError("v012 preserves the audited full-support sampler")
        self.serial += 1
        seed = (int(self.seed) + self.serial) % (2**31)
        constraint = sampling.get("constraint")
        structured = (
            StructuredOutputsParams(grammar=validate_constraint(constraint)["grammar"])
            if constraint is not None
            else None
        )
        payload = {
            "prompt": prompt.prompt_text,
            "mm_processor_kwargs": small_policy_image_kwargs(
                dict(prompt.mm_processor_kwargs), max_pixels=self.image_kwargs["max_pixels"]
            ),
        }
        if prompt.images:
            # No per-request UUID: vLLM content-hashes pixels + processor kwargs,
            # so the eight identical sibling planner images share the processor,
            # encoder and prefix caches. verl resets the prefix cache before
            # every sleep, i.e. before any actor update can change the weights.
            payload["multi_modal_data"] = {"image": list(prompt.images)}
        params = SamplingParams(
            n=1,
            temperature=float(sampling["temperature"]),
            top_p=1.0,
            top_k=-1,
            max_tokens=int(sampling["max_tokens"]),
            seed=seed,
            logprobs=0,
            detokenize=True,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
            ignore_eos=False,
            stop_token_ids=list(self.eos_ids),
            include_stop_str_in_output=True,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
            structured_outputs=structured,
        )
        # Same output mode LLM.generate sets: only the finished request is returned.
        params.output_kind = RequestOutputKind.FINAL_ONLY
        return f"verl-v{self.actor_version}-{self.serial}", payload, params, seed

    async def _drive(self):
        """Feed the resident engine one step at a time.

        LLM.generate() blocks the event loop until its whole batch finishes, so
        a stage (planner, answer, counterfactual) could only join at batch
        boundaries. Here requests join between engine steps, exactly as
        LLM._run_engine adds and steps them, so all concurrent trajectories
        share one continuously batched engine.
        """
        inflight = {}
        engine = None
        try:
            from vllm.lora.request import LoRARequest

            await asyncio.sleep(0)  # siblings reaching generate() together join the first step
            async with self._engine_lock():
                await self.enter_rollout()
                engine = self._check_engine()
                active = list(engine.llm_engine.list_loras())
                if active != [self._active_lora_id]:
                    raise RuntimeError(
                        "registered LoRA route changed after official actor synchronization"
                    )
                # Match the native route used by verl 0.6.1's TensorLoRARequest. The
                # registered in-memory tensors are addressed by this ID; no adapter
                # directory is loaded by this request.
                route = LoRARequest(
                    str(self._active_lora_id), self._active_lora_id, "/simon-stub-path"
                )
                while True:
                    pending, self._pending = self._pending, []
                    for (request_id, prompt, sampling), future in pending:
                        if future.cancelled():
                            continue
                        try:
                            engine_id, payload, params, seed = self._request(
                                request_id, prompt, sampling
                            )
                            engine.llm_engine.add_request(
                                engine_id, payload, params, lora_request=route
                            )
                        except BaseException as error:
                            future.set_exception(error)
                            continue
                        inflight[engine_id] = (prompt, sampling, seed, future, time.perf_counter())
                    if not inflight:
                        break
                    for result in engine.llm_engine.step():
                        if not result.finished or result.request_id not in inflight:
                            continue
                        prompt, sampling, seed, future, started = inflight.pop(result.request_id)
                        if future.done():
                            continue
                        try:
                            future.set_result(
                                self._checked(
                                    result,
                                    prompt,
                                    sampling,
                                    seed,
                                    time.perf_counter() - started,
                                    route,
                                    result.request_id,
                                )
                            )
                        except BaseException as error:
                            future.set_exception(error)
                    await asyncio.sleep(0)
        except BaseException as error:
            for *_, future, _ in inflight.values():
                if not future.done():
                    future.set_exception(error)
            pending, self._pending = self._pending, []
            for _, future in pending:
                if not future.done():
                    future.set_exception(error)
            if engine is not None and inflight:
                try:
                    engine.llm_engine.abort_request(list(inflight))
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Could not abort engine requests after generation failed", exc_info=True
                    )
            if not isinstance(error, Exception):
                raise
        finally:
            self._flush_task = None
            if self._pending:
                self._flush_task = asyncio.create_task(self._drive())
            elif getattr(self, "_score_gate", None) is not None:
                self._maybe_start_scoring_round(self._score_gate)

    def _checked(self, result, prompt, sampling, seed, elapsed, route, batch_id):
        if tuple(result.prompt_token_ids or ()) != tuple(prompt.token_ids):
            raise RuntimeError("vLLM and CoView processor prompt IDs differ")
        if not result.finished or len(result.outputs) != 1:
            raise RuntimeError("incomplete vLLM generation")
        output = result.outputs[0]
        ids = tuple(output.token_ids)
        if output.logprobs is None or len(ids) != len(output.logprobs):
            raise RuntimeError("vLLM did not return actual behavior log probabilities")
        lps = tuple(float(row[token].logprob) for token, row in zip(ids, output.logprobs))
        if any(not math.isfinite(x) or x > 0 for x in lps):
            raise RuntimeError("invalid sampled-token probability")
        return Generation(
            ids,
            lps,
            self.actor_version,
            raw_text=output.text,
            finish_reason=output.finish_reason,
            stop_reason=output.stop_reason,
            sampling={**sampling, "seed": seed},
            elapsed_seconds=elapsed,
            backend="vllm",
            backend_version=self.engine_evidence["vllm_version"],
            logprob_convention="processed_sampling"
            if sampling["temperature"] > 0
            else "model_distribution_greedy_diagnostic",
            adapter_route=route.lora_name,
            prompt_token_ids=tuple(result.prompt_token_ids),
            generation_batch_id=batch_id,
        )

    async def tagged_answer_option_scores(self, *args, **kwargs):
        if not _IN_SCORING.get():
            async with self.scoring_session():
                return await self.tagged_answer_option_scores(*args, **kwargs)
        # Match the official actor's mixed-precision forward context. FSDP
        # casts LoRA weights to BF16 while PEFT may promote its input to FP32;
        # autocast is therefore required even in this read-only scoring path.
        # The inherited scorer explicitly converts logits to FP32 before its
        # grammar mask, log_softmax and candidate likelihood calculation.
        with torch.autocast(
            device_type=self.worker.actor.device_name, dtype=self.worker.actor.param_dtype
        ):
            return await super().tagged_answer_option_scores(*args, **kwargs)

    # Queued scorers worth one extra mid-batch engine round trip: a round costs
    # a vLLM sleep + full base-weight resync (~15 s) and hides ~5.6 s per scorer.
    SCORING_ROUND_MIN = 8

    def begin_rollout_batch(self, trajectories):
        """Group this batch's frozen-policy scores into few engine switches.

        Scores never feed a generation (see multi_rollout), so when they are
        read changes no value. A round opens when every unfinished trajectory
        is waiting to score, or when enough are waiting while the engine is
        idle (e.g. the policy waits on the selector); generation requests that
        arrive during a round wait for it on the engine lock.
        """
        self._score_gate = {
            "live": int(trajectories),
            "queue": [],
            "round": None,
            "rounds": 0,
            "lock": asyncio.Lock(),
        }
        # HF render cache: every live trajectory keeps up to five renders
        # (planner, original answer, three controls) until its scores are
        # read. A 16-entry FIFO only fit 8 concurrent rows.
        self.cache_capacity = max(16, 5 * int(trajectories))
        self._shared_renders = OrderedDict()

    # The eight siblings of a group render byte-identical planner messages back to
    # back; a few recent entries catch them without holding the batch's renders.
    SHARED_RENDERS = 8

    async def render(self, messages):
        """Process each distinct (chat text, image pixels) once per rollout batch.

        The HF processor is a deterministic function of exactly this key, so a
        hit returns the same token IDs and processed tensors it would compute.
        Every caller still gets its own Rendered object and render-cache entry.
        """
        shared = getattr(self, "_shared_renders", None)
        if shared is None:
            return await super().render(messages)
        import hashlib
        import numpy as np

        images = [
            part["image"]
            for message in messages
            if isinstance(message["content"], (list, tuple))
            for part in message["content"]
            if part.get("type") == "image"
        ]
        text = self.processor.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        digests = []
        for image in images:
            pixels = np.ascontiguousarray(np.asarray(image))
            digests.append(
                (
                    type(image).__name__,
                    getattr(image, "mode", None),
                    pixels.shape,
                    pixels.dtype.str,
                    hashlib.blake2b(pixels.tobytes(), digest_size=16).hexdigest(),
                )
            )
        key = (text, tuple(digests))
        hit = shared.get(key)
        if hit is None:
            rendered = await super().render(messages)
            shared[key] = (rendered, self._cache[id(rendered)][1])
            while len(shared) > self.SHARED_RENDERS:
                shared.popitem(last=False)
            return rendered
        from collab_vlm.research_plan.agent_loop import Rendered

        source, inputs = hit
        rendered = Rendered(
            source.token_ids, source.images, dict(source.mm_processor_kwargs), source.prompt_text
        )
        self._cache[id(rendered)] = (rendered, inputs)
        while len(self._cache) > self.cache_capacity:
            self._cache.popitem(last=False)
        return rendered

    def end_trajectory(self):
        gate = getattr(self, "_score_gate", None)
        if gate is not None:
            gate["live"] -= 1
            self._maybe_start_scoring_round(gate)

    def end_rollout_batch(self):
        gate, self._score_gate = getattr(self, "_score_gate", None), None
        self.last_scoring_rounds = None if gate is None else gate["rounds"]
        self._shared_renders = None
        self._cache.clear()
        self.cache_capacity = 16

    def release_render(self, prompt):
        """Drop a render whose processed inputs were already retained."""
        entry = self._cache.get(id(prompt))
        if entry is not None and entry[0] is prompt:
            del self._cache[id(prompt)]

    def _generation_idle(self):
        return not getattr(self, "_pending", None) and getattr(self, "_flush_task", None) is None

    def _maybe_start_scoring_round(self, gate):
        if gate["round"] is not None or not gate["queue"]:
            return
        waiting = len(gate["queue"])
        if waiting >= gate["live"] or (
            waiting >= self.SCORING_ROUND_MIN and self._generation_idle()
        ):
            gate["round"] = asyncio.get_running_loop().create_task(self._scoring_round(gate))

    async def _scoring_round(self, gate):
        members = []
        try:
            async with self._engine_lock():
                members, gate["queue"] = [t for t in gate["queue"] if not t.done()], []
                if not members:
                    return
                state = {"count": len(members), "done": asyncio.Event()}
                try:
                    await self.enter_scoring()
                except BaseException as error:
                    for ticket in members:
                        ticket.set_exception(error)
                    raise
                gate["rounds"] += 1
                self._scoring_session_active = True
                for ticket in members:
                    ticket.set_result(state)
                try:
                    await state["done"].wait()
                finally:
                    self._scoring_session_active = False
                    self._release_scoring_views()
        finally:
            gate["round"] = None
            self._maybe_start_scoring_round(gate)

    @asynccontextmanager
    async def _batch_scoring_session(self, gate):
        ticket = asyncio.get_running_loop().create_future()
        gate["queue"].append(ticket)
        self._maybe_start_scoring_round(gate)
        try:
            state = await ticket
        except BaseException:
            if ticket in gate["queue"]:
                gate["queue"].remove(ticket)
            raise
        try:
            async with gate["lock"]:
                token = _IN_SCORING.set(True)
                try:
                    yield
                finally:
                    _IN_SCORING.reset(token)
        finally:
            state["count"] -= 1
            if state["count"] == 0:
                state["done"].set()

    @asynccontextmanager
    async def scoring_session(self):
        """Keep the unchanged actor resident for a sequence of frozen scores."""
        if _IN_SCORING.get():
            yield
            return
        gate = getattr(self, "_score_gate", None)
        if gate is not None:
            async with self._batch_scoring_session(gate):
                yield
            return
        async with self._engine_lock():
            await self.enter_scoring()
            self._scoring_session_active = True
            token = _IN_SCORING.set(True)
            try:
                yield
            finally:
                _IN_SCORING.reset(token)
                self._scoring_session_active = False
                self._release_scoring_views()

    def _release_scoring_views(self):
        # FSDP's inference forward retains original-parameter Tensor views for
        # a backward that will never occur. Ordinary parameter offload does not
        # release those references; clear only this completed no-grad read before
        # the next vLLM wake-up, using the guarded, version-specific adapter.
        from coview_verl.runtime import release_completed_inference_views
        from api_pipeline.debug import emit

        with torch.inference_mode():
            released = release_completed_inference_views(self.model)
        self.device = torch.device("cpu")
        emit("debug_scoring_inference_offload", output=released)
