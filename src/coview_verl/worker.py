"""Method-specific rollout and forward adapter around upstream verl workers.

The official worker owns model construction, FSDP, optimizer steps, checkpoint
save/load, CPU offload, vLLM construction and weight synchronization.
"""

import asyncio
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.single_controller.base.decorator import (
    register,
    make_nd_compute_dataproto_dispatch_fn,
    Dispatch,
)
from verl.workers.fsdp_workers import ActorRolloutRefWorker


def _objects(rows):
    result = np.empty(len(rows), dtype=object)
    result[:] = rows
    return result


def _receipt(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"at": datetime.now(timezone(timedelta(hours=8))).isoformat(), **value}
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


# pi_old is read from the single update's own forward, as upstream on-policy PPO
# does (dp_actor: old_log_prob = log_prob.detach()). With one optimizer step per
# batch the parameters of that forward ARE theta_old; IS weights use verl's function.
# Only a zero-variance batch, which runs no update forward, reads pi_old officially.
_SPAN_KEYS = ("contract_tokens", "tool_tokens", "answer_tokens")


class _FusedAnchor:
    """Collect pi_old per update micro-batch, before that micro-batch's backward.

    The hook replaces the driver's NaN placeholders in the micro-batch
    dict that DataParallelPPOActor.update_policy reads after the forward (because
    use_rollout_log_probs=True it reads model_inputs['old_log_probs'] there), so
    the loss sees ratio exp(log_prob - log_prob.detach()) and verl's own sequence IS
    weight. All safety checks of the former pre-update audit run here, before any
    gradient of the offending row exists.
    """

    def __init__(self, trajectory_ids, rollout_correction):
        self.ids = [str(x) for x in trajectory_ids]
        self.position = {tid: i for i, tid in enumerate(self.ids)}
        if len(self.position) != len(self.ids):
            raise RuntimeError("fused anchor requires unique trajectory IDs")
        self.correction = dict(rollout_correction)
        self.old, self.entropy, self.weights, self.delta = {}, {}, {}, {}

    def __call__(self, micro_batch, log_probs, entropys):
        from verl.trainer.ppo.rollout_corr_helper import (
            compute_rollout_correction_and_rejection_mask,
        )
        from coview_verl.actor import validate_trajectory_packet

        packets = micro_batch["multi_modal_inputs"]
        fresh = log_probs.detach()
        mask_cpu = micro_batch["response_mask"].cpu()
        rollout_cpu = micro_batch["rollout_log_probs"].cpu()
        fresh_cpu = fresh.float().cpu()
        rows = []
        for r, packet in enumerate(packets):
            tid = str(validate_trajectory_packet(packet).extra["rollout_id"])
            if tid not in self.position or tid in self.old:
                raise RuntimeError("fused anchor saw an unknown or repeated trajectory row")
            rows.append(tid)
        # The trainer's exact function and options, per row ([1, W] on CPU, like the
        # driver's [N, W] CPU batch); sequence IS is a per-row quantity.
        proto, kept_mask, _ = compute_rollout_correction_and_rejection_mask(
            old_log_prob=fresh_cpu,
            rollout_log_prob=rollout_cpu,
            response_mask=mask_cpu,
            **{
                k: self.correction.get(k)
                for k in (
                    "rollout_is",
                    "rollout_is_threshold",
                    "rollout_rs",
                    "rollout_rs_threshold",
                    "rollout_rs_threshold_lower",
                    "rollout_token_veto_threshold",
                    "rollout_is_batch_normalize",
                )
            },
        )
        if proto is None or not torch.equal(kept_mask, mask_cpu):
            raise RuntimeError("fused anchor requires rejection-free sequence/token IS weights")
        weights = proto.batch["rollout_is_weights"]
        delta = ((fresh_cpu.double() - rollout_cpu.double()) * mask_cpu).sum(-1)
        if not torch.isfinite(delta).all() or (delta.abs() >= 20).any():
            raise RuntimeError(
                "trajectory IS exceeds upstream numeric safety range; no hidden clipping permitted"
            )
        expected = delta.exp().unsqueeze(-1).expand_as(weights)
        if not torch.allclose(
            weights.double()[mask_cpu.bool()], expected[mask_cpu.bool()], rtol=2e-4, atol=1e-6
        ):
            raise RuntimeError(
                "official importance weights disagree with unclipped trajectory correction"
            )
        micro_batch["old_log_probs"] = fresh
        micro_batch["rollout_is_weights"] = weights.to(fresh.device)
        entropy_cpu = entropys.detach().float().cpu()
        for r, tid in enumerate(rows):
            self.old[tid], self.entropy[tid] = fresh_cpu[r], entropy_cpu[r]
            self.weights[tid], self.delta[tid] = weights[r], float(delta[r])

    def complete(self):
        if set(self.old) != set(self.ids):
            raise RuntimeError("fused anchor did not observe every update row exactly once")
        return (
            torch.stack([self.old[t] for t in self.ids]),
            torch.stack([self.entropy[t] for t in self.ids]),
            torch.stack([self.weights[t] for t in self.ids]),
            [self.delta[t] for t in self.ids],
        )


def _tensor_digest(items):
    """sha256 over (name, dtype, shape, raw bytes) of each tensor, in the given order."""
    digest = hashlib.sha256()
    for name, value in items:
        tensor = value.detach().cpu().contiguous().reshape(-1)
        digest.update(f"{name}|{tensor.dtype}|{tuple(value.shape)}|".encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _rng_digest(rng):
    """Per-generator hash of verl's checkpoint RNG payload (cpu, cuda, numpy, random)."""
    result = {}
    for key in sorted(rng):
        value = rng[key]
        if torch.is_tensor(value):
            blob = value.cpu().numpy().tobytes()
        elif key == "numpy":
            name, keys, position, has_gauss, cached = value
            blob = (
                repr((name, int(position), int(has_gauss), float(cached))).encode()
                + np.asarray(keys).tobytes()
            )
        else:
            blob = repr(value).encode()
        result[key] = hashlib.sha256(blob).hexdigest()
    return result


def _live_rng():
    """The same generators verl's checkpoint manager saves and restores."""
    import random

    state = {
        "cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _saved_restart_state(checkpoint):
    """The restart fingerprint the saving process recorded for this checkpoint, if any."""
    checkpoint = Path(checkpoint).resolve()
    ledger = checkpoint.parents[2] / "framework.jsonl"
    found = None
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            row = json.loads(line) if line.strip() else {}
            if (
                row.get("event") == "official_checkpoint_saved"
                and "restart_state" in row
                and Path(row.get("path", "")).resolve() == checkpoint
            ):
                found = row["restart_state"]
    return found


def _anchor_metrics(old, entropys, data, loss_agg_mode, correction):
    """The driver metrics that the deferred anchor would have produced, same functions."""
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask
    from verl.utils.debug.metrics import calculate_debug_metrics

    mask = data.batch["response_mask"].cpu()
    rollout = data.batch["rollout_log_probs"].cpu()
    metrics = {
        "actor/entropy": agg_loss(
            loss_mat=entropys, loss_mask=mask, loss_agg_mode=loss_agg_mode
        ).item()
    }
    metrics.update(
        calculate_debug_metrics(
            DataProto.from_dict(
                tensors={
                    "old_log_probs": old,
                    "rollout_log_probs": rollout,
                    "response_mask": mask,
                    "responses": data.batch["responses"].cpu(),
                }
            )
        )
    )
    _, _, corr = compute_rollout_correction_and_rejection_mask(
        old_log_prob=old,
        rollout_log_prob=rollout,
        response_mask=mask,
        **{
            k: correction.get(k)
            for k in (
                "rollout_is",
                "rollout_is_threshold",
                "rollout_rs",
                "rollout_rs_threshold",
                "rollout_rs_threshold_lower",
                "rollout_token_veto_threshold",
                "rollout_is_batch_normalize",
            )
        },
    )
    metrics.update(corr)
    return metrics


class CoViewWorker(ActorRolloutRefWorker):
    async def rollout_mode(self):
        from coview_verl.runtime import cpu_no_shard_lora_collection_scope

        with cpu_no_shard_lora_collection_scope(self.actor_module_fsdp) as collection_runtime:
            await super().rollout_mode()
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "official_rollout_weight_sync",
                "optimizer_steps": self._optimizer_steps(),
                "sleep_level": self.rollout.sleep_level,
                "collection_runtime": collection_runtime,
            },
        )

    def _build_rollout(self, *args, **kwargs):
        result = super()._build_rollout(*args, **kwargs)
        return result

    async def trainer_mode(self):
        result = await super().trainer_mode()
        return result

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from coview_verl.actor import CoViewDataParallelPPOActor
        from api_pipeline.qwen_runtime import QwenProcessor
        from coview_verl.config import build_rollout_limits
        from api_pipeline.selector import EvidenceClient
        from collab_vlm.research_plan.data import load_episodes
        from coview_verl.backend import CoViewBackend

        # Resolve the method and validate the CPU-only rollout contract before
        # allocating policy/vLLM models. The legacy launcher namespace assumes
        # a different GPU topology and requires unrelated local-72B settings.
        self.method = json.loads(Path(self.config.coview.config_path).read_text())
        self.root = Path(self.config.coview.output_root)
        self._saved_batch = None
        self._saved_batch_consumed = False
        self._restored_checkpoint = None
        # Training packets (processed pixels, ~20 MB each) stay in this process
        # between rollout and update; the driver only receives span metadata.
        self._packet_store = {}
        if self.config.coview.get("saved_complete_batch") is not None:
            from coview_verl.saved_batch import prepare_saved_batch

            option = OmegaConf.to_container(self.config.coview.saved_complete_batch, resolve=True)
            self._saved_batch = prepare_saved_batch(option, self.method, self.root)
        self.limits = build_rollout_limits(self.method)
        self.episodes = load_episodes(self.method["episodes"])
        self.episode_by_id = {x.episode_id: x for x in self.episodes}
        # Constructor validates the canonical budget ledgers without sending
        # HTTP requests. Authorization mismatches must fail before GPU setup.
        # Every restored worker has its own immutable receipt namespace. The
        # shared campaign/task ledgers continue unchanged across restarts.
        selector_root = (
            self.root / "selector-api" / "workers" / f"worker-{os.getpid()}-{time.time_ns()}"
        )
        selector_config = dict(self.method["selector_api"])
        selector_config["backend"] = self.method.get("selector_backend")
        self.client = EvidenceClient(selector_config, selector_root)
        for attr, key in (
            ("semantic_quality_gate", "reject_contradictions"),
            ("geometry_profile", "geometry_profile"),
            ("region_max_attempts", "max_attempts"),
            ("local_evidence_mode", "local_evidence_mode"),
        ):
            setattr(self.client, attr, self.method["retrieval"][key])
        self.client.multi_region_options = {
            key: self.method["retrieval"][key] for key in ("image_binding", "final_crop_audit")
        }
        self.client.enforce_note_word_limit = False

        from coview_verl.runtime import (
            actor_attention_implementations,
            install_processor_profile,
            native_qwen_forward_scope,
        )

        runtime_compatibility = install_processor_profile()
        with native_qwen_forward_scope(self.config) as native_forward:
            super().init_model()
        self.actor = CoViewDataParallelPPOActor(
            self.actor.config, self.actor_module_fsdp, self.actor_optimizer
        )
        self.backend = CoViewBackend(self, QwenProcessor(self.processor), self.method["seed"])
        self.backend.actor_version = self._optimizer_steps()
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "worker_initialized",
                "pid": os.getpid(),
                "worker_class": type(self).__name__,
                "actor_class": type(self.actor).__name__,
                "official_release": "v0.6.1",
                "runtime_compatibility": runtime_compatibility,
                "model_forward": native_forward,
                "actor_attention": actor_attention_implementations(self.actor_module_fsdp),
                "actual_optimizer_steps": self._optimizer_steps(),
                "initialized_from_base_before_restore": True,
            },
        )

    def _restart_state(self):
        """Fingerprints of everything a resume must restore exactly."""
        optimizer = self.actor_optimizer.state_dict()
        tensors = [
            (f"{index}/{key}", value)
            for index in sorted(optimizer["state"])
            for key, value in sorted(optimizer["state"][index].items())
            if torch.is_tensor(value)
        ]
        groups = [
            {k: v for k, v in group.items() if k != "params"} for group in optimizer["param_groups"]
        ]
        scheduler = (
            self.actor_lr_scheduler.state_dict() if self.actor_lr_scheduler is not None else None
        )
        return {
            "optimizer_steps": self._optimizer_steps(),
            "optimizer_tensors": len(tensors),
            "optimizer_state_sha256": _tensor_digest(tensors),
            "optimizer_groups_sha256": hashlib.sha256(
                json.dumps(groups, sort_keys=True, default=repr).encode()
            ).hexdigest(),
            "lr_scheduler_last_epoch": scheduler.get("last_epoch") if scheduler else None,
            "lr_scheduler_sha256": hashlib.sha256(
                json.dumps(scheduler, sort_keys=True, default=repr).encode()
            ).hexdigest(),
            # Same read as the adapter-export check: offloaded FSDP views are not.
            "lora_parameters_sha256": _tensor_digest(
                sorted(
                    (n.replace("_fsdp_wrapped_module.", ""), p)
                    for n, p in self.actor_module.named_parameters()
                    if "lora_" in n
                )
            ),
            "rng_sha256": _rng_digest(_live_rng()),
        }

    def _optimizer_steps(self):
        values = [
            int(s["step"].item() if torch.is_tensor(s["step"]) else s["step"])
            for s in self.actor_optimizer.state.values()
            if "step" in s
        ]
        if values and len(set(values)) != 1:
            raise RuntimeError("optimizer parameter step counters disagree")
        return max(values, default=0)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout"))
    def generate_sequences(self, prompts):
        return asyncio.get_event_loop().run_until_complete(self._generate_coview(prompts))

    async def _generate_coview(self, prompts):
        from api_pipeline.debug import Trace, tracing, scope
        from api_pipeline.grpo_training import GroupRegionHelper
        from api_pipeline.live_training import gdpo_group_components
        from api_pipeline.multi_rollout import episode_rollout
        from collab_vlm.research_plan.protocol import Episode
        from api_pipeline import sample_log
        from coview_verl.storage import training_attempt_name

        started = time.perf_counter()
        step = int(prompts.meta_info.get("global_steps", 0))
        validate = bool(prompts.meta_info.get("validate", False))
        # Validation passes inside a training run get their own prefix, so neither
        # they nor the step-indexed training attempts can be mistaken for the other.
        name = training_attempt_name(
            step, prompts.meta_info.get("coview_attempt_ns", time.time_ns())
        )
        attempt = self.root / "rollouts" / ("validation-" + name if validate else name)
        attempt.mkdir(parents=True)
        sample_log.install(attempt / "samples", run_id=f"verl-{step}")
        items, groups = [], {}
        rollout_error = None
        self.backend.actor_version = self._optimizer_steps()
        self.backend.serial = step * 100000
        if not validate:
            # The previous step's update has consumed its packets.
            self._packet_store.clear()
        reuse_receipt = None
        try:
            if self._saved_batch is not None and step == 1 and not validate:
                items, groups, reuse = await self._reuse_initial_batch(prompts)
                reuse_receipt = attempt / "saved-complete-batch-reuse.json"
                reuse_receipt.write_text(json.dumps(reuse, indent=2, allow_nan=False) + "\n")
                for i, item in enumerate(items):
                    torch.save(item, attempt / f"trajectory-{i:03d}.pt")
                    _receipt(
                        attempt / "trajectories.jsonl",
                        {
                            "row": i,
                            "uid": str(prompts.non_tensor_batch["uid"][i]),
                            "episode_id": item.episode_id,
                            "actor_version": item.actor_version,
                            "response_ids": item.response_ids,
                            "action_mask": item.mask,
                            "behavior_logprobs": item.old_logprobs,
                            "reward": item.reward,
                            "extra": item.extra,
                        },
                    )
            else:
                with tracing(
                    Trace(attempt, execution_mode="official_verl_coview", capture_tensors=False)
                ):
                    order = []
                    for i in range(len(prompts)):
                        uid = str(prompts.non_tensor_batch["uid"][i]) if not validate else str(i)
                        if uid not in groups:
                            groups[uid] = []
                            order.append(uid)
                        groups[uid].append(i)

                    async def one(i, uid, helper):
                        episode = Episode.from_dict(
                            dict(prompts.non_tensor_batch["coview_episode_dict"][i])
                        )
                        try:
                            with scope(
                                stage="rollout",
                                group_id=uid,
                                rollout_id=f"{attempt.name}/row{i}",
                                actor_version=self.backend.actor_version,
                            ):
                                return await episode_rollout(
                                    self.backend,
                                    helper,
                                    episode,
                                    self.limits,
                                    greedy=validate,
                                    accuracy_only=validate,
                                )
                        finally:
                            self.backend.end_trajectory()

                    async def run_group(number, uid):
                        # Groups share no retrieval state (exact-request reuse is
                        # per group; cross-case donors come from the fixed corpus),
                        # so each keeps its own helper and question folder.
                        helper = GroupRegionHelper(self.client, self.episodes, attempt / "regions")
                        helper.begin_group(f"question-{number:04d}")
                        rows = groups[uid]
                        return rows, await asyncio.gather(
                            *(one(i, uid, helper) for i in rows), return_exceptions=True
                        )

                    # All groups run concurrently: policy generation, selector
                    # calls and frozen scoring overlap instead of serializing
                    # 16 group critical paths. Frozen-policy scores are deferred
                    # until the batch's last generation (see begin_rollout_batch).
                    self.backend.begin_rollout_batch(len(prompts))
                    try:
                        outcomes = await asyncio.gather(
                            *(run_group(number, uid) for number, uid in enumerate(order)),
                            return_exceptions=True,
                        )
                    finally:
                        self.backend.end_rollout_batch()
                    by_row = {}
                    for outcome in outcomes:
                        if isinstance(outcome, BaseException):
                            raise outcome
                    for rows, results in outcomes:
                        for result in results:
                            if isinstance(result, BaseException):
                                raise result
                        for i, item in zip(rows, results):
                            if not validate and (
                                item.reward is None or item.extra.get("training_eligible") is False
                            ):
                                raise RuntimeError(
                                    "unmeasured CoView trajectory: batch cannot update"
                                )
                            by_row[i] = item
                    row_uid = {i: uid for uid, rows in groups.items() for i in rows}
                    for i in range(len(prompts)):
                        item, uid = by_row[i], row_uid[i]
                        items.append(item)
                        # Gate receipts retain exact CPU tensors for independent replay.
                        if step <= 2:
                            torch.save(item, attempt / f"trajectory-{i:03d}.pt")
                        _receipt(
                            attempt / "trajectories.jsonl",
                            {
                                "row": i,
                                "uid": uid,
                                "episode_id": item.episode_id,
                                "actor_version": item.actor_version,
                                "response_ids": item.response_ids,
                                "action_mask": item.mask,
                                "behavior_logprobs": item.old_logprobs,
                                "reward": item.reward,
                                "extra": item.extra,
                            },
                        )
            channels = {}
            if not validate:
                for uid, indices in groups.items():
                    if len(indices) != self.limits.group_size:
                        raise RuntimeError("incomplete same-question rollout group")
                    component = gdpo_group_components(
                        [items[i] for i in indices],
                        variance_floor=1e-4,
                        task_weight=1.0,
                        collaboration_weight=2.0,
                    )
                    for j, i in enumerate(indices):
                        channels[i] = (
                            component["task_channel"][j],
                            component["collaboration_channel"][j],
                            component["collaboration_status"][j],
                        )
            output = self._pack(prompts, items, channels, validate)
            output.meta_info["timing"] = {"coview_rollout": time.perf_counter() - started}
            _receipt(
                self.root / "framework.jsonl",
                {
                    "event": "complete_rollout_batch",
                    "global_step": step,
                    "trajectories": len(items),
                    "questions": len(groups),
                    "actor_version": self.backend.actor_version,
                    "evidence": str(attempt),
                    "generation_mode": "reused_complete_batch" if reuse_receipt else "fresh_vllm",
                    "reuse_receipt": str(reuse_receipt) if reuse_receipt else None,
                    "scoring_rounds": getattr(self.backend, "last_scoring_rounds", None),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            return output
        except BaseException as error:
            rollout_error = error
            from coview_verl.failure import record_worker_failure

            record_worker_failure(
                self.root, self.config.coview.get("driver_pid"), error, step, self.client.root
            )
            _receipt(
                attempt / "failure.jsonl",
                {
                    "error_type": type(error).__name__,
                    "completed_trajectories": len(items),
                    "scheduled_trajectories": len(prompts),
                    "optimizer_steps": self._optimizer_steps(),
                    "batch_updated": False,
                },
            )
            raise
        finally:
            try:
                released = time.perf_counter()
                await self.backend.finish()
                _receipt(
                    self.root / "framework.jsonl",
                    {
                        "event": "rollout_engine_released",
                        "global_step": step,
                        "seconds": time.perf_counter() - released,
                    },
                )
            except BaseException as cleanup_error:
                _receipt(
                    attempt / "cleanup-failure.jsonl",
                    {
                        "error_type": type(cleanup_error).__name__,
                        "primary_error_type": type(rollout_error).__name__
                        if rollout_error
                        else None,
                    },
                )
                if rollout_error is None:
                    raise
            finally:
                self.client.save_usage()

    async def _reuse_initial_batch(self, prompts):
        """Consume the old complete batch once; never repeat generation or API."""
        from coview_verl.saved_batch import prepare_saved_batch, validate_packet, annotate_reuse
        from coview_verl.data import planner_payload
        from collab_vlm.research_plan.protocol import Episode
        from collab_vlm.research_plan.collaboration_labels import (
            episode_needs_collaboration,
            unique_official_partner,
        )

        if (
            self._saved_batch_consumed
            or self._optimizer_steps() != 0
            or int(prompts.meta_info.get("global_steps", 0)) != 1
            or len(prompts) != 8
        ):
            raise RuntimeError("saved batch is limited to one initial actor-zero batch")
        source = prepare_saved_batch(
            {k: self._saved_batch[k] for k in ("source_attempt", "checkpoint")},
            self.method,
            self.root,
        )
        if self._restored_checkpoint != source["checkpoint"]:
            raise RuntimeError("saved batch requires an actual restore of its same checkpoint zero")
        dropout_modules = 0
        for module in self.actor_module.modules():
            if isinstance(module, torch.nn.Dropout):
                dropout_modules += 1
                if float(module.p) != 0:
                    raise RuntimeError("saved batch recovery requires zero training dropout")
            attention_dropout = getattr(module, "attention_dropout", 0)
            if isinstance(attention_dropout, (float, int)) and attention_dropout != 0:
                raise RuntimeError("saved batch recovery requires zero attention dropout")
        items, groups, mappings, prepared = [], {}, [], {}
        for i, row in enumerate(source["rows"]):
            raw = dict(prompts.non_tensor_batch["coview_episode_dict"][i])
            episode = Episode.from_dict(raw)
            item = torch.load(
                Path(source["source_attempt"]) / f"trajectory-{i:03d}.pt",
                map_location="cpu",
                weights_only=False,
            )
            ids = (
                prompts.batch["input_ids"][i][prompts.batch["attention_mask"][i].bool()]
                .cpu()
                .tolist()
            )
            validate_packet(
                item,
                row,
                expected_episode=episode.episode_id,
                official_partner=unique_official_partner(episode),
                prompt_ids=ids,
                seed=source["method_seed"],
            )
            if item.extra.get("target", episode.answer) != episode.answer or bool(
                item.extra["reward"]["needs_collaboration"]
            ) != episode_needs_collaboration(episode):
                raise RuntimeError("saved batch labels differ from the current fixed episode")
            if episode.episode_id not in prepared:
                messages, _, _ = planner_payload(raw)
                prepared[episode.episode_id] = await self.backend.render(messages)
            rendered = prepared[episode.episode_id]
            if list(rendered.token_ids) != item.prompt_ids:
                raise RuntimeError("current planner render differs from saved sampled prompt")
            current_inputs = self.backend._inputs(rendered)
            for name in ("pixel_values", "image_grid_thw"):
                if (
                    name not in item.planner_inputs
                    or name not in current_inputs
                    or not torch.equal(item.planner_inputs[name].cpu(), current_inputs[name].cpu())
                ):
                    raise RuntimeError(
                        "saved planner image tensors differ from current dataset pixels"
                    )
            uid = str(prompts.non_tensor_batch["uid"][i])
            groups.setdefault(uid, []).append(i)
            mappings.append(
                {
                    "row": i,
                    "source_uid": row["uid"],
                    "current_uid": uid,
                    "episode_id": episode.episode_id,
                    "trajectory_id": item.extra["rollout_id"],
                }
            )
            items.append(annotate_reuse(item, source, i))
        if len(groups) != 2 or list(groups.values()) != [list(range(4)), list(range(4, 8))]:
            raise RuntimeError("saved batch no longer matches two ordered current question groups")
        self._saved_batch_consumed = True
        receipt = {
            k: source[k]
            for k in (
                "source_run",
                "source_attempt",
                "checkpoint",
                "complete_receipt",
                "restore_receipt",
            )
        }
        receipt.update(
            schema="coview-complete-unupdated-batch-reuse-v1",
            global_step=1,
            actor_version=0,
            trajectories=8,
            questions=2,
            source_has_optimizer_updates=False,
            actual_restored_checkpoint=self._restored_checkpoint,
            original_packets_unchanged=True,
            prompt_ids_and_planner_pixels_equal=True,
            group_mapping=mappings,
            new_generation_calls=0,
            new_api_calls=0,
            hf_anchor="recomputed_by_official_compute_log_prob",
            training_dropout_zero=True,
            checked_dropout_modules=dropout_modules,
            rng={
                "restored": "official_checkpoint_zero",
                "post_rollout_rng_available": False,
                "post_rollout_rng_restored": False,
                "rng_manually_changed": False,
                "sampling": "original explicit per-stage seed retained; next live batch resets serial from global step",
            },
            cursor="official dataloader consumed the same first two scheduled visits normally",
        )
        return items, groups, receipt

    def _pack(self, prompts, items, channels, validate):
        width = max(len(x.response_ids) for x in items)
        size = len(items)
        pad = self.tokenizer.pad_token_id
        response = torch.full((size, width), pad, dtype=torch.long)
        mask = torch.zeros_like(response)
        behavior = torch.zeros((size, width), dtype=torch.float32)
        response_attention = torch.zeros_like(response)
        for i, item in enumerate(items):
            n = len(item.response_ids)
            response[i, :n] = torch.tensor(item.response_ids)
            mask[i, :n] = torch.tensor(item.mask)
            behavior[i, :n] = torch.tensor(item.old_logprobs)
            response_attention[i, :n] = 1
        prompt_ids = prompts.batch["input_ids"].cpu()
        prompt_attention = prompts.batch["attention_mask"].cpu()
        # These packing positions are for framework lengths and masks only.
        # The custom actor ALWAYS uses each stage's separately retained inputs.
        whole_ids = torch.cat([prompt_ids, response], dim=-1)
        attention = torch.cat([prompt_attention, response_attention], dim=-1)
        positions = (attention.cumsum(-1) - 1).clamp(min=0)
        tensors = {
            "prompts": prompt_ids,
            "responses": response,
            "input_ids": whole_ids,
            "attention_mask": attention,
            "position_ids": positions,
            "response_mask": mask,
            "rollout_log_probs": behavior,
        }
        if validate:
            packets = [{"coview_trajectory": x} for x in items]
        else:
            # Only the driver's advantage bridge reads packets, and only their
            # action span lengths; the full packet is resolved again in this
            # worker by compute_log_prob/update_actor (_resolve_packets).
            packets = []
            for x in items:
                key = f"{self.backend.actor_version}/{x.extra['rollout_id']}"
                if key in self._packet_store:
                    raise RuntimeError("duplicate trajectory packet key in one rollout batch")
                self._packet_store[key] = x
                packets.append(
                    {
                        "coview_trajectory_ref": key,
                        "coview_trajectory": {"extra": {k: x.extra[k] for k in _SPAN_KEYS}},
                    }
                )
        fields = {
            "multi_modal_inputs": _objects(packets),
            "coview_reward": _objects([x.extra["reward"] for x in items]),
            "coview_trajectory_id": _objects([x.extra["rollout_id"] for x in items]),
            "coview_episode_id": _objects([x.episode_id for x in items]),
            "coview_contract_valid": _objects([bool(x.extra["contract_valid"]) for x in items]),
        }
        if validate:
            fields["coview_evaluation"] = _objects(
                [
                    {
                        "execution_mode": "accuracy_only_evaluation",
                        "operational_status": "complete",
                        "contract_valid": bool(x.extra["contract_valid"]),
                        "answer_valid": bool(x.extra.get("answer_valid", False)),
                        "selected_answer": x.extra.get("selected_answer"),
                        "target_answer": self.episode_by_id[x.episode_id].answer
                        if x.episode_id in self.episode_by_id
                        else prompts.non_tensor_batch["coview_episode_dict"][i]["answer"],
                        "answer_correct": bool(
                            x.extra.get("selected_answer")
                            == prompts.non_tensor_batch["coview_episode_dict"][i]["answer"]
                        ),
                    }
                    for i, x in enumerate(items)
                ]
            )
        else:
            for k, name in enumerate(
                (
                    "coview_task_channel",
                    "coview_collaboration_channel",
                    "coview_collaboration_status",
                )
            ):
                fields[name] = _objects([channels[i][k] for i in range(size)])
        return DataProto.from_dict(
            tensors=tensors,
            non_tensors=fields,
            meta_info={
                "temperature": self.limits.temperature,
                "coview_execution_mode": "accuracy_only_evaluation"
                if validate
                else "training_rollout",
            },
        )

    def _precompute_batch_masks(self, data):
        """Fill the grammar-mask cache for every trajectory in parallel, once per batch.

        Replay runs one trajectory per micro-batch, so per-micro-batch precompute
        cannot parallelise; doing it here keeps all CPU cores busy."""
        from coview_verl.actor import _precompute_masks

        packets = data.non_tensor_batch.get("multi_modal_inputs")
        if packets is None or len(packets) == 0:
            return
        started = time.perf_counter()
        temperature = float(data.meta_info.get("temperature", self.limits.temperature))
        _precompute_masks(self.actor_module_fsdp, list(packets), temperature)
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "grammar_masks_precomputed",
                "trajectories": len(packets),
                "seconds": time.perf_counter() - started,
            },
        )

    def _resolve_packets(self, data):
        """Swap the driver's span-only packet stubs for this worker's resident packets."""
        packets = data.non_tensor_batch.get("multi_modal_inputs")
        if packets is None:
            return
        resolved = []
        for packet in packets:
            ref = packet.get("coview_trajectory_ref") if isinstance(packet, dict) else None
            if ref is None:
                resolved.append(packet)
                continue
            item = self._packet_store.get(ref)
            if item is None:
                raise RuntimeError(
                    "resident trajectory packet is missing: a batch must be updated by "
                    "the worker process that generated it, within the same step"
                )
            light = packet["coview_trajectory"]["extra"]
            if any(light[key] != item.extra[key] for key in _SPAN_KEYS):
                raise RuntimeError(
                    "driver packet span metadata differs from the resident trajectory"
                )
            resolved.append({"coview_trajectory": item})
        data.non_tensor_batch["multi_modal_inputs"] = _objects(resolved)

    def _rollout_correction(self):
        correction = self.config.coview.get("rollout_correction")
        if correction is None:
            raise RuntimeError(
                "fused anchor needs the trainer's rollout_correction (CoViewTrainer)"
            )
        return (
            OmegaConf.to_container(correction, resolve=True)
            if not isinstance(correction, dict)
            else correction
        )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def compute_log_prob(self, data):
        self._resolve_packets(data)
        # pi_old is read from the update's own forward (_FusedAnchor): one optimizer
        # step per batch means that forward runs at theta_old. NaN placeholders make
        # any driver use of these values loud; driver metrics are recomputed in
        # update_actor. This is the only path; there is no separate recompute.
        rows, width = data.batch["responses"].shape
        placeholder = torch.full((rows, width), float("nan"), dtype=torch.float32)
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "old_log_prob_deferred_to_update_forward",
                "optimizer_steps": self._optimizer_steps(),
                "trajectories": rows,
            },
        )
        return DataProto.from_dict(
            tensors={"old_log_probs": placeholder, "entropys": placeholder.clone()},
            meta_info={"temperature": self.config.rollout.temperature},
        )

    def _official_log_prob(self, data):
        self._precompute_batch_masks(data)
        # FSDP explicitly enables grad when constructing original-parameter
        # views even inside no_grad. This read-only anchor uses inference_mode
        # so those views cannot retain an autograd graph after offload.
        from coview_verl.runtime import release_completed_inference_views

        with torch.inference_mode():
            result = super().compute_log_prob(data)
            released = release_completed_inference_views(self.actor_module_fsdp)
        # The official loss may save these fixed probabilities for backward.
        # clone() must run OUTSIDE inference_mode: a clone taken inside it is
        # still an inference tensor and the actor loss then fails.
        result.batch = result.batch.clone()
        if any(torch.is_inference(value) for value in result.batch.values()):
            raise RuntimeError(
                "read-only anchor tensors were not converted for the official actor loss"
            )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "replay_inference_offload",
                "optimizer_steps": self._optimizer_steps(),
                "runtime": released,
            },
        )
        return result

    def _probability_audit(self, data, before_step, delta, anchor):
        from coview_verl.advantages import stage_advantage_receipt

        mask = data.batch["response_mask"]
        stage_credit = stage_advantage_receipt(
            data.batch["advantages"], mask, data.non_tensor_batch["multi_modal_inputs"]
        )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "pre_update_probability_audit",
                "optimizer_steps": before_step,
                "trajectory_log_importance": [float(x) for x in delta],
                "importance_clipped": False,
                "response_action_tokens": mask.sum(-1).cpu().tolist(),
                "trajectory_ids": data.non_tensor_batch["coview_trajectory_id"].tolist(),
                "question_group_ids": data.non_tensor_batch["uid"].tolist(),
                "advantages": stage_credit["planner_advantages"],
                "advantages_field": "planner_advantages",
                **stage_credit,
                "old_log_prob_anchor": anchor,
                "advantage_diagnostic": data.meta_info.get("coview_advantage_diagnostic"),
            },
        )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        try:
            return self._update_actor(data)
        finally:
            # This step's packets are consumed (or the step failed); free them
            # before checkpointing and the next rollout.
            self._packet_store.clear()

    def _update_actor(self, data):
        self._resolve_packets(data)
        self._precompute_batch_masks(data)
        before_step = self._optimizer_steps()
        mask = data.batch["response_mask"]
        zero_variance = not bool(torch.count_nonzero(data.batch["advantages"]))
        anchor_metrics = {}
        # Exactly one optimizer step over the whole batch: every update forward
        # then runs at theta_old, which is what makes its log-probs pi_old.
        config = self.actor.config
        if (
            config.ppo_epochs != 1
            or config.use_dynamic_bsz
            or len(data) > config.ppo_mini_batch_size
        ):
            raise RuntimeError("fused old_log_prob requires one PPO epoch over one mini-batch")
        if zero_variance:
            # No update forward will run; read pi_old officially so the audit and
            # the logged anchor metrics stay defined for this skipped batch.
            from verl.trainer.ppo.rollout_corr_helper import (
                compute_rollout_correction_and_rejection_mask,
            )

            official = self._official_log_prob(data)
            correction = self._rollout_correction()
            proto, _, _ = compute_rollout_correction_and_rejection_mask(
                old_log_prob=official.batch["old_log_probs"],
                rollout_log_prob=data.batch["rollout_log_probs"],
                response_mask=mask,
                **{
                    k: correction.get(k)
                    for k in (
                        "rollout_is",
                        "rollout_is_threshold",
                        "rollout_rs",
                        "rollout_rs_threshold",
                        "rollout_rs_threshold_lower",
                        "rollout_token_veto_threshold",
                        "rollout_is_batch_normalize",
                    )
                },
            )
            data.batch["old_log_probs"] = official.batch["old_log_probs"]
            data.batch["rollout_is_weights"] = proto.batch["rollout_is_weights"]
            anchor_metrics = _anchor_metrics(
                official.batch["old_log_probs"],
                official.batch["entropys"],
                data,
                self.config.actor.loss_agg_mode,
                correction,
            )
            delta = (
                (data.batch["old_log_probs"].double() - data.batch["rollout_log_probs"].double())
                * mask
            ).sum(-1)
            if not torch.isfinite(delta).all() or (delta.abs() >= 20).any():
                raise RuntimeError(
                    "trajectory IS exceeds upstream numeric safety range; no hidden clipping permitted"
                )
            weights = data.batch["rollout_is_weights"].double()
            expected = delta.exp().unsqueeze(-1).expand_as(weights)
            if not torch.allclose(
                weights[mask.bool()], expected[mask.bool()], rtol=2e-4, atol=1e-6
            ):
                raise RuntimeError(
                    "official importance weights disagree with unclipped trajectory correction"
                )
            self._probability_audit(
                data, before_step, delta.cpu().tolist(), "official_compute_log_prob"
            )
            _receipt(
                self.root / "framework.jsonl",
                {
                    "event": "zero_variance_batch_skipped",
                    "optimizer_steps": before_step,
                    "new_optimizer_updates": 0,
                },
            )
            return DataProto(
                meta_info={
                    "metrics": {
                        "coview/optimizer_steps": before_step,
                        "coview/zero_variance_batch_skipped": 1.0,
                        "actor/grad_norm": 0.0,
                        **anchor_metrics,
                    }
                }
            )
        before = {
            name: p.detach().cpu().clone()
            for name, p in self.actor_module_fsdp.named_parameters()
            if p.requires_grad
        }
        from coview_verl.runtime import (
            no_shard_writeback_scope,
            restore_completed_no_shard_registration,
            release_completed_update_views,
        )

        anchor = _FusedAnchor(
            data.non_tensor_batch["coview_trajectory_id"], self._rollout_correction()
        )
        self.actor._coview_anchor_hook = anchor
        try:
            # Exact local backport of upstream PyTorch's NO_SHARD writeback fix;
            # official PPO, gradient accumulation and optimizer remain unchanged.
            with no_shard_writeback_scope(self.actor_module_fsdp) as writeback_runtime:
                result = super().update_actor(data)
        finally:
            self.actor._coview_anchor_hook = None
        self._finish_anchor(anchor, data, before_step, result)
        after_step = self._optimizer_steps()
        changed = sum(
            int((p.detach().cpu() != before[name]).sum())
            for name, p in self.actor_module_fsdp.named_parameters()
            if name in before
        )
        finite = all(
            bool(torch.isfinite(p).all())
            for p in self.actor_module_fsdp.parameters()
            if p.requires_grad
        )
        if after_step != before_step + 1 or not finite or changed == 0:
            raise RuntimeError(
                "official optimizer did not make one finite nonzero parameter update"
            )
        self.backend.actor_version = after_step
        result.meta_info["metrics"].update(
            {
                "coview/optimizer_steps": after_step,
                "coview/changed_parameter_elements": changed,
                "coview/finite_parameters": float(finite),
            }
        )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "actual_optimizer_update",
                "optimizer_steps": after_step,
                "changed_elements": changed,
                "finite_parameters": finite,
                "gradient_norm": result.meta_info["metrics"].get("actor/grad_norm"),
                "pid": os.getpid(),
                "official_update_policy": True,
                "official_optimizer_step": True,
                "no_shard_writeback_runtime": writeback_runtime,
            },
        )
        # Record the real update before registration repair or cleanup, so a
        # failure in either operation cannot hide an optimizer step.
        registration = restore_completed_no_shard_registration(
            self.actor_module_fsdp, writeback_runtime
        )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "completed_update_parameter_registration",
                "optimizer_steps": after_step,
                "pid": os.getpid(),
                "runtime": registration,
            },
        )
        released = release_completed_update_views(
            self.actor_module_fsdp, self.actor_optimizer, previous_optimizer_step=before_step
        )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "completed_update_view_release",
                "optimizer_steps": after_step,
                "pid": os.getpid(),
                "runtime": released,
            },
        )
        return result

    def _finish_anchor(self, anchor, data, before_step, result):
        old, entropys, weights, deltas = anchor.complete()
        metrics = _anchor_metrics(
            old, entropys, data, self.config.actor.loss_agg_mode, self._rollout_correction()
        )
        logged = result.meta_info["metrics"]
        self._probability_audit(data, before_step, deltas, "fused_update_forward")
        # update_policy's own per-micro-batch rollout_corr metrics keep
        # precedence, exactly as they override the driver's today.
        for key, value in metrics.items():
            logged.setdefault(key, value)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        from coview_verl.runtime import cpu_no_shard_checkpoint_scope
        from coview_verl.lora_checkpoint import lora_model_checkpoint_scope

        with lora_model_checkpoint_scope(
            self.actor_module_fsdp, mode="save", base_model_path=self.method["model"]
        ) as model_payload:
            with cpu_no_shard_checkpoint_scope(self.actor_module_fsdp) as checkpoint_runtime:
                result = super().save_checkpoint(
                    local_path, hdfs_path, global_step, max_ckpt_to_keep
                )
        if len(checkpoint_runtime["contexts"]) != 1 or not checkpoint_runtime["contexts"][0].get(
            "export_all_tensors_cpu"
        ):
            raise RuntimeError("official checkpoint did not export its saved model state on CPU")
        if (
            model_payload["model_payload"] != "lora_only"
            or not model_payload["instance_scope_restored"]
        ):
            raise RuntimeError("official checkpoint did not save its complete LoRA model payload")
        # v0.6.1 accepts regex target_modules but serializes list(regex) in its
        # optional PEFT export. Preserve the actual PEFT configuration type;
        # The official optimizer/RNG checkpoint and adapter export are unchanged.
        adapter = Path(local_path) / "lora_adapter"
        config_path = adapter / "adapter_config.json"
        if not config_path.exists() or not (adapter / "adapter_model.safetensors").exists():
            raise RuntimeError("official checkpoint did not export the current LoRA adapter")
        targets = self.actor_module.peft_config["default"].target_modules
        expected = targets if isinstance(targets, str) else sorted(targets)
        saved = json.loads(config_path.read_text())
        corrected = saved.get("target_modules") != expected
        if corrected:
            saved["target_modules"] = expected
            temp = config_path.with_suffix(".tmp")
            temp.write_text(json.dumps(saved, indent=2) + "\n")
            os.replace(temp, config_path)
        from peft.utils.save_and_load import get_peft_model_state_dict
        from safetensors.torch import load_file

        # This recipe has bias='none' and ordinary A/B LoRA weights. Read just
        # those actual parameter views, avoiding another full-model state copy.
        current_lora = {
            name.replace("_fsdp_wrapped_module.", ""): parameter.detach().cpu()
            for name, parameter in self.actor_module.named_parameters()
            if "lora_" in name
        }
        current_lora = get_peft_model_state_dict(self.actor_module, state_dict=current_lora)
        exported_lora = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        if (
            not current_lora
            or current_lora.keys() != exported_lora.keys()
            or any(
                not torch.equal(value, exported_lora[name]) for name, value in current_lora.items()
            )
        ):
            raise RuntimeError(
                "official adapter export differs from the actual actor LoRA parameters"
            )
        # What a resume must reproduce: the live state now, and the RNG payload
        # the official manager actually wrote (they must agree).
        restart_state = self._restart_state()
        extra = torch.load(
            Path(local_path) / "extra_state_world_size_1_rank_0.pt", weights_only=False
        )
        if "rng" not in extra or _rng_digest(extra["rng"]) != restart_state["rng_sha256"]:
            raise RuntimeError("official checkpoint RNG payload differs from the live generators")
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "official_checkpoint_saved",
                "path": str(local_path),
                "optimizer_steps": self._optimizer_steps(),
                "pid": os.getpid(),
                "restart_state": restart_state,
                "peft_export_target_type_corrected": corrected,
                "checkpoint_runtime": checkpoint_runtime,
                "model_checkpoint": model_payload,
                "adapter_export_exact": True,
                "adapter_export_tensor_count": len(exported_lora),
            },
        )
        return result

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        from coview_verl.runtime import cpu_no_shard_checkpoint_scope
        from coview_verl.lora_checkpoint import lora_model_checkpoint_scope

        from coview_verl.campaign import checkpoint_receipt
        from coview_verl.checkpoint_integrity import inspect_checkpoint

        integrity = None
        if local_path is not None:
            folder = Path(local_path).resolve().parent
            integrity = inspect_checkpoint(folder, checkpoint_receipt(folder), verify_payloads=True)
        with lora_model_checkpoint_scope(
            self.actor_module_fsdp, mode="load", base_model_path=self.method["model"]
        ) as model_payload:
            with cpu_no_shard_checkpoint_scope(self.actor_module_fsdp) as checkpoint_runtime:
                result = super().load_checkpoint(local_path, hdfs_path, del_local_after_load)
        self._restored_checkpoint = (
            str(Path(local_path).resolve().parent) if local_path is not None else None
        )
        self.backend.actor_version = self._optimizer_steps()
        restore = None
        if local_path is not None:
            # Compare against the saving process's own receipt: equal hashes prove
            # this new process holds exactly the optimizer, schedule, adapter and RNG
            # state that existed when the checkpoint was written.
            live, saved = self._restart_state(), _saved_restart_state(local_path)
            restore = {"save_receipt_found": saved is not None, "live": live}
            if saved is not None:
                restore["equal"] = {key: live[key] == saved[key] for key in saved}
                if not all(restore["equal"].values()):
                    raise RuntimeError(
                        "restored state differs from the checkpoint's save receipt: "
                        + json.dumps(restore["equal"])
                    )
        _receipt(
            self.root / "framework.jsonl",
            {
                "event": "official_checkpoint_loaded"
                if local_path is not None
                else "official_fresh_model_ready",
                "path": str(local_path),
                "optimizer_steps": self._optimizer_steps(),
                "pid": os.getpid(),
                "checkpoint_runtime": checkpoint_runtime,
                "model_checkpoint": model_payload,
                "restore_check": restore,
                "checkpoint_integrity": integrity,
            },
        )
        return result
