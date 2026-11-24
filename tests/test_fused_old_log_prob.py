"""Fused pi_old anchor and worker-resident packets (CPU-only).

The actor hook tests need only PyTorch. The worker tests import verl (they run in
the explicitly enabled integration environment); they do
not certify GPU numerics (the removed verify mode measured 128/128 equal rows on GPU).
"""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import pytest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coview_verl.actor import CoViewReplayMixin
from tests.test_verl_actor_packet import packet

try:
    import torch
except ImportError:
    torch = None


def tensor_packet(rollout_id="row-0"):
    value = packet()
    item = value["coview_trajectory"]
    item["extra"]["rollout_id"] = rollout_id
    for field in ("inputs", "planner_inputs"):
        item[field] = {
            key: torch.tensor(values, dtype=torch.float32 if key == "pixel_values" else torch.long)
            for key, values in item[field].items()
        }
    return value


def known_support(rows, labels, actual_model, sampling):
    support = torch.arange(rows.shape[-1])[None, :] != 0
    return rows.masked_fill(~support, float("-inf"))


@unittest.skipIf(torch is None, "PyTorch is not installed on this CPU host")
class ActorAnchorHookTests(unittest.TestCase):
    def forward(self, hook, *, grad=True, entropy=False):
        class TinyModel:
            weight = torch.tensor(0.3, requires_grad=True)

            def __call__(self, **inputs):
                logits = self.weight * torch.arange(16, dtype=torch.float32)
                return SimpleNamespace(logits=logits.expand(1, inputs["input_ids"].shape[-1], 16))

        value = tensor_packet()
        item = value["coview_trajectory"]
        actor = CoViewReplayMixin()
        actor.actor_module = TinyModel()
        actor._coview_anchor_hook = hook
        micro = {
            "responses": torch.tensor([item["response_ids"] + [0, 0]]),
            "response_mask": torch.tensor([item["mask"] + [0, 0]]),
            "multi_modal_inputs": [value],
        }
        with patch(
            "api_pipeline.action_constraints.apply_replay_constraint", side_effect=known_support
        ):
            with torch.set_grad_enabled(grad):
                return actor._forward_micro_batch(micro, 1.0, calculate_entropy=entropy), micro

    def test_training_forward_reports_logprobs_and_detached_entropy(self):
        seen = []
        (entropy, lp), micro = self.forward(lambda m, logprobs, e: seen.append((m, logprobs, e)))
        self.assertIsNone(entropy)  # verl did not ask for entropy
        self.assertEqual(len(seen), 1)
        got_micro, got_lp, got_entropy = seen[0]
        self.assertIs(got_micro, micro)  # same dict update_policy reads afterwards
        self.assertTrue(torch.equal(got_lp, lp))
        self.assertTrue(lp.requires_grad)  # the loss path keeps its graph
        self.assertFalse(got_entropy.requires_grad)  # metric-only entropy adds none
        # Same values as the official compute_log_prob entropy path.
        (official_entropy, official_lp), _ = self.forward(None, grad=False, entropy=True)
        self.assertTrue(torch.equal(got_entropy, official_entropy))
        self.assertTrue(torch.equal(lp.detach(), official_lp))

    def test_no_grad_forward_never_calls_the_hook(self):
        seen = []
        self.forward(lambda *args: seen.append(args), grad=False, entropy=True)
        self.assertEqual(seen, [])


CORRECTION = {
    "rollout_is": "sequence",
    "rollout_is_threshold": 1e30,
    "rollout_rs": None,
    "rollout_rs_threshold": None,
    "rollout_rs_threshold_lower": None,
    "rollout_token_veto_threshold": None,
    "bypass_mode": False,
    "rollout_is_batch_normalize": False,
}


@pytest.mark.integration(verl=True, packages=("torch", "ray", "omegaconf"))
class FusedAnchorTests(unittest.TestCase):
    def micro(self, rollout_id, lp_shift=0.0):
        value = tensor_packet(rollout_id)
        mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 0, 0]])
        rollout = torch.tensor([[-0.2, -0.3, 0, 0, 0, -0.4, -0.5, 0, 0]])
        fresh = (rollout + lp_shift) * mask
        nan = torch.full_like(rollout, float("nan"))
        return {
            "multi_modal_inputs": [value],
            "response_mask": mask,
            "rollout_log_probs": rollout,
            "old_log_probs": nan,
            "rollout_is_weights": nan.clone(),
        }, fresh

    def test_fused_mode_replaces_driver_placeholders_with_verl_weights(self):
        from coview_verl.worker import _FusedAnchor
        from verl.trainer.ppo.rollout_corr_helper import (
            compute_rollout_correction_and_rejection_mask,
        )

        anchor = _FusedAnchor(["a", "b"], CORRECTION)
        for tid, shift in (("b", 0.1), ("a", -0.05)):
            micro, fresh = self.micro(tid, shift)
            anchor(micro, fresh, torch.zeros_like(fresh))
            self.assertTrue(torch.equal(micro["old_log_probs"], fresh))
            self.assertFalse(micro["old_log_probs"].requires_grad)
            proto, _, _ = compute_rollout_correction_and_rejection_mask(
                fresh,
                micro["rollout_log_probs"],
                micro["response_mask"],
                **{k: v for k, v in CORRECTION.items() if k != "bypass_mode"},
            )
            self.assertTrue(
                torch.equal(micro["rollout_is_weights"], proto.batch["rollout_is_weights"])
            )
            torch.testing.assert_close(
                micro["rollout_is_weights"][0, 0], torch.tensor(4 * shift).exp(), rtol=1e-6, atol=0
            )
        old, _, weights, deltas = anchor.complete()
        self.assertEqual([round(d, 6) for d in deltas], [-0.2, 0.4])  # data order a, b
        self.assertEqual(tuple(old.shape), (2, 9))

    def test_unsafe_importance_and_repeated_rows_fail_before_backward(self):
        from coview_verl.worker import _FusedAnchor

        anchor = _FusedAnchor(["a"], CORRECTION)
        micro, fresh = self.micro("a", 6.0)  # sum log ratio = 24 >= 20
        with self.assertRaisesRegex(RuntimeError, "numeric safety"):
            anchor(micro, fresh, torch.zeros_like(fresh))
        anchor = _FusedAnchor(["a"], CORRECTION)
        micro, fresh = self.micro("a")
        anchor(micro, fresh, torch.zeros_like(fresh))
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            anchor(*self.micro("a")[:1], fresh, torch.zeros_like(fresh))
        with self.assertRaisesRegex(RuntimeError, "every update row"):
            _FusedAnchor(["a", "b"], CORRECTION).complete()

    def test_batch_level_corrections_are_refused(self):
        from coview_verl.worker import _FusedAnchor

        anchor = _FusedAnchor(["a"], {**CORRECTION, "rollout_token_veto_threshold": 1e-4})
        micro, fresh = self.micro("a", -12.0)  # vetoed row changes the mask
        with self.assertRaisesRegex(RuntimeError, "rejection-free"):
            anchor(micro, fresh, torch.zeros_like(fresh))


@contextmanager
def _scope(*args, **kwargs):
    yield {}


@pytest.mark.integration(verl=True, packages=("torch", "ray", "omegaconf"))
class UpdateActorPathTests(unittest.TestCase):
    """The worker's own update branches on CPU; only the official update is stubbed.

    Regression: removing the anchor modes left `fused` unbound, so every batch
    with a nonzero advantage failed after its whole rollout (gate, 2026-11-11).
    """

    IDS = ("a", "b")

    def worker(self, root):
        from omegaconf import OmegaConf
        from coview_verl.worker import CoViewWorker

        worker = object.__new__(CoViewWorker)
        worker._packet_store, worker.root = {}, Path(root)
        worker.config = OmegaConf.create(
            {"coview": {"rollout_correction": CORRECTION}, "actor": {"loss_agg_mode": "token-mean"}}
        )
        worker.actor = SimpleNamespace(
            config=SimpleNamespace(
                ppo_epochs=1, use_dynamic_bsz=False, ppo_mini_batch_size=len(self.IDS)
            )
        )
        worker.actor_module_fsdp = torch.nn.Linear(1, 1)
        worker.actor_optimizer = torch.optim.Adam(worker.actor_module_fsdp.parameters(), lr=0.1)
        worker.backend = SimpleNamespace(actor_version=0)
        return worker

    def batch(self, advantage):
        from verl import DataProto
        from coview_verl.worker import _objects

        mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1]] * len(self.IDS))
        rollout = torch.tensor([[-0.2, -0.3, 0, 0, 0, -0.4, -0.5]] * len(self.IDS))
        nan = torch.full(rollout.shape, float("nan"))
        return DataProto.from_dict(
            tensors={
                "responses": torch.tensor([[3, 4, 5, 6, 7, 8, 9]] * len(self.IDS)),
                "response_mask": mask,
                "rollout_log_probs": rollout,
                "advantages": advantage * mask.float(),
                "old_log_probs": nan,
                "rollout_is_weights": nan.clone(),
            },
            non_tensors={
                "multi_modal_inputs": _objects([tensor_packet(t) for t in self.IDS]),
                "coview_trajectory_id": _objects(list(self.IDS)),
                "uid": _objects(["q"] * len(self.IDS)),
            },
            meta_info={"temperature": 1.0},
        )

    def official_update(self, worker, data):
        from verl import DataProto

        for r in range(len(data)):  # one row per micro-batch, as replay runs
            micro = {
                "multi_modal_inputs": [data.non_tensor_batch["multi_modal_inputs"][r]],
                **{
                    k: data.batch[k][r : r + 1].clone()
                    for k in (
                        "response_mask",
                        "rollout_log_probs",
                        "old_log_probs",
                        "rollout_is_weights",
                    )
                },
            }
            fresh = (micro["rollout_log_probs"] + 0.01) * micro["response_mask"]
            worker.actor._coview_anchor_hook(micro, fresh, torch.zeros_like(fresh))
            self.assertTrue(torch.isfinite(micro["old_log_probs"]).all())
        worker.actor_module_fsdp(torch.ones(1, 1)).sum().backward()
        worker.actor_optimizer.step()
        return DataProto(meta_info={"metrics": {"actor/grad_norm": 1.0}})

    def run_update(self, advantage, **patches):
        from verl.workers.fsdp_workers import ActorRolloutRefWorker
        from coview_verl.worker import CoViewWorker

        root = tempfile.mkdtemp()
        worker = self.worker(root)
        test = self
        with (
            patch.object(CoViewWorker, "_precompute_batch_masks", lambda self, data: None),
            patch.object(
                ActorRolloutRefWorker,
                "update_actor",
                lambda self, data: test.official_update(self, data),
            ),
            patch("coview_verl.runtime.no_shard_writeback_scope", _scope),
            patch(
                "coview_verl.runtime.restore_completed_no_shard_registration", lambda *a, **k: {}
            ),
            patch("coview_verl.runtime.release_completed_update_views", lambda *a, **k: {}),
        ):
            for name, value in patches.items():
                setattr(worker, name, value)
            result = worker._update_actor(self.batch(advantage))
        events = [
            json.loads(line) for line in (Path(root) / "framework.jsonl").read_text().splitlines()
        ]
        return worker, result, events

    def test_nonzero_advantage_batch_takes_one_fused_optimizer_step(self):
        worker, result, events = self.run_update(1.0)
        self.assertEqual(result.meta_info["metrics"]["coview/optimizer_steps"], 1)
        self.assertEqual(worker.backend.actor_version, 1)
        audit = next(e for e in events if e["event"] == "pre_update_probability_audit")
        self.assertEqual(audit["old_log_prob_anchor"], "fused_update_forward")
        self.assertEqual([round(x, 6) for x in audit["trajectory_log_importance"]], [0.04, 0.04])
        self.assertIn("actual_optimizer_update", [e["event"] for e in events])

    def test_zero_variance_batch_reads_pi_old_officially_and_skips_the_update(self):
        from verl import DataProto

        rollout = self.batch(0.0).batch["rollout_log_probs"]
        official = DataProto.from_dict(
            tensors={"old_log_probs": rollout.clone(), "entropys": torch.zeros_like(rollout)}
        )
        worker, result, events = self.run_update(0.0, _official_log_prob=lambda data: official)
        self.assertEqual(result.meta_info["metrics"]["coview/zero_variance_batch_skipped"], 1.0)
        self.assertEqual(worker._optimizer_steps(), 0)
        audit = next(e for e in events if e["event"] == "pre_update_probability_audit")
        self.assertEqual(audit["old_log_prob_anchor"], "official_compute_log_prob")
        self.assertEqual([e["event"] for e in events][-1], "zero_variance_batch_skipped")


@pytest.mark.integration(verl=True, packages=("torch", "ray", "omegaconf"))
class ResidentPacketTests(unittest.TestCase):
    def worker(self):
        from coview_verl.worker import CoViewWorker

        worker = object.__new__(CoViewWorker)
        worker._packet_store = {}
        return worker

    def test_stub_resolves_to_the_resident_packet(self):
        import numpy as np
        from coview_verl.worker import _objects

        worker = self.worker()
        full = SimpleNamespace(extra={"contract_tokens": 2, "tool_tokens": 3, "answer_tokens": 2})
        worker._packet_store["4/row"] = full
        stub = {
            "coview_trajectory_ref": "4/row",
            "coview_trajectory": {
                "extra": {"contract_tokens": 2, "tool_tokens": 3, "answer_tokens": 2}
            },
        }
        data = SimpleNamespace(non_tensor_batch={"multi_modal_inputs": _objects([stub])})
        worker._resolve_packets(data)
        self.assertIs(data.non_tensor_batch["multi_modal_inputs"][0]["coview_trajectory"], full)
        self.assertIsInstance(data.non_tensor_batch["multi_modal_inputs"], np.ndarray)
        # The driver's advantage bridge reads only these span lengths from a stub.
        from coview_verl.advantages import _get

        self.assertEqual(_get(stub["coview_trajectory"], "extra")["tool_tokens"], 3)

    def test_missing_or_mismatched_packets_fail(self):
        from coview_verl.worker import _objects

        worker = self.worker()
        stub = {
            "coview_trajectory_ref": "4/row",
            "coview_trajectory": {
                "extra": {"contract_tokens": 2, "tool_tokens": 3, "answer_tokens": 2}
            },
        }
        data = SimpleNamespace(non_tensor_batch={"multi_modal_inputs": _objects([deepcopy(stub)])})
        with self.assertRaisesRegex(RuntimeError, "missing"):
            worker._resolve_packets(data)
        worker._packet_store["4/row"] = SimpleNamespace(
            extra={"contract_tokens": 2, "tool_tokens": 4, "answer_tokens": 2}
        )
        with self.assertRaisesRegex(RuntimeError, "span metadata"):
            worker._resolve_packets(data)


if __name__ == "__main__":
    unittest.main()
