"""Recovery-contract checks without torch, model initialization or API calls."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from api_pipeline.action_constraints import VERSION
from coview_verl.saved_batch import annotate_reuse, json_value, prepare_saved_batch, validate_packet


class SavedBatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "original"
        self.attempt = self.source / "rollouts" / "step-000001-attempt-123"
        self.attempt.mkdir(parents=True)
        self.target = self.root / "repaired"
        self.checkpoint = self.root / "base" / "checkpoints" / "global_step_0"
        for name in (
            "data.pt",
            "actor/model_world_size_1_rank_0.pt",
            "actor/optim_world_size_1_rank_0.pt",
            "actor/extra_state_world_size_1_rank_0.pt",
        ):
            path = self.checkpoint / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("declared complete fixture")
        self.method = {
            "output_root": str(self.target),
            "seed": 20261101,
            "reward": {"collaboration": 2},
            "episodes": "/fixed/train.jsonl",
        }
        (self.source / "method-config.json").write_text(
            json.dumps(dict(self.method, output_root=str(self.source)))
        )
        self.complete = {
            "event": "complete_rollout_batch",
            "global_step": 1,
            "actor_version": 0,
            "trajectories": 8,
            "questions": 2,
            "evidence": str(self.attempt),
        }
        self.framework = [self.complete]
        self.write_rows(self.source / "framework.jsonl", self.framework)
        self.restore = {
            "event": "official_restore_complete",
            "global_step": 0,
            "official_trainloader_restore": True,
            "restored_from": str(self.checkpoint),
        }
        self.write_rows(self.source / "trainer-events.jsonl", [self.restore])
        self.rows = [self.row(i) for i in range(8)]
        self.write_rows(self.attempt / "trajectories.jsonl", self.rows)
        for i in range(8):
            (self.attempt / f"trajectory-{i:03d}.pt").write_text("preserved CPU packet fixture")
        self.option = {"source_attempt": str(self.attempt), "checkpoint": str(self.checkpoint)}

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def packet(self, i=0):
        serial = 100001 + i
        extra = {
            "rollout_id": f"original/row{i}",
            "contract_tokens": 1,
            "tool_tokens": 0,
            "answer_tokens": 0,
            "planner_image_count": 1,
            "planner_input_layout": "equal_tile_sheet_only",
            "contract_valid": False,
            "execution_mode": "training_rollout",
            "training_eligible": True,
            "generation": {
                "contract": {
                    "backend": "vllm",
                    "actor_version": 0,
                    "generation_batch_id": f"verl-v0-{serial}",
                    "sampling": {
                        "seed": (self.method["seed"] + serial) % (2**31),
                        "constraint": {"version": VERSION},
                    },
                }
            },
            "generation_provenance": {"fresh_generation": True, "generation_reused": False},
        }
        inputs = {
            "input_ids": np.array([[5, 11]]),
            "image_grid_thw": np.array([[1, 2, 2]]),
            "pixel_values": np.zeros((4, 3), dtype=np.float32),
        }
        return SimpleNamespace(
            episode_id=f"episode-{i // 4}",
            actor_version=0,
            prompt_ids=[5],
            response_ids=[11],
            mask=[1],
            old_logprobs=[-0.1],
            inputs=inputs,
            planner_inputs=inputs,
            reward=-0.1,
            extra=extra,
        )

    def row(self, i):
        item = self.packet(i)
        return {
            "row": i,
            "uid": f"source-group-{i // 4}",
            "episode_id": item.episode_id,
            "actor_version": 0,
            "response_ids": item.response_ids,
            "action_mask": item.mask,
            "behavior_logprobs": item.old_logprobs,
            "reward": item.reward,
            "extra": json_value(item.extra),
        }

    def prepare(self):
        return prepare_saved_batch(self.option, self.method, self.target)

    def test_saved_remote_placeholder_cannot_reuse_its_old_reward(self):
        item = self.packet()
        item.extra.update(
            contract_valid=True,
            contract={"collaborator": "UAV2", "request": "NONE/NONE"},
        )
        row = {**self.row(0), "extra": json_value(item.extra)}
        with self.assertRaisesRegex(ValueError, "placeholder"):
            validate_packet(
                item,
                row,
                expected_episode=item.episode_id,
                prompt_ids=item.prompt_ids,
                seed=self.method["seed"],
            )

    def test_saved_partner_match_must_agree_with_current_known_partner(self):
        for partner, pick, valid_contract, flags, accepted in (
            ("UAV1", "UAV2", True, {}, False),
            ("UAV1", "UAV2", True, {"partner_matches": True}, False),
            ("UAV1", "UAV1", True, {"partner_matches": False}, False),
            ("UAV1", "UAV2", True, {"partner_matches": False}, True),
            ("UAV1", "UAV1", True, {"partner_matches": True}, True),
            (None, "UAV2", True, {}, True),
            ("UAV1", "NONE", True, {}, True),
            ("UAV1", "UAV2", False, {}, True),
        ):
            with self.subTest(
                partner=partner, pick=pick, flags=flags, valid_contract=valid_contract
            ):
                item = self.packet()
                item.extra.update(
                    contract_valid=valid_contract,
                    contract={
                        "collaborator": pick,
                        "request": "NONE" if pick == "NONE" else "Show the roof.",
                    },
                    reward=flags,
                )
                row = {**self.row(0), "extra": json_value(item.extra)}
                kwargs = dict(
                    expected_episode=item.episode_id,
                    prompt_ids=item.prompt_ids,
                    seed=self.method["seed"],
                    official_partner=partner,
                )
                if accepted:
                    validate_packet(item, row, **kwargs)
                else:
                    with self.assertRaisesRegex(ValueError, "partner match"):
                        validate_packet(item, row, **kwargs)

    def test_only_artifact_root_may_differ_between_methods(self):
        result = self.prepare()
        self.assertEqual(result["rows"], self.rows)
        self.assertEqual(result["checkpoint"], str(self.checkpoint))
        self.method["reward"]["collaboration"] = 100
        with self.assertRaisesRegex(ValueError, "scientific method"):
            self.prepare()

    def test_source_must_have_no_actual_optimizer_update(self):
        self.write_rows(
            self.source / "framework.jsonl",
            self.framework + [{"event": "actual_optimizer_update", "optimizer_steps": 1}],
        )
        with self.assertRaisesRegex(ValueError, "actual optimizer update"):
            self.prepare()

    def test_complete_batch_and_preserved_packets_are_required(self):
        (self.attempt / "trajectory-007.pt").unlink()
        with self.assertRaisesRegex(ValueError, "packet missing"):
            self.prepare()
        (self.attempt / "trajectory-007.pt").write_text("packet")
        self.rows.pop()
        self.write_rows(self.attempt / "trajectories.jsonl", self.rows)
        with self.assertRaisesRegex(ValueError, "order or denominator"):
            self.prepare()

    def test_same_checkpoint_restore_and_initial_policy_are_required(self):
        self.restore["official_trainloader_restore"] = False
        self.write_rows(self.source / "trainer-events.jsonl", [self.restore])
        with self.assertRaisesRegex(ValueError, "same declared"):
            self.prepare()
        self.restore["official_trainloader_restore"] = True
        self.write_rows(self.source / "trainer-events.jsonl", [self.restore])
        self.complete["actor_version"] = 1
        self.write_rows(self.source / "framework.jsonl", [self.complete])
        with self.assertRaisesRegex(ValueError, "complete initial batch"):
            self.prepare()

    def test_no_partial_reordering_or_chain_of_reused_generations(self):
        self.rows[3]["uid"] = "source-group-1"
        self.write_rows(self.attempt / "trajectories.jsonl", self.rows)
        with self.assertRaisesRegex(ValueError, "ordered complete"):
            self.prepare()
        self.rows = [self.row(i) for i in range(8)]
        self.rows[0]["extra"]["generation_provenance"]["generation_reused"] = True
        self.write_rows(self.attempt / "trajectories.jsonl", self.rows)
        with self.assertRaisesRegex(ValueError, "original live"):
            self.prepare()

    def test_actual_ids_mask_lps_and_cursor_must_match_raw_receipt(self):
        item, row = self.packet(), self.rows[0]
        kwargs = dict(expected_episode="episode-0", prompt_ids=[5], seed=self.method["seed"])
        validate_packet(item, row, **kwargs)
        with self.assertRaisesRegex(ValueError, "fixed data cursor"):
            validate_packet(item, row, **dict(kwargs, expected_episode="another"))
        with self.assertRaisesRegex(ValueError, "planner prompt"):
            validate_packet(item, row, **dict(kwargs, prompt_ids=[6]))
        item.old_logprobs[0] = -0.2
        with self.assertRaisesRegex(ValueError, "raw behavior_logprobs"):
            validate_packet(item, row, **kwargs)
        item.old_logprobs[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "probabilities"):
            validate_packet(item, row, **kwargs)

    def test_prior_planner_grammar_cannot_import_an_old_reward_into_training(self):
        item = self.packet()
        item.extra["generation"]["contract"]["sampling"]["constraint"]["version"] = (
            "tiles_v5_xgrammar_v5_prefix_tree_shared_tagged_answer"
        )
        row = dict(self.rows[0], extra=json_value(item.extra))
        with self.assertRaisesRegex(ValueError, "different planner grammar"):
            validate_packet(
                item, row, expected_episode="episode-0", prompt_ids=[5], seed=self.method["seed"]
            )

    def test_original_explicit_stage_seed_is_verified(self):
        item = self.packet()
        item.extra["generation"]["contract"]["sampling"]["seed"] += 1
        row = deepcopy(self.rows[0])
        row["extra"] = json_value(item.extra)
        with self.assertRaisesRegex(ValueError, "per-stage sampling seed"):
            validate_packet(
                item, row, expected_episode="episode-0", prompt_ids=[5], seed=self.method["seed"]
            )

    def test_provenance_is_honest_and_original_values_are_retained(self):
        source, item = self.prepare(), self.packet()
        original_extra = deepcopy(item.extra)
        result = annotate_reuse(item, source, 0)
        provenance = result.extra["generation_provenance"]
        self.assertFalse(provenance["fresh_generation"])
        self.assertTrue(provenance["generation_reused"])
        self.assertEqual(provenance["reuse_kind"], "complete_unupdated_batch")
        self.assertEqual(
            provenance["original_generation_provenance"], original_extra["generation_provenance"]
        )
        self.assertEqual(result.extra["generation"], original_extra["generation"])
        self.assertEqual(result.extra["rollout_id"], original_extra["rollout_id"])
        self.assertEqual(
            json.loads((self.attempt / "trajectories.jsonl").read_text().splitlines()[0]),
            self.rows[0],
        )


if __name__ == "__main__":
    unittest.main()
