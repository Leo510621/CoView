import tempfile
import unittest
from pathlib import Path
import copy
import json
from coview_verl.audit import InvalidEvidence, MissingEvidence, read_jsonl, reused_batch_audit


def save_rows(path, rows):
    path.write_text("".join((json.dumps(row) + "\n" for row in rows)))


def raw_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixture(tmp_path):
    (old, new) = (tmp_path / "old", tmp_path / "new")
    attempt = old / "rollouts" / "first"
    attempt.mkdir(parents=True)
    new.mkdir()
    parent = tmp_path / "initial" / "global_step_0"
    for run in (old, new):
        (run / "method-config.json").write_text(
            json.dumps({"output_root": str(run), "seed": 20261101, "reward": {"collaboration": 2}})
        )
    source_init = {"at": "2026-11-02T11:59:00+08:00", "event": "worker_initialized", "pid": 101}
    loaded = {
        "at": "2026-11-02T12:00:00+08:00",
        "event": "official_checkpoint_loaded",
        "optimizer_steps": 0,
        "path": str(parent / "actor"),
        "pid": 101,
    }
    complete = {
        "at": "2026-11-02T12:01:00+08:00",
        "event": "complete_rollout_batch",
        "evidence": str(attempt),
        "trajectories": 8,
        "questions": 2,
        "actor_version": 0,
        "global_step": 1,
    }
    save_rows(old / "framework.jsonl", [source_init, loaded, complete])
    save_rows(
        new / "framework.jsonl",
        [
            dict(source_init, at="2026-11-02T12:01:50+08:00", pid=202),
            dict(loaded, at="2026-11-02T12:02:00+08:00", pid=202),
        ],
    )
    restore = {
        "at": "2026-11-02T12:00:05+08:00",
        "event": "official_restore_complete",
        "global_step": 0,
        "official_trainloader_restore": True,
        "restored_from": str(parent),
    }
    save_rows(old / "trainer-events.jsonl", [restore])
    originals = []
    for i in range(8):
        originals.append(
            {
                "at": "2026-11-02T12:00:30+08:00",
                "row": i,
                "uid": f"source-{i // 4}",
                "episode_id": f"q{i // 4}",
                "actor_version": 0,
                "response_ids": [i, 12],
                "action_mask": [1, 1],
                "behavior_logprobs": [-0.1, -0.2],
                "reward": float(i % 2),
                "extra": {
                    "rollout_id": f"first/row{i}",
                    "generation_provenance": {"fresh_generation": True, "generation_reused": False},
                    "generation": {"contract": {"token_ids": [i]}},
                    "reward": {"Jswap": 0.1},
                },
            }
        )
    save_rows(attempt / "trajectories.jsonl", originals)
    rows = copy.deepcopy(originals)
    for row in rows:
        row.update(at="2026-11-02T12:02:30+08:00", uid=f"current-{row['row'] // 4}")
        row["extra"]["generation_provenance"] = {
            "fresh_generation": False,
            "generation_reused": True,
            "reuse_kind": "complete_unupdated_batch",
            "source_run": str(old),
            "source_attempt": str(attempt),
            "source_row": row["row"],
            "source_actor_version": 0,
            "source_trajectory_id": row["extra"]["rollout_id"],
        }
    receipt = {
        "schema": "coview-complete-unupdated-batch-reuse-v1",
        "global_step": 1,
        "actor_version": 0,
        "trajectories": 8,
        "questions": 2,
        "source_run": str(old),
        "source_attempt": str(attempt),
        "checkpoint": str(parent),
        "actual_restored_checkpoint": str(parent),
        "complete_receipt": complete,
        "restore_receipt": restore,
        "source_has_optimizer_updates": False,
        "original_packets_unchanged": True,
        "prompt_ids_and_planner_pixels_equal": True,
        "new_generation_calls": 0,
        "new_api_calls": 0,
        "training_dropout_zero": True,
        "hf_anchor": "recomputed_by_official_compute_log_prob",
        "group_mapping": [
            {
                "row": i,
                "source_uid": originals[i]["uid"],
                "current_uid": row["uid"],
                "episode_id": row["episode_id"],
                "trajectory_id": row["extra"]["rollout_id"],
            }
            for (i, row) in enumerate(rows)
        ],
        "rng": {
            "restored": "official_checkpoint_zero",
            "post_rollout_rng_available": False,
            "post_rollout_rng_restored": False,
            "rng_manually_changed": False,
        },
    }
    receipt_path = new / "reuse.json"
    receipt_path.write_text(json.dumps(receipt))
    save_rows(
        new / "batch.jsonl",
        [
            {
                "at": "2026-11-02T12:03:00+08:00",
                "generation_mode": "reused_complete_batch",
                "reuse_receipt": str(receipt_path),
                "global_step": 1,
                "actor_version": 0,
            }
        ],
    )
    batch = read_jsonl(new / "batch.jsonl")[0]
    batch["_source"] = str(new / "framework.jsonl")
    return (batch, rows, old, new)


def mutate_receipt(new, update):
    path = new / "reuse.json"
    receipt = json.loads(path.read_text())
    update(receipt)
    path.write_text(json.dumps(receipt))


class ReusedBatchAuditTests(unittest.TestCase):
    def test_exact_initial_batch_reuse_is_explicit(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, _) = fixture(tmp_path)
            result = reused_batch_audit(batch, rows, ())
            assert result["generation_mode"] == "reused_complete_batch"
            assert result["post_rollout_rng_restore_claimed"] is False
            assert result["scientific_method_unchanged"] is True
            assert result["source_worker_pid"] == 101
            assert result["current_worker_pid"] == 202

    def test_reused_measured_data_cannot_change(self):
        for field, value in [
            ("response_ids", [99]),
            ("behavior_logprobs", [-9.0]),
            ("action_mask", [0, 1]),
            ("reward", 99.0),
            ("episode_id", "different"),
        ]:
            with self.subTest(field=field, value=value):
                with tempfile.TemporaryDirectory() as tempdir:
                    tmp_path = Path(tempdir)
                    (batch, rows, _, _) = fixture(tmp_path)
                    rows[0][field] = value
                    with self.assertRaises(InvalidEvidence):
                        reused_batch_audit(batch, rows, ())

    def test_reuse_cannot_masquerade_as_fresh(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, _) = fixture(tmp_path)
            batch.pop("generation_mode")
            with self.assertRaises(InvalidEvidence):
                reused_batch_audit(batch, rows, ())

    def test_parent_checkpoint_must_match(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            path = new / "framework.jsonl"
            events = raw_rows(path)
            events[-1]["path"] = str(tmp_path / "different" / "global_step_0" / "actor")
            save_rows(path, events)
            with self.assertRaisesRegex(InvalidEvidence, "exact initial checkpoint"):
                reused_batch_audit(batch, rows, ())

    def test_source_with_optimizer_update_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, old, _) = fixture(tmp_path)
            with (old / "framework.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {"event": "actual_optimizer_update", "at": "2026-11-02T12:01:30+08:00"}
                    )
                    + "\n"
                )
            with self.assertRaisesRegex(InvalidEvidence, "unupdated"):
                reused_batch_audit(batch, rows, ())

    def test_empty_receipt_cannot_certify_reuse(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            (new / "reuse.json").write_text("{}")
            with self.assertRaisesRegex(InvalidEvidence, "required explicit"):
                reused_batch_audit(batch, rows, ())

    def test_receipt_paths_are_bound_to_actual_evidence(self):
        for field in ["source_run", "source_attempt", "checkpoint", "actual_restored_checkpoint"]:
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory() as tempdir:
                    tmp_path = Path(tempdir)
                    (batch, rows, _, new) = fixture(tmp_path)
                    mutate_receipt(
                        new, lambda receipt: receipt.update({field: str(tmp_path / "unrelated")})
                    )
                    with self.assertRaisesRegex(InvalidEvidence, field):
                        reused_batch_audit(batch, rows, ())

    def test_receipt_group_mapping_must_match_raw_rows(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            mutate_receipt(
                new, lambda receipt: receipt["group_mapping"][0].update(current_uid="unrelated")
            )
            with self.assertRaisesRegex(InvalidEvidence, "group mapping"):
                reused_batch_audit(batch, rows, ())

    def test_scientific_method_change_cannot_hide_behind_same_checkpoint(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            method = json.loads((new / "method-config.json").read_text())
            method["reward"]["collaboration"] = 100
            (new / "method-config.json").write_text(json.dumps(method))
            with self.assertRaisesRegex(InvalidEvidence, "scientific method"):
                reused_batch_audit(batch, rows, ())

    def test_post_rollout_rng_restore_must_be_explicitly_false(self):
        for value in [True, None]:
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as tempdir:
                    tmp_path = Path(tempdir)
                    (batch, rows, _, new) = fixture(tmp_path)
                    mutate_receipt(
                        new, lambda receipt: receipt["rng"].update(post_rollout_rng_restored=value)
                    )
                    with self.assertRaisesRegex(InvalidEvidence, "RNG restore"):
                        reused_batch_audit(batch, rows, ())

    def test_later_nonzero_restore_cannot_be_ignored(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            path = new / "framework.jsonl"
            events = raw_rows(path)
            events.append(
                dict(
                    events[-1],
                    at="2026-11-02T12:02:10+08:00",
                    optimizer_steps=1,
                    path=str(tmp_path / "other" / "global_step_1" / "actor"),
                )
            )
            save_rows(path, events)
            with self.assertRaisesRegex(InvalidEvidence, "last restore"):
                reused_batch_audit(batch, rows, ())

    def test_another_workers_restore_cannot_certify_current_batch(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            path = new / "framework.jsonl"
            events = raw_rows(path)
            events[-1]["pid"] = 101
            save_rows(path, events)
            with self.assertRaisesRegex(MissingEvidence, "restore evidence"):
                reused_batch_audit(batch, rows, ())

    def test_new_worker_cannot_borrow_preceding_worker_restore(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            path = new / "framework.jsonl"
            events = raw_rows(path)
            events.append(
                {"at": "2026-11-02T12:02:10+08:00", "event": "worker_initialized", "pid": 303}
            )
            save_rows(path, events)
            with self.assertRaisesRegex(MissingEvidence, "restore evidence"):
                reused_batch_audit(batch, rows, ())

    def test_source_trajectory_must_follow_its_worker_restore(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, old, _) = fixture(tmp_path)
            path = old / "rollouts" / "first" / "trajectories.jsonl"
            originals = raw_rows(path)
            originals[0]["at"] = "2026-11-02T11:59:30+08:00"
            save_rows(path, originals)
            with self.assertRaisesRegex(InvalidEvidence, "timestamps"):
                reused_batch_audit(batch, rows, ())

    def test_source_completion_and_cursor_receipts_are_actual(self):
        with tempfile.TemporaryDirectory() as tempdir:
            tmp_path = Path(tempdir)
            (batch, rows, _, new) = fixture(tmp_path)
            mutate_receipt(new, lambda receipt: receipt["complete_receipt"].update(actor_version=1))
            with self.assertRaisesRegex(InvalidEvidence, "source batch completion"):
                reused_batch_audit(batch, rows, ())


if __name__ == "__main__":
    unittest.main()
