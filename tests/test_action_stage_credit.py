"""The policy that requested the evidence receives its collaboration advantage."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch

from coview_verl.advantages import make_advantage_bridge, stage_advantage_receipt


class ActionStageCreditTests(unittest.TestCase):
    def packet(self):
        lengths = [(2, 2, 1), (1, 1, 2), (2, 0, 0), (1, 2, 1)]
        mask = torch.tensor([[1, 1, 0, 0, 1], [1, 0, 1, 1, 0], [1, 1, 0, 0, 0], [1, 0, 0, 1, 0]])
        task = [1.0, 1.0, 0.0, 0.0]
        collaboration = [-0.3, 0.0, 0.0, 0.0]
        values = torch.tensor(task) + 0.5 * torch.tensor(collaboration)
        token_rewards = torch.zeros_like(mask, dtype=torch.float32)
        for i, m in enumerate(mask):
            token_rewards[i, m.nonzero()[-1]] = values[i]
        packets = [
            {
                "coview_trajectory": SimpleNamespace(
                    extra=dict(zip(("contract_tokens", "tool_tokens", "answer_tokens"), s))
                )
            }
            for s in lengths
        ]
        return SimpleNamespace(
            batch={"response_mask": mask, "token_level_rewards": token_rewards},
            non_tensor_batch={
                "uid": np.array(["q"] * 4),
                "coview_trajectory_id": list("abcd"),
                "multi_modal_inputs": packets,
                "coview_task_channel": task,
                "coview_reward": [{"partner_matches": True}, {"partner_matches": False}, {}, {}],
                "coview_collaboration_channel": collaboration,
                "coview_collaboration_status": [
                    "measured_signed_linear",
                    "measured_signed_linear",
                    "known_zero_gate",
                    "known_zero_gate",
                ],
            },
            meta_info={},
        )

    @staticmethod
    def official(data, *args, **kwargs):
        reward = data.batch["token_level_rewards"].sum(-1)
        values = (reward - reward.mean())[:, None] * data.batch["response_mask"]
        data.batch["advantages"] = data.batch["returns"] = values
        return data

    def test_mean_only_uses_weighted_total_for_planner_task_only_for_answer(self):
        data = self.packet()
        make_advantage_bridge(self.official)(
            data,
            "grpo",
            num_repeat=4,
            norm_adv_by_std_in_grpo=False,
            config={"coview_collaboration_weight": 2},
        )
        receipt = stage_advantage_receipt(
            data.batch["advantages"],
            data.batch["response_mask"],
            data.non_tensor_batch["multi_modal_inputs"],
        )
        torch.testing.assert_close(
            torch.tensor(receipt["planner_advantages"]),
            torch.tensor([0.3875, 0.5, -0.4625, -0.4625]),
        )
        self.assertEqual(receipt["answer_advantages"], [0.5, 0.5, None, -0.5])
        self.assertEqual(receipt["planner_tokens"], [2, 1, 2, 1])
        self.assertEqual(receipt["answer_tokens"], [1, 2, 0, 1])
        self.assertTrue(torch.equal(data.batch["advantages"], data.batch["returns"]))
        self.assertEqual(
            data.batch["advantages"][~data.batch["response_mask"].bool()].count_nonzero(), 0
        )

    def test_no_remote_delta_changes_only_planner_tokens(self):
        data = self.packet()
        data.non_tensor_batch["coview_collaboration_status"][:2] = ["measured_no_remote"] * 2
        make_advantage_bridge(self.official)(
            data,
            "grpo",
            num_repeat=4,
            norm_adv_by_std_in_grpo=False,
        )
        receipt = stage_advantage_receipt(
            data.batch["advantages"],
            data.batch["response_mask"],
            data.non_tensor_batch["multi_modal_inputs"],
        )
        # The first row has task credit 1 and measured D=-0.3 at weight 0.5.
        self.assertAlmostEqual(receipt["planner_advantages"][0], 0.3875)
        self.assertEqual(receipt["answer_advantages"][0], 0.5)
        self.assertEqual(receipt["context_padding_advantage"], 0.0)

    def test_expR_step_171_wrong_partner_cannot_gain_from_negative_group_mean(self):
        from coview_verl.audit import batch_advantages

        # The four rows of expR step 171 (second question), in recorded order.
        tasks = [0.9875, 0.9875, 0.9875, -0.0125]
        matched = [True, False, True, False]
        measured = [
            -0.26259912274788777,
            0.46058394333309255,
            -0.10600059420519048,
            -0.22074577641516174,
        ]
        # Positive J for UAV1 is gated off; the last row answered incorrectly.
        channels = [measured[0], 0.0, measured[2], 0.0]
        data = self.packet()
        fields = data.non_tensor_batch
        fields.update(
            coview_task_channel=tasks,
            coview_collaboration_channel=channels,
            coview_collaboration_status=["measured_signed_linear"] * 3 + ["known_zero_gate"],
            coview_reward=[{"partner_matches": v} for v in matched],
        )
        rows = []
        for i, rowmask in enumerate(data.batch["response_mask"]):
            total = tasks[i] + 0.5 * channels[i]
            data.batch["token_level_rewards"][i, rowmask.nonzero()[-1]] = total
            rows.append(
                dict(
                    trajectory_id=fields["coview_trajectory_id"][i],
                    question_group_id="q",
                    R=total,
                    T=tasks[i],
                    C=channels[i],
                    partner_matches=matched[i],
                    generation={"answer_action_tokens": 0 if i == 2 else 1},
                )
            )
        make_advantage_bridge(self.official)(
            data, "grpo", num_repeat=4, norm_adv_by_std_in_grpo=False
        )
        actual = stage_advantage_receipt(
            data.batch["advantages"], data.batch["response_mask"], fields["multi_modal_inputs"]
        )
        plans, audit = batch_advantages(
            rows,
            group_size=4,
            questions_per_update=1,
            collaboration_weight=0.5,
            mode="mean_only",
            stage_credit=True,
        )
        torch.testing.assert_close(
            torch.tensor(actual["planner_advantages"]), torch.tensor(list(plans.values()))
        )
        self.assertEqual(actual["planner_advantages"][1], 0.25)
        self.assertEqual(actual["answer_advantages"], [0.25, 0.25, None, -0.75])
        self.assertEqual(audit["answer_advantages"]["b"], 0.25)
        historical, _ = batch_advantages(
            rows,
            group_size=4,
            questions_per_update=1,
            collaboration_weight=0.5,
            mode="mean_only",
            stage_credit=False,
        )
        self.assertAlmostEqual(historical["b"] - plans["b"], 0.04607496, places=7)

    def test_gdpo_routes_its_task_only_control_to_answer(self):
        from coview_verl.advantages import trajectory_advantages

        data = self.packet()
        make_advantage_bridge(self.official)(data, "coview_gdpo", num_repeat=4)
        records = data.non_tensor_batch
        full, diagnostics = trajectory_advantages(
            records["coview_task_channel"], records["coview_collaboration_channel"], records["uid"]
        )
        receipt = stage_advantage_receipt(
            data.batch["advantages"], data.batch["response_mask"], records["multi_modal_inputs"]
        )
        expected = diagnostics["without_collaboration"]["advantages"]
        full[1] = min(full[1], expected[1])
        torch.testing.assert_close(torch.tensor(receipt["planner_advantages"]), torch.tensor(full))
        for i in (0, 1, 3):
            self.assertAlmostEqual(receipt["answer_advantages"][i], expected[i], places=6)
        self.assertIsNone(receipt["answer_advantages"][2])

    def test_spans_cannot_cross_tool_or_padding(self):
        data = self.packet()
        data.non_tensor_batch["multi_modal_inputs"][0]["coview_trajectory"].extra["tool_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "span"):
            make_advantage_bridge(self.official)(
                data, "grpo", num_repeat=4, norm_adv_by_std_in_grpo=False
            )
