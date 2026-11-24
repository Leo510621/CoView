"""Recompute per-question decisions independently of the training receipts."""

from copy import deepcopy

import pytest

from coview_verl.audit import (
    InvalidEvidence,
    MissingEvidence,
    batch_advantages,
    check_collaboration_filter,
    recorded_collaboration_floor,
)


FLOOR = 0.0125


def rows(uid, task, collaboration, matches=None):
    matches = matches if matches is not None else [True] * len(task)
    return [
        {
            "trajectory_id": f"{uid}/{index}",
            "question_group_id": uid,
            "T": t,
            "C": c,
            "R": t + 0.5 * c,
            "partner_matches": m,
            "generation": {"answer_action_tokens": 1},
        }
        for index, (t, c, m) in enumerate(zip(task, collaboration, matches))
    ]


def run(*groups, mode="mean_only", floor=FLOOR):
    return batch_advantages(
        [r for group in groups for r in group],
        group_size=4,
        questions_per_update=len(groups),
        collaboration_weight=0.5,
        mode=mode,
        stage_credit=True,
        collaboration_range_floor=floor,
    )


def test_filter_uses_within_question_spread_not_absolute_score_or_other_questions():
    weak = rows("weak", [1, 1, 0, 0], [0.50, 0.503, 0.508, 0.504])
    edge = rows("edge", [1, 1, 1, 1], [0.0, -FLOOR, 0.0, 0.0], [False, True, True, True])
    pristine = deepcopy(weak + edge)
    plan, audit = run(weak, edge)
    signals = audit["collaboration_range_filter"]["groups"]
    assert signals[0]["range"] == pytest.approx(0.008)
    assert signals[0]["filtered"] is True and signals[1] == {
        "uid": "edge",
        "range": FLOOR,
        "filtered": False,
    }
    assert [plan[r["trajectory_id"]] for r in weak] == [0.5, 0.5, -0.5, -0.5]
    assert all(
        audit["answer_advantages"][r["trajectory_id"]] == plan[r["trajectory_id"]] for r in weak
    )
    assert plan["edge/0"] == 0.0  # wrong partner with positive relative increment
    assert plan["edge/1"] == pytest.approx(-0.5 * FLOOR * 0.75)
    assert audit["answer_advantages"]["edge/1"] == 0.0
    assert weak + edge == pristine
    for old_floor in (None, 0.0):
        old_plan, old_audit = run(weak, edge, floor=old_floor)
        assert old_plan["weak/0"] != plan["weak/0"]
        assert ("collaboration_range_filter" in old_audit) is (old_floor is not None)


def test_all_equal_task_batch_may_skip_only_when_no_group_has_usable_signal():
    first = rows("q", [0.98] * 4, [-0.004, 0.003, -0.002, 0.0])
    plan, audit = run(first)
    assert not audit["usable_signal"] and set(plan.values()) == {0.0}
    assert run(first, rows("second", [0.98, 0.98, 0.0, 0.0], [0.0] * 4))[1]["usable_signal"]


def test_gdpo_dropped_signal_does_not_scale_other_question():
    weak = rows("q", [1, 1, 0, 0], [0.0, 0.001, 0.003, 0.004])
    flat = rows("q", [1, 1, 0, 0], [0.0] * 4)
    strong = rows("strong", [1, 0, 1, 0], [0.21, 0.0, -0.04, 0.0])
    plan, audit = run(weak, strong, mode="gdpo_two_channel")
    flat_plan, _ = run(flat, strong, mode="gdpo_two_channel")
    assert plan == flat_plan
    for row in weak:
        tid = row["trajectory_id"]
        assert plan[tid] == audit["answer_advantages"][tid]
    assert any(
        plan[row["trajectory_id"]] != audit["answer_advantages"][row["trajectory_id"]]
        for row in strong
    )


def test_false_or_duplicate_decisions_fail_even_when_the_update_has_task_signal():
    a = rows("a", [1, 0, 1, 0], [0.0] * 4)
    b = rows("b", [1, 0, 1, 0], [0.1, 0.0, -0.1, 0.0])
    _, audit = run(a, b)
    expected = audit["collaboration_range_filter"]
    good = {"threshold": FLOOR, "groups": list(reversed(expected["groups"]))}
    check_collaboration_filter(good, expected)
    wrong = deepcopy(good)
    wrong["groups"][1]["filtered"] = False
    with pytest.raises(InvalidEvidence, match="contradicts"):
        check_collaboration_filter(wrong, expected)
    wrong = deepcopy(good)
    wrong["groups"][1]["uid"] = wrong["groups"][0]["uid"]
    with pytest.raises(InvalidEvidence, match="duplicate"):
        check_collaboration_filter(wrong, expected)


def test_frozen_threshold_is_verified_without_applying_it_to_legacy_receipts():
    receipt = {"collaboration_range_filter": {"threshold": FLOOR}}
    assert recorded_collaboration_floor({}, {}) is None
    assert recorded_collaboration_floor(receipt, {}) == FLOOR
    assert recorded_collaboration_floor(receipt, {"collaboration_range_floor": FLOOR}) == FLOOR
    with pytest.raises(MissingEvidence, match="no actor receipt"):
        recorded_collaboration_floor({}, {"collaboration_range_floor": FLOOR})
    with pytest.raises(InvalidEvidence, match="threshold"):
        recorded_collaboration_floor(receipt, {"collaboration_range_floor": 0.0})
