"""A wrong answer can omit counterfactuals without changing the gated reward."""

import math

import pytest

from collab_vlm.research_plan.protocol import (
    BUDGET_BLOCKS,
    CONDITIONS,
    RewardRule,
    RewardWeights,
    calculate_reward,
    invalid_contract_reward,
)


def readings(selected_probabilities=(0.9, 0.2, 0.3, 0.1)):
    return {
        name: {"A": probability, "B": 1 - probability}
        for name, probability in zip(CONDITIONS, selected_probabilities)
    }


@pytest.mark.parametrize("necessity", [0, 1])
@pytest.mark.parametrize("budget, blocks", BUDGET_BLOCKS.items())
@pytest.mark.parametrize("violations", [0, 2])
@pytest.mark.parametrize(
    "weights",
    [RewardWeights(), RewardWeights(answer=2, collaboration=3, communication=0.4, format=0.7)],
)
def test_shortcut_preserves_the_full_reward_for_every_budget_and_human_label(
    necessity,
    budget,
    blocks,
    violations,
    weights,
):
    full = calculate_reward(
        "A", "B", readings(), budget, violations, weights, needs_collaboration=necessity
    )
    skipped = calculate_reward(
        "A",
        "B",
        None,
        budget,
        violations,
        weights,
        needs_collaboration=necessity,
        counterfactual_status="skipped_wrong_answer",
    )
    # Independently compute the surviving communication and format terms.
    expected = math.fsum((-weights.communication * blocks / 256, -weights.format * violations))
    assert skipped["reward"] == full["reward"] == expected
    assert skipped["total"] == expected
    for key in ("answer_reward", "collaboration_reward", "ungated_collaboration_reward"):
        assert skipped[key] == full[key] == 0
    assert skipped["collaboration_bonus_eligible"] is False
    assert skipped["needs_collaboration"] is bool(necessity)
    assert skipped["collaboration_gate"] == necessity
    assert skipped["communication_penalty"] == weights.communication * blocks / 256
    assert skipped["format_penalty"] == weights.format * violations
    assert skipped["answer_correct"] is False
    assert skipped["selected_answer"] == "A"
    assert skipped["counterfactual_status"] == "skipped_wrong_answer"
    assert skipped["Jswap"] is None
    assert skipped["probabilities"] == {}
    assert skipped["scored"] is False
    assert full["counterfactual_status"] == "computed"
    assert full["Jswap"] == pytest.approx(0.6)
    assert full["scored"] is True


@pytest.mark.parametrize("selected", ["", "A explanation", "<|im_start|>A", "C"])
def test_malformed_string_answer_still_keeps_its_format_and_communication_cost(selected):
    result = calculate_reward(
        selected,
        "B",
        None,
        "1/4",
        1,
        needs_collaboration=True,
        counterfactual_status="skipped_wrong_answer",
    )
    assert result["selected_answer"] == selected
    assert result["format_violations"] == 1
    assert result["reward"] == pytest.approx(-0.1125)
    assert result["Jswap"] is None


@pytest.mark.parametrize("necessity", [False, True])
def test_shortcut_cannot_disable_the_correctness_ablation(necessity):
    with pytest.raises(ValueError, match="require correctness gating"):
        calculate_reward(
            "A",
            "B",
            None,
            "1/4",
            needs_collaboration=necessity,
            rule=RewardRule(require_correct=False),
            counterfactual_status="skipped_wrong_answer",
        )
    full = calculate_reward(
        "A",
        "B",
        readings(),
        "1/4",
        needs_collaboration=necessity,
        rule=RewardRule(require_correct=False),
    )
    assert full["collaboration_reward"] == pytest.approx(0.6 if necessity else 0)


@pytest.mark.parametrize("necessity", [None, "0", "1", 0.0, 1.0, 2, [], {}])
def test_shortcut_still_requires_an_explicit_valid_human_label(necessity):
    with pytest.raises(ValueError, match="needs_collaboration"):
        calculate_reward(
            "A",
            "B",
            None,
            "1/4",
            needs_collaboration=necessity,
            counterfactual_status="skipped_wrong_answer",
        )


@pytest.mark.parametrize("probabilities", [readings(), {}, {"original": {"A": 0.5, "B": 0.5}}])
def test_skipped_status_cannot_hide_supplied_probability_readings(probabilities):
    with pytest.raises(ValueError, match="must not supply probability readings"):
        calculate_reward(
            "A",
            "B",
            probabilities,
            "1/4",
            needs_collaboration=True,
            counterfactual_status="skipped_wrong_answer",
        )


@pytest.mark.parametrize("selected", ["B", None])
def test_shortcut_requires_an_actual_incorrect_answer(selected):
    with pytest.raises(ValueError, match="require an incorrect answer and valid budget"):
        calculate_reward(
            selected,
            "B",
            None,
            "1/4",
            needs_collaboration=True,
            counterfactual_status="skipped_wrong_answer",
        )


def test_rejected_contract_is_not_a_wrong_answer_shortcut():
    with pytest.raises(ValueError, match="require an incorrect answer and valid budget"):
        calculate_reward(None, "B", None, None, 1, counterfactual_status="skipped_wrong_answer")
    invalid = invalid_contract_reward()
    assert invalid["counterfactual_status"] == "unavailable"
    assert invalid["Jswap"] is None


@pytest.mark.parametrize(
    "status", ["computed", "unavailable", "skipped", "wrong_answer", False, 1, []]
)
def test_caller_cannot_forge_an_otherwise_derived_counterfactual_status(status):
    with pytest.raises(ValueError, match="counterfactual_status"):
        calculate_reward(
            "A", "B", None, "1/4", needs_collaboration=True, counterfactual_status=status
        )


def test_computed_zero_and_explicitly_skipped_j_are_distinguishable():
    full = calculate_reward(
        "A", "B", readings((0.5, 0.5, 0.5, 0.5)), "1/4", needs_collaboration=True
    )
    skipped = calculate_reward(
        "A",
        "B",
        None,
        "1/4",
        needs_collaboration=True,
        counterfactual_status="skipped_wrong_answer",
    )
    assert full["reward"] == skipped["reward"]
    assert full["Jswap"] == 0
    assert full["counterfactual_status"] == "computed"
    assert skipped["Jswap"] is None
    assert skipped["counterfactual_status"] == "skipped_wrong_answer"


def test_a_correct_answer_still_requires_all_four_score_readings():
    with pytest.raises(ValueError, match="requires all four probability readings"):
        calculate_reward("B", "B", None, "1/4", needs_collaboration=True)


def test_unavailable_selected_answer_contrast_is_not_a_measured_zero():
    result = calculate_reward(None, "B", None, "1/4", needs_collaboration=True)
    assert result["counterfactual_status"] == "unavailable"
    assert result["Jswap"] is None
    assert result["collaboration_reward"] == 0
