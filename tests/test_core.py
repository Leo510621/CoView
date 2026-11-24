"""Geometry, image intervention, and contract regressions."""

import json
import math

import numpy as np
import pytest

from api_pipeline.core import (
    BUDGET_BLOCKS,
    CONDITIONS,
    REMOTE_SHAPES,
    Contract,
    ContractValidationError,
    Rect,
    build_conditions,
    candidate_bank,
    validate_plan,
)


def contract_value(budget="1/8"):
    return {
        "local_observation": "A vehicle is partly visible.",
        "missing_information": "Its far side is not visible.",
        "collaborator": "UAV2",
        "request": "Return the vehicle's far side.",
        "budget": budget,
    }


@pytest.mark.parametrize("budget", BUDGET_BLOCKS)
def test_exact_four_pdf_budgets(budget):
    value = Contract.parse(json.dumps(contract_value(budget)), ("UAV2",))
    assert value.budget == budget
    assert math.prod(REMOTE_SHAPES[budget]) == BUDGET_BLOCKS[budget]


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.pop("missing_information"),
        lambda v: v.update(answer="B"),
        lambda v: v.update(budget="none"),
        lambda v: v.update(collaborator="UAV9"),
        lambda v: v.update(request=None),
    ],
)
def test_invalid_contract_is_not_repaired(change):
    value = contract_value()
    change(value)
    with pytest.raises((ValueError, TypeError)):
        Contract.parse(json.dumps(value), ("UAV2",))


def test_duplicate_json_fields_rejected():
    raw = json.dumps(contract_value()).replace(
        '"budget": "1/8"', '"budget": "1/8", "budget": "1/2"'
    )
    with pytest.raises(ValueError, match="duplicate"):
        Contract.parse(raw, ("UAV2",))


@pytest.mark.parametrize("budget", BUDGET_BLOCKS)
def test_every_budget_has_feasible_matched_controls_and_true_in_place_local_edit(budget):
    w, h = REMOTE_SHAPES[budget]
    plan = {
        "local_target": {"x": 5, "y": 5, "w": 4, "h": 4},
        "local_donor": {"x": 0, "y": 0, "w": 4, "h": 4},
        "remote": {"x": 0, "y": 0, "w": w, "h": h},
        "same_case": {"x": 0, "y": 8, "w": w, "h": h},
        "cross_case": {"x": 0, "y": 0, "w": w, "h": h},
    }
    plan["selection_notes"] = {key: "test geometry" for key in list(plan)}
    rects = validate_plan(plan, budget)
    rng = np.random.default_rng(1)
    arrays = [rng.integers(0, 256, (432, 768, 3), dtype=np.uint8) for _ in range(3)]
    images, checks = build_conditions(*arrays, rects)
    assert all(v for v in checks.values() if type(v) is bool)
    assert images["original"][0].shape == (432, 768, 3)
    assert images["original"][1].shape == (h * 27, w * 48, 3)
    assert checks["returned_remote_blocks"] == BUDGET_BLOCKS[budget]
    assert np.array_equal(images["original"][0], arrays[0])
    assert np.array_equal(images["local"][1], images["original"][1])


@pytest.mark.parametrize("budget", BUDGET_BLOCKS)
def test_uniform_legal_regions_can_have_identical_pixels(budget):
    w, h = REMOTE_SHAPES[budget]
    plan = {
        "local_target": {"x": 5, "y": 5, "w": 4, "h": 4},
        "local_donor": {"x": 0, "y": 0, "w": 4, "h": 4},
        "remote": {"x": 0, "y": 0, "w": w, "h": h},
        "same_case": {"x": 0, "y": 8, "w": w, "h": h},
        "cross_case": {"x": 0, "y": 0, "w": w, "h": h},
    }
    plan["selection_notes"] = {key: "synthetic uniform region" for key in plan}
    rects = validate_plan(plan, budget)
    arrays = [np.full((432, 768, 3), 127, dtype=np.uint8) for _ in range(3)]
    conditions, checks = build_conditions(*arrays, rects)
    diagnostic_names = {
        "local_control_pixels_changed",
        "same_control_pixels_changed",
        "cross_control_pixels_changed",
    }
    assert all(not checks[name] for name in diagnostic_names)
    assert all(
        value
        for name, value in checks.items()
        if type(value) is bool and name not in diagnostic_names
    )
    assert checks["returned_remote_blocks"] == BUDGET_BLOCKS[budget]
    assert all(
        np.array_equal(conditions[name][i], conditions["original"][i])
        for name in CONDITIONS
        for i in (0, 1)
    )


def test_overlapping_control_rejected():
    with pytest.raises(ValueError):
        Rect.parse({"x": 15, "y": 0, "w": 2, "h": 1})
    assert not Rect(0, 0, 8, 8).disjoint(Rect(7, 7, 8, 8))


@pytest.mark.parametrize("budget", BUDGET_BLOCKS)
def test_candidate_inventory_never_offers_an_original_without_a_disjoint_control(budget):
    bank = candidate_bank(*REMOTE_SHAPES[budget])
    originals = {
        key: rect
        for key, rect in bank.items()
        if any(rect.disjoint(other) for other in bank.values())
    }
    assert originals
    for rect in originals.values():
        assert rect.blocks == BUDGET_BLOCKS[budget]
        assert any(rect.disjoint(other) for other in bank.values())
        assert rect.x + rect.w <= 16 and rect.y + rect.h <= 16


def test_three_independent_contract_offenses_are_counted():
    value = contract_value()
    value.update(request="", collaborator="UAV9", budget="none")
    with pytest.raises(ContractValidationError) as caught:
        Contract.parse(json.dumps(value), ("UAV2",))
    error = caught.value
    assert error.violation_count == 3
    assert len(error.violations) == 3


def test_missing_and_extra_fields_count_once_without_repair():
    value = contract_value()
    value.pop("missing_information")
    value.pop("request")
    value["answer"] = "A"
    with pytest.raises(ContractValidationError) as caught:
        Contract.parse(json.dumps(value), ("UAV2",))
    assert caught.value.violation_count == 3


def test_unparseable_json_is_one_observable_syntax_offense():
    with pytest.raises(ContractValidationError) as caught:
        Contract.parse('{"request":', ("UAV2",))
    assert caught.value.violation_count == 1


def test_direct_contract_is_frozen_and_validates_budget():
    from dataclasses import FrozenInstanceError

    contract = Contract.parse(json.dumps(contract_value()), ("UAV2",))
    with pytest.raises(FrozenInstanceError):
        contract.budget = "1/2"
    with pytest.raises(ContractValidationError):
        Contract(**contract_value("none"))
