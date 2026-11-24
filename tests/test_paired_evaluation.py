import pytest

from coview_verl.evaluation import compare_reports


def report(outcomes):
    return {
        "correct_by_episode": outcomes,
        "episode_ids": list(outcomes),
        "correct": sum(outcomes.values()),
        "expected_cases": len(outcomes),
        "completed_unique_cases": len(outcomes),
        "manifest": ["val.jsonl"],
        "official_validation_finished": True,
    }


def test_paired_difference_reproduces_published_newcombe_example():
    # Table III, method 10: both correct, trained only, base only, both wrong.
    cases = [(True, True)] * 20 + [(False, True)] * 12 + [(True, False)] * 2 + [(False, False)] * 16
    base = report({str(i): a for i, (a, b) in enumerate(cases)})
    trained = report({str(i): b for i, (a, b) in reversed(list(enumerate(cases)))})
    paired = compare_reports(base, trained)
    assert paired["trained_only"] == 12
    assert paired["base_only"] == 2
    assert paired["accuracy_difference"] == pytest.approx(0.2)
    assert paired["difference_ci95"] == pytest.approx([0.0562, 0.3292], abs=0.00005)
    assert paired["exact_mcnemar_p"] == pytest.approx(212 / 16384)


def test_agreement_keeps_uncertainty_and_incomplete_pairs_are_rejected():
    base = report({"q1": True, "q2": False})
    result = compare_reports(base, base)
    assert result["exact_mcnemar_p"] == 1
    assert result["difference_ci95"][0] < 0 < result["difference_ci95"][1]
    with pytest.raises(ValueError, match="paired"):
        compare_reports(base, report({"q1": True, "other": False}))
    with pytest.raises(ValueError, match="incomplete"):
        compare_reports(base, {**base, "expected_cases": 3})
