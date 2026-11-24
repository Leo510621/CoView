"""Paired base/trained accuracy on the same fixed questions."""

import argparse
import json
from math import comb, sqrt
from pathlib import Path
from statistics import NormalDist


def answer_correct(extra):
    answer = extra.get("selected_answer")
    return bool(extra.get("answer_valid") and answer is not None and answer == extra.get("target"))


def _wilson_distances(correct, n):
    """Distances from the estimated proportion to its 95% Wilson limits."""
    p = correct / n
    z = NormalDist().inv_cdf(0.975)
    center = (correct + z**2 / 2) / (n + z**2)
    radius = z * sqrt(n * p * (1 - p) + z**2 / 4) / (n + z**2)
    return p - center + radius, center + radius - p


def compare_reports(base, trained):
    """Exact McNemar test and Newcombe (1998), paired method 10, trained minus base."""
    for report in (base, trained):
        outcomes = report.get("correct_by_episode", {})
        n = len(outcomes)
        if (
            report.get("official_validation_finished") is not True
            or not n
            or not isinstance(outcomes, dict)
            or any(type(value) is not bool for value in outcomes.values())
            or len(report["episode_ids"]) != n
            or set(report["episode_ids"]) != outcomes.keys()
            or report["completed_unique_cases"] != n
            or report["expected_cases"] != n
            or report["correct"] != sum(outcomes.values())
        ):
            raise ValueError("incomplete validation report or missing per-question outcomes")
    before, after = base["correct_by_episode"], trained["correct_by_episode"]
    if base["manifest"] != trained["manifest"] or before.keys() != after.keys():
        raise ValueError("paired comparison requires the same manifest and episode IDs")
    both = sum(before[k] and after[k] for k in before)
    wins, losses = trained["correct"] - both, base["correct"] - both
    neither = n - both - wins - losses
    discordant = wins + losses
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
    p_exact = min(1.0, (2 * tail) / (1 << discordant))

    determinant = both * neither - wins * losses
    if determinant > 0:
        determinant = max(0, determinant - n / 2)
    denominator = sqrt((both + wins) * (losses + neither) * (both + losses) * (wins + neither))
    correlation = determinant / denominator if denominator else 0.0
    lower_t, upper_t = _wilson_distances(trained["correct"], n)
    lower_b, upper_b = _wilson_distances(base["correct"], n)
    difference = (wins - losses) / n

    def margin(x, y):
        return sqrt(max(0.0, x * x + y * y - 2 * correlation * x * y))

    return {
        "cases": n,
        "base_accuracy": base["correct"] / n,
        "trained_accuracy": trained["correct"] / n,
        "both_correct": both,
        "trained_only": wins,
        "base_only": losses,
        "both_wrong": neither,
        "accuracy_difference": difference,
        "difference_ci95": [
            difference - margin(lower_t, upper_b),
            difference + margin(upper_t, lower_b),
        ],
        "ci_method": "paired Newcombe method 10",
        "exact_mcnemar_p": p_exact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("trained", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare_reports(
                json.loads(args.base.read_text()), json.loads(args.trained.read_text())
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
