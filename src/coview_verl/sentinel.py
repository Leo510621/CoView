"""Few-shot leakage sentinel: how often the planner picks the example's collaborator.

The planner prompt's few-shot example hard-codes "collaborator":"UAV1". If the
policy copies the example instead of reading the scene, its UAV1 rate on
collaboration questions rises above what the labels and the offered menus
support. Population: VAL questions whose label needs collaboration.

  measured rate   = picks of UAV1 / questions where the planner picked any collaborator
  label base rate = questions whose official partner is UAV1 / labelled questions
  menu base rate  = mean over questions of [UAV1 offered] / menu size
                    (what a planner choosing uniformly from its menu would give)
"""

from collections import Counter


EXAMPLE_COLLABORATOR = "UAV1"


def _needs_collaboration(row):
    value = row["annotations"]["needs_collaboration"]
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise ValueError("needs_collaboration must be boolean or 0/1: " + row["episode_id"])


def _choice(trajectory):
    extra = trajectory["extra"]
    if not extra.get("contract_valid"):
        return None  # invalid contract: no readable choice
    value = (extra.get("contract") or {}).get("collaborator")
    return value if isinstance(value, str) and value != "NONE" else "NONE"


def collaborator_sentinel(manifest, trajectories, example=EXAMPLE_COLLABORATOR):
    """Measured and base rates over one validation pass (one trajectory per question)."""
    by_id = {row["episode_id"]: row for row in manifest}
    chosen = {t["episode_id"]: _choice(t) for t in trajectories}
    questions = [row for row in manifest if _needs_collaboration(row)]
    labels = [row["annotations"].get("official_partner") for row in questions]
    labelled = [label for label in labels if isinstance(label, str)]
    menus = [[view["id"] for view in row["collaborators"]] for row in questions]
    picks = [chosen.get(row["episode_id"]) for row in questions]
    named = [p for p in picks if p not in (None, "NONE")]
    correct = sum(
        p == row["annotations"].get("official_partner")
        for p, row in zip(picks, questions)
        if p not in (None, "NONE")
    )

    def count(values):
        return dict(sorted(Counter(values).items()))

    metrics = {
        "collaboration_questions": len(questions),
        "picked_a_collaborator": len(named),
        "picked_none": sum(p == "NONE" for p in picks),
        "invalid_contract": sum(p is None for p in picks),
        "example_collaborator_rate": (named.count(example) / len(named)) if named else float("nan"),
        "example_collaborator_label_base_rate": (labelled.count(example) / len(labelled))
        if labelled
        else float("nan"),
        "example_collaborator_menu_base_rate": (
            sum((example in m) / len(m) for m in menus) / len(menus)
        )
        if menus
        else float("nan"),
        "example_collaborator_offered_rate": (sum(example in m for m in menus) / len(menus))
        if menus
        else float("nan"),
        "picked_official_partner_rate": (correct / len(named)) if named else float("nan"),
    }
    base = metrics["example_collaborator_label_base_rate"]
    metrics["example_collaborator_rate_over_label_base"] = (
        metrics["example_collaborator_rate"] / base if named and base else float("nan")
    )
    unknown = sorted(set(chosen) - set(by_id))
    if unknown:
        raise ValueError("validation trajectories outside the manifest: " + ", ".join(unknown[:3]))
    return {
        "example_collaborator": example,
        "metrics": metrics,
        "picks": count(p if p is not None else "INVALID" for p in picks),
        "labels": count(label if label is not None else "UNLABELLED" for label in labels),
        "menu_sizes": count(len(m) for m in menus),
    }
