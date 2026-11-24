"""Private explicit necessity labels used by reward calculation, never prompts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path

from .protocol import normalize_needs_collaboration


LABEL_FIELD = "needs_collaboration"
GATE_POLICY = "explicit_dataset_needs_collaboration_v2"


def episode_needs_collaboration(episode):
    """Read an explicit dataset label; missing labels are never guessed."""
    annotations = episode.annotations
    if LABEL_FIELD not in annotations:
        raise ValueError(
            f"episode {episode.episode_id!r} is missing human label "
            "annotations.needs_collaboration (boolean or integer 0/1); "
            "supply it in the episode manifest or collaboration_labels file"
        )
    try:
        return normalize_needs_collaboration(annotations[LABEL_FIELD])
    except ValueError as error:
        raise ValueError(f"episode {episode.episode_id!r}: {error}") from error


def unique_official_partner(episode):
    """Return the private, explicitly labeled partner for this offered menu.

    Older manifests include an additional per-candidate official flag. Use
    their label only if both sources agree. Unlabeled or ambiguous episodes
    retain evidence-based credit under the original rule.
    """
    partner = episode.annotations.get("official_partner")
    if not isinstance(partner, str) or partner not in {view.id for view in episode.collaborators}:
        return None
    labels = episode.annotations.get("candidate_labels")
    if labels is not None:
        if not isinstance(labels, (list, tuple)) or any(
            not isinstance(row, Mapping) for row in labels
        ):
            return None
        if [row.get("id") for row in labels if row.get("is_official") is True] != [partner]:
            return None
    return partner


def require_collaboration_labels(episodes):
    """Check selected reward-bearing samples before model or helper work."""
    labels = {episode.episode_id: episode_needs_collaboration(episode) for episode in episodes}
    return {
        "reward_gate_policy": GATE_POLICY,
        "label_field": "annotations." + LABEL_FIELD,
        "labeled_episodes": len(labels),
        "needs_collaboration_count": sum(labels.values()),
        "does_not_need_collaboration_count": len(labels) - sum(labels.values()),
        "labels": labels,
        "labels_visible_to_model": False,
        "semantic_necessity_verified": False,
    }


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate human-label field or episode ID: " + name)
        result[name] = value
    return result


def apply_collaboration_labels(episodes, path):
    """Overlay a private JSON sidecar by episode ID without changing sources.

    Accept either {episode_id: 0/1} or a list of objects containing episode_id,
    needs_collaboration and optionally the exact question for identity checking.
    Embedded and sidecar labels must agree. Partial coverage is allowed for
    unused donor/SFT records; every selected reward-bearing episode is checked
    separately by require_collaboration_labels.
    """
    episodes = list(episodes)
    if path is None:
        # Validate labels that are present without requiring labels for SFT-only
        # data or replacement donors that never receive their own reward.
        for episode in episodes:
            if LABEL_FIELD in episode.annotations:
                episode_needs_collaboration(episode)
        return episodes
    path = Path(path).expanduser().resolve(strict=True)
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    labels, questions = {}, {}
    if isinstance(value, Mapping):
        labels = dict(value)
    elif isinstance(value, list):
        for row in value:
            if (
                not isinstance(row, Mapping)
                or not {"episode_id", LABEL_FIELD} <= set(row)
                or set(row) - {"episode_id", LABEL_FIELD, "question"}
            ):
                raise ValueError("human-label rows require episode_id and needs_collaboration")
            identity = row["episode_id"]
            if not isinstance(identity, str) or not identity.strip() or identity in labels:
                raise ValueError("human-label episode IDs must be nonempty and unique")
            labels[identity] = row[LABEL_FIELD]
            if "question" in row:
                questions[identity] = row["question"]
    else:
        raise ValueError("human-label file must be an episode-ID mapping or row list")
    if not labels or any(
        not isinstance(identity, str) or not identity.strip() for identity in labels
    ):
        raise ValueError("human-label file must contain nonempty episode IDs")
    by_id = {episode.episode_id: episode for episode in episodes}
    if set(labels) - set(by_id):
        raise ValueError(
            "human-label file contains unknown episode IDs: "
            + ", ".join(sorted(set(labels) - set(by_id)))
        )
    normalized = {
        identity: normalize_needs_collaboration(label) for identity, label in labels.items()
    }
    for identity, question in questions.items():
        if question != by_id[identity].question:
            raise ValueError("human-label question does not match episode " + identity)
    result = []
    for episode in episodes:
        if episode.episode_id not in normalized:
            if LABEL_FIELD in episode.annotations:
                episode_needs_collaboration(episode)
            result.append(episode)
            continue
        label = normalized[episode.episode_id]
        if LABEL_FIELD in episode.annotations and episode_needs_collaboration(episode) != label:
            raise ValueError(
                "conflicting embedded and sidecar human labels for " + episode.episode_id
            )
        annotations = dict(episode.annotations)
        annotations.update({LABEL_FIELD: label, "collaboration_label_file": str(path)})
        result.append(replace(episode, annotations=annotations))
    return result
