"""Read-only episode loading with paths resolved at the manifest boundary."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from PIL import Image
from .protocol import Episode


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate episode field: " + key)
        result[key] = value
    return result


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    result = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected an object")
        result.append(row)
    return result


def load_episodes(path: str | Path, *, check_images: bool = True,
                  collaboration_labels: str | Path | None = None) -> list[Episode]:
    path = Path(path).resolve()
    episodes = []
    for row in read_jsonl(path):
        # Resolve paths at the manifest boundary; workers never depend on cwd.
        row = dict(row)
        row["local_image"] = str((path.parent / row["local_image"]).resolve())
        row["collaborators"] = [
            {**view, "image": str((path.parent / view["image"]).resolve())}
            for view in row["collaborators"]
        ]
        episode = Episode.from_dict(row)
        if check_images:
            for image in [episode.local_image] + [
                v.image for v in episode.collaborators
            ]:
                with Image.open(image) as decoded:
                    decoded.verify()
        episodes.append(episode)
    if not episodes:
        raise ValueError("episode manifest is empty")
    ids = [e.episode_id for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("episode IDs must be unique across every split")
    from .collaboration_labels import apply_collaboration_labels
    return apply_collaboration_labels(episodes, collaboration_labels)
