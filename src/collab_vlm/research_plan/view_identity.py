"""One public view-identity resolver shared by planner, answer and selectors.

Only the public local view ID is ever projected. Episode annotations also carry
the gold answer, the necessity label and other private fields, so the whole
mapping is never handed to a prompt builder. A missing or conflicting identity
is reported, never inferred from the question text, the gold answer or the
collaborator list.
"""
from __future__ import annotations

from collections.abc import Mapping

CANONICAL_FIELD = "local_view_id"
LEGACY_FIELD = "local_view"


class ViewIdentityError(ValueError):
    """The episode does not carry one usable public local-view identity."""


def _candidate(annotations, name):
    value = annotations.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ViewIdentityError("%s must be a nonempty string" % name)
    return value.strip()


def local_view_id(episode) -> str:
    """The episode's own public view ID. No inference, no silent default.

    ``local_view_id`` is canonical; the older ``local_view`` key is accepted
    only when it agrees. Disagreement is an error rather than a precedence
    rule, because the wrong identity silently misdirects every request.
    """
    annotations = getattr(episode, "annotations", None)
    if not isinstance(annotations, Mapping):
        raise ViewIdentityError("episode annotations must be a mapping")
    canonical = _candidate(annotations, CANONICAL_FIELD)
    legacy = _candidate(annotations, LEGACY_FIELD)
    if canonical is None and legacy is None:
        raise ViewIdentityError(
            "episode carries no public local view identity; it cannot be "
            "inferred from the question, gold answer or collaborator IDs")
    if canonical is not None and legacy is not None and canonical != legacy:
        raise ViewIdentityError("local_view_id and local_view disagree: %r vs %r"
                                % (canonical, legacy))
    identity = canonical if canonical is not None else legacy
    collaborators = {view.id for view in getattr(episode, "collaborators", ())}
    if identity in collaborators:
        raise ViewIdentityError("local view identity collides with a collaborator ID")
    return identity


def identity_record(episode) -> dict:
    """Public provenance for logs: which key supplied the identity."""
    annotations = getattr(episode, "annotations", {})
    annotations = annotations if isinstance(annotations, Mapping) else {}
    return {"local_view_id": local_view_id(episode),
            "source_field": CANONICAL_FIELD if _candidate(annotations, CANONICAL_FIELD)
                            else LEGACY_FIELD,
            "projected_fields": [CANONICAL_FIELD],
            "private_annotations_projected": False}
