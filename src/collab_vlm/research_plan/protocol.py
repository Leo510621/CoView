"""Closed episode/request values and the human-gated probability reward.

Image paths are validated as text here; construction and request parsing never
open images. ``option_probabilities`` accepts complete option-label *summed*
log-likelihoods, not means of token log-probabilities.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


BUDGET_BLOCKS = MappingProxyType({"1/8": 32, "1/4": 64, "3/8": 96, "1/2": 128})
BUDGET_TIERS = tuple(BUDGET_BLOCKS)
GRID = 16
CONTRACT_FIELDS = (
    "local_observation",
    "local_evidence",
    "missing_information",
    "collaborator",
    "request",
    "budget",
)
# ``local_evidence`` is the only non-string contract field: the small policy
# draws its own local evidence rectangle on the shared 16x16 grid. Its size is
# deliberately independent of ``budget``; the budget governs only how much of
# the collaborator image is transmitted back. The local region is never
# transmitted, so it carries no communication cost.
REGION_FIELDS = ("x", "y", "w", "h")
CONDITIONS = ("original", "replace_local", "replace_cross_case", "replace_same_case")
_OPTION_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}\Z")


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be nonempty stripped text")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{name} contains a control character")
    if any(marker in value for marker in ("<|", "|>", "<image>")):
        raise ValueError(f"{name} contains a model control-token marker")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("annotation object keys must be strings")
        return MappingProxyType({key: _freeze_json(child) for key, child in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(child) for child in value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("annotations must contain finite JSON values")


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(child) for child in value]
    return value


MAX_REGION_SIDE = GRID // 2  # keeps a disjoint same-shape donor always placeable


@dataclass(frozen=True)
class GridRegion:
    """A policy-drawn rectangle on the shared 16x16 grid, in whole cells.

    The action space is deliberately *decoupled*: each field has its own fixed
    range and no field constrains another, so a small policy never has to
    satisfy joint integer arithmetic such as ``x + w <= 16``. ``x`` and ``y``
    name the preferred top-left corner in 0..15 and are slid inward when the
    requested size would overhang the frame, which preserves the requested
    size exactly. Sizes run 1..8 per side, so an equally shaped donor always
    fits elsewhere for the local-replacement control.

    Sliding is part of the action semantics, not a repair of an invalid action:
    every value in range maps to exactly one legal rectangle. The values the
    policy actually emitted are retained in ``requested`` for logging.
    """

    x: int
    y: int
    w: int
    h: int
    requested: tuple = ()

    def __post_init__(self) -> None:
        for name in REGION_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) is not int:
                raise ValueError("local_evidence " + name + " must be a whole number of grid cells")
        if not 1 <= self.w <= GRID or not 1 <= self.h <= GRID:
            raise ValueError("local_evidence w and h must each be between 1 and " + str(GRID))
        # A disjoint same-shape donor exists iff the region leaves room beside
        # or below itself. The advertised schema (w<=16, h<=8) sits entirely
        # inside this set, so a schema-following policy is never rejected; a
        # tall region is accepted too whenever it is narrow enough.
        if self.w > MAX_REGION_SIDE and self.h > MAX_REGION_SIDE:
            raise ValueError(
                "local_evidence must have width or height of at most "
                + str(MAX_REGION_SIDE)
                + " cells so a same-size donor fits"
            )
        if not 0 <= self.x <= GRID - 1 or not 0 <= self.y <= GRID - 1:
            raise ValueError("local_evidence x and y must each be between 0 and " + str(GRID - 1))
        # No post-hoc movement or resizing. A box that is out of bounds, or
        # that leaves no same-size non-overlapping donor at its chosen
        # position, is a VIOLATION. It is never slid to an edge or shrunk
        # and then reported back as the policy's own action.
        if self.x + self.w > GRID or self.y + self.h > GRID:
            raise ValueError("local_evidence runs outside the 16x16 grid")
        if not (
            (self.x >= self.w)
            or (GRID - self.x - self.w >= self.w)
            or (self.y >= self.h)
            or (GRID - self.y - self.h >= self.h)
        ):
            raise ValueError(
                "local_evidence leaves no same-size non-overlapping donor at this position"
            )
        if not self.requested:
            object.__setattr__(self, "requested", (self.x, self.y, self.w, self.h))

    @classmethod
    def from_dict(cls, value: Any) -> GridRegion:
        if not isinstance(value, Mapping) or set(value) != set(REGION_FIELDS):
            raise ValueError("local_evidence must be an object with exactly x, y, w, h")
        for name in REGION_FIELDS:
            if isinstance(value[name], bool) or type(value[name]) is not int:
                raise ValueError("local_evidence " + name + " must be a whole number of grid cells")
        return cls(**{name: int(value[name]) for name in REGION_FIELDS})

    def as_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in REGION_FIELDS}

    @property
    def blocks(self) -> int:
        return self.w * self.h

    @property
    def cells(self) -> tuple[int, ...]:
        return tuple(
            row * GRID + column
            for row in range(self.y, self.y + self.h)
            for column in range(self.x, self.x + self.w)
        )

    def disjoint(self, other: GridRegion) -> bool:
        return (
            self.x + self.w <= other.x
            or other.x + other.w <= self.x
            or self.y + self.h <= other.y
            or other.y + other.h <= self.y
        )


class ContractValidationError(ValueError):
    """All independently detectable contract violations, with an explicit count."""

    def __init__(self, violations: Iterable[str]):
        self.violations = tuple(violations)
        if not self.violations or any(
            type(value) is not str or not value for value in self.violations
        ):
            raise ValueError("contract violations must be nonempty error messages")
        self.count = len(self.violations)
        super().__init__("; ".join(self.violations))


def _contract_violations(
    value: Mapping[str, Any],
    collaborator_ids: Sequence[str] | None = None,
    *,
    fields: Sequence[str] = CONTRACT_FIELDS,
    kind: str = "contract",
) -> list[str]:
    """Count missing/extra fields and invalid present fields independently.

    Each present field contributes at most one field error. Duplicate JSON
    occurrences are collected separately. The selected rule supplies the actual
    fields, so intentionally omitted descriptions/budgets are never missing.
    """
    errors = ["missing " + kind + " field: " + name for name in fields if name not in value]
    errors.extend(
        "unexpected " + kind + " field: " + name for name in sorted(set(value) - set(fields))
    )
    for name in fields:
        if name not in value:
            continue
        if name == "local_evidence":
            try:
                GridRegion.from_dict(value[name])
            except ValueError as error:
                errors.append(str(error))
            continue
        try:
            _text(value[name], name)
        except ValueError as error:
            errors.append(str(error))
            continue
        if name == "budget" and value[name] not in BUDGET_BLOCKS:
            errors.append("budget must be one of 1/8, 1/4, 3/8, 1/2")
        if (
            name == "collaborator"
            and collaborator_ids is not None
            and value[name] not in collaborator_ids
        ):
            errors.append("contract selects an unavailable collaborator")
    return errors


def _read_contract_object(text: str, kind: str) -> tuple[dict[str, Any], list[str]]:
    if type(text) is not str:
        raise ContractValidationError([kind + " must be raw JSON text"])
    errors: list[str] = []

    def collect_object(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, child in pairs:
            if key in value:
                errors.append("duplicate JSON field: " + key)
            value[key] = child
        return value

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    try:
        value = json.loads(
            text,
            object_pairs_hook=collect_object,
            parse_constant=_reject_constant,
            parse_float=finite_float,
        )
    except (TypeError, ValueError) as exc:
        # Syntax/nonfinite JSON cannot be safely inspected as a contract.
        raise ContractValidationError([kind + " must be one valid finite JSON object"]) from exc
    if type(value) is not dict:
        raise ContractValidationError([kind + " must be one JSON object"])
    return value, errors


@dataclass(frozen=True)
class RequestRule:
    """Explicit request ablations with an unchanged five-field default protocol."""

    include_missing_information: bool = True
    include_view_descriptions: bool = True
    include_request: bool = True
    include_local_evidence: bool = True
    fixed_budget: str | None = None
    revise_after_retrieval: bool = False

    def __post_init__(self) -> None:
        for name in (
            "include_missing_information",
            "include_view_descriptions",
            "include_request",
            "include_local_evidence",
            "revise_after_retrieval",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + " must be a boolean")
        if self.fixed_budget is not None and (
            type(self.fixed_budget) is not str or self.fixed_budget not in BUDGET_BLOCKS
        ):
            raise ValueError("fixed_budget must be one of the four budget tiers or None")

    @property
    def contract_fields(self) -> tuple[str, ...]:
        omitted = set()
        if not self.include_missing_information:
            omitted.add("missing_information")
        if not self.include_request:
            omitted.add("request")
        if not self.include_local_evidence:
            omitted.add("local_evidence")
        if self.fixed_budget is not None:
            omitted.add("budget")
        return tuple(name for name in CONTRACT_FIELDS if name not in omitted)

    @property
    def revision_fields(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in self.contract_fields
            if name in {"local_observation", "missing_information", "request"}
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "include_missing_information": self.include_missing_information,
            "include_view_descriptions": self.include_view_descriptions,
            "include_request": self.include_request,
            "include_local_evidence": self.include_local_evidence,
            "fixed_budget": self.fixed_budget,
            "revise_after_retrieval": self.revise_after_retrieval,
        }


@dataclass(frozen=True)
class Contract:
    local_observation: str
    missing_information: str | None
    collaborator: str
    request: str | None
    budget: str
    local_evidence: GridRegion | None = None
    request_rule: RequestRule = RequestRule()

    def __post_init__(self) -> None:
        if not isinstance(self.request_rule, RequestRule):
            raise ValueError("request_rule must be RequestRule")
        if self.local_evidence is not None and not isinstance(self.local_evidence, GridRegion):
            object.__setattr__(self, "local_evidence", GridRegion.from_dict(self.local_evidence))
        fields = self.request_rule.contract_fields
        values = {name: getattr(self, name) for name in fields}
        if "local_evidence" in values and isinstance(values["local_evidence"], GridRegion):
            values["local_evidence"] = values["local_evidence"].as_dict()
        errors = _contract_violations(values, fields=fields)
        for name in ("missing_information", "request", "local_evidence"):
            if name not in fields and getattr(self, name) is not None:
                errors.append(name + " must be absent under this request rule")
        if self.request_rule.fixed_budget is not None:
            try:
                _text(self.budget, "budget")
            except ValueError as error:
                errors.append(str(error))
            else:
                if self.budget not in BUDGET_BLOCKS:
                    errors.append("budget must be one of 1/8, 1/4, 3/8, 1/2")
                elif self.budget != self.request_rule.fixed_budget:
                    errors.append("budget differs from the fixed request-rule tier")
        if errors:
            raise ContractValidationError(errors)

    @classmethod
    def parse(
        cls,
        text: str,
        collaborator_ids: Sequence[str] | None = None,
        *,
        rule: RequestRule = RequestRule(),
    ) -> Contract:
        if not isinstance(rule, RequestRule):
            raise ValueError("rule must be RequestRule")
        value, errors = _read_contract_object(text, "contract")
        errors.extend(_contract_violations(value, collaborator_ids, fields=rule.contract_fields))
        if errors:
            raise ContractValidationError(errors)
        region = value.get("local_evidence")
        return cls(
            local_observation=value["local_observation"],
            missing_information=value.get("missing_information"),
            collaborator=value["collaborator"],
            request=value.get("request"),
            budget=rule.fixed_budget if rule.fixed_budget is not None else value["budget"],
            local_evidence=None if region is None else GridRegion.from_dict(region),
            request_rule=rule,
        )

    def as_dict(self) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in self.request_rule.contract_fields}
        if isinstance(values.get("local_evidence"), GridRegion):
            values["local_evidence"] = values["local_evidence"].as_dict()
        return values

    def revise(self, text: str) -> Contract:
        """Apply only the visible descriptive fields after an opt-in retrieval.

        Collaborator and budget remain committed; neither can appear in the
        revision JSON. Omitted descriptions cannot be restored by a revision.
        """
        if not self.request_rule.revise_after_retrieval:
            raise ValueError("contract revision requires its explicit request-rule ablation")
        value, errors = _read_contract_object(text, "revision")
        errors.extend(
            _contract_violations(value, fields=self.request_rule.revision_fields, kind="revision")
        )
        if errors:
            raise ContractValidationError(errors)
        return Contract(
            local_observation=value["local_observation"],
            missing_information=value.get("missing_information"),
            collaborator=self.collaborator,
            request=value.get("request"),
            budget=self.budget,
            local_evidence=self.local_evidence,
            request_rule=self.request_rule,
        )

    @property
    def block_count(self) -> int:
        """Remote blocks transmitted for answering; the local region is local."""
        return BUDGET_BLOCKS[self.budget]


@dataclass(frozen=True)
class Collaborator:
    id: str
    description: str
    image: str

    def __post_init__(self) -> None:
        for name in ("id", "description", "image"):
            _text(getattr(self, name), f"collaborator {name}")

    def as_dict(self) -> dict[str, str]:
        return {"id": self.id, "description": self.description, "image": self.image}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Collaborator:
        if not isinstance(value, Mapping) or set(value) != {
            "id",
            "description",
            "image",
        }:
            raise ValueError("collaborator must have exactly id, description, image")
        return cls(**dict(value))


@dataclass(frozen=True)
class Episode:
    episode_id: str
    question: str
    local_image: str
    collaborators: tuple[Collaborator, ...]
    options: Mapping[str, str]
    answer: str
    source_group: str
    split: str = "train"
    annotations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "episode_id",
            "question",
            "local_image",
            "answer",
            "source_group",
            "split",
        ):
            _text(getattr(self, name), name)
        if not isinstance(self.collaborators, (tuple, list)) or not self.collaborators:
            raise ValueError("episode requires at least one collaborator")
        collaborators = tuple(self.collaborators)
        if any(not isinstance(value, Collaborator) for value in collaborators):
            raise ValueError("collaborators must be Collaborator values")
        ids = [value.id for value in collaborators]
        if len(ids) != len(set(ids)):
            raise ValueError("collaborator IDs must be unique")
        if not isinstance(self.options, Mapping) or len(self.options) < 2:
            raise ValueError("episode must have at least two answer options")
        options: dict[str, str] = {}
        for label, text in self.options.items():
            _text(label, "option label")
            if _OPTION_LABEL.fullmatch(label) is None:
                raise ValueError("option labels must be short ASCII identifiers")
            options[label] = _text(text, "option text")
        labels = list(options)
        if any(a != b and b.startswith(a) for a in labels for b in labels):
            raise ValueError("option labels must not be prefixes of other labels")
        if len(set(options.values())) != len(options):
            raise ValueError("option texts must be distinct")
        if self.answer not in options:
            raise ValueError("answer must be a supplied option label")
        if not isinstance(self.annotations, Mapping):
            raise ValueError("annotations must be a JSON object")
        object.__setattr__(self, "collaborators", collaborators)
        object.__setattr__(self, "options", MappingProxyType(options))
        object.__setattr__(self, "annotations", _freeze_json(self.annotations))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Episode:
        required = {
            "episode_id",
            "question",
            "local_image",
            "collaborators",
            "options",
            "answer",
            "source_group",
        }
        optional = {"split", "annotations"}
        if (
            not isinstance(value, Mapping)
            or not required <= set(value)
            or set(value) - required - optional
        ):
            raise ValueError("episode fields differ from the research-plan schema")
        raw = dict(value)
        if not isinstance(raw["collaborators"], (list, tuple)):
            raise ValueError("collaborators must be an array")
        raw["collaborators"] = tuple(
            Collaborator.from_dict(child) for child in raw["collaborators"]
        )
        return cls(**raw)

    def as_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "question": self.question,
            "local_image": self.local_image,
            "collaborators": [value.as_dict() for value in self.collaborators],
            "options": dict(self.options),
            "answer": self.answer,
            "source_group": self.source_group,
            "split": self.split,
            "annotations": _plain_json(self.annotations),
        }

    def __deepcopy__(self, memo: dict[int, Any]) -> Episode:
        # All descendants are immutable; MappingProxyType itself is not picklable.
        return self


@dataclass(frozen=True)
class RewardWeights:
    answer: float = 1.0
    collaboration: float = 1.0  # PDF reference value. Configs override this;
    # the effective value is recorded per run.
    communication: float = 0.05
    format: float = 0.1

    def __post_init__(self) -> None:
        for name in ("answer", "collaboration", "communication", "format"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("reward weights must be finite nonnegative numbers")
            object.__setattr__(self, name, float(value))

    def as_dict(self) -> dict[str, float]:
        return {
            name: getattr(self, name)
            for name in ("answer", "collaboration", "communication", "format")
        }


@dataclass(frozen=True)
class RewardRule:
    """Explicit reward ablations; evidence collection always keeps all controls.

    The default keeps all PDF controls and the correctness multiplier. Omitting
    one control changes only the maximum in Jswap; disabling ``require_correct``
    removes only the correctness multiplier on the collaboration term. The
    human necessity gate always applies, including under these ablations.
    """

    active_controls: tuple[str, ...] = CONDITIONS[1:]
    require_correct: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.active_controls, (tuple, list)):
            raise ValueError("active_controls must be a nonempty control array")
        controls = tuple(self.active_controls)
        if (
            not controls
            or any(type(name) is not str or name not in CONDITIONS[1:] for name in controls)
            or len(set(controls)) != len(controls)
        ):
            raise ValueError("active_controls must contain unique named replacement controls")
        if type(self.require_correct) is not bool:
            raise ValueError("require_correct must be a boolean")
        object.__setattr__(
            self, "active_controls", tuple(name for name in CONDITIONS[1:] if name in controls)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "active_controls": list(self.active_controls),
            "require_correct": self.require_correct,
        }


def option_probabilities(log_likelihoods: Mapping[str, float]) -> dict[str, float]:
    """Normalize summed option-label log-likelihoods with a stable softmax."""
    if not isinstance(log_likelihoods, Mapping) or len(log_likelihoods) < 2:
        raise ValueError("score every answer choice before normalization")
    checked: dict[str, float] = {}
    for label, value in log_likelihoods.items():
        _text(label, "option score label")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("option log-likelihoods must be finite numbers")
        checked[label] = float(value)
    offset = max(checked.values())
    numerators = {label: math.exp(value - offset) for label, value in checked.items()}
    denominator = math.fsum(numerators.values())
    return {label: value / denominator for label, value in numerators.items()}


CONTRAST_TAU = 2.0  # logit scale; Delta=1.1 (3x odds) -> J ~ 0.50
CONTRAST_EPS = 1e-5  # clamp; bounds noise amplification near p -> 0 or 1


def _logit(p, eps=CONTRAST_EPS):
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


SIGNED_CONTRAST_METRICS = {
    "signed_linear": "linear",  # Historical alias for maximum control probability.
    "signed_linear_max": "linear",
    "signed_linear_mean": "linear_mean",
    "signed_linear_min": "linear_min",
}
CONTRAST_METRICS = ("linear", "tanh_logit", "linear_mean", "linear_min")
DEFAULT_CONTRAST_METRIC = "linear"  # PDF reference; D-1 is opt-in by name


def collaboration_contrast(
    original, competitors, *, tau=CONTRAST_TAU, eps=CONTRAST_EPS, metric=DEFAULT_CONTRAST_METRIC
):
    """Score the fixed answer against the configured replacement baseline."""
    metric = SIGNED_CONTRAST_METRICS.get(metric, metric)
    if not competitors:
        raise ValueError("collaboration contrast requires at least one control reading")
    for name, value in (("original", original), *competitors.items()):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError("contrast input " + str(name) + " must be a probability in [0,1]")
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("contrast tau must be finite and positive")
    if metric not in CONTRAST_METRICS:
        raise ValueError(f"unsupported contrast metric: {metric}")
    if metric == "linear_mean":
        binding = None
        baseline = math.fsum(competitors.values()) / len(competitors)
    else:
        select_control = min if metric == "linear_min" else max
        binding = select_control(competitors, key=competitors.get)
        baseline = competitors[binding]
    delta = _logit(original, eps) - _logit(baseline, eps)
    linear = original - baseline
    # Both forms are reported on every call so the linear reference stays
    # comparable across versions regardless of which one drives the reward.
    return {
        "value": math.tanh(delta / tau) if metric == "tanh_logit" else linear,
        "metric_selected": metric,
        "baseline_probability": baseline,
        "linear_value": linear,
        "tanh_logit_value": math.tanh(delta / tau),
        "delta_logit": delta,
        "odds_ratio": math.exp(delta) if abs(delta) < 700 else None,
        "binding_condition": binding,
        "binding_probability": baseline if binding is not None else None,
        "original_probability": original,
        "linear_difference": linear,
        "tau": tau,
        "epsilon": eps,
    }


def normalize_needs_collaboration(value: Any) -> bool:
    """Validate an explicit human necessity label without truthiness coercion.

    JSON booleans and the exact integers 0/1 are accepted. Strings, floats,
    missing labels, and inferred defaults must never enable a reward bonus.
    """
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    raise ValueError("needs_collaboration must be an explicit human label: boolean or integer 0/1")


def partner_gated_contrast(contrast: float, partner_matches: bool | None) -> float:
    """Only a positive collaboration bonus requires the labeled partner."""
    return min(contrast, 0.0) if partner_matches is False else contrast


def measured_planner_channel(reward):
    """Read the configured *unweighted* credit after necessity and correctness gates."""
    if reward.get("contrast_metric") not in SIGNED_CONTRAST_METRICS:
        raise ValueError("active collaboration requires a signed linear contrast")
    source = reward.get("planner_credit", "replacement")
    if source not in ("replacement", "no_remote"):
        raise ValueError(f"unknown planner credit source: {source}")
    key = "Jswap" if source == "replacement" else "D_no_remote"
    delta = reward.get(key)
    if type(delta) not in (float, int) or not math.isfinite(delta):
        raise ValueError(f"active {key} requires a measured finite number")
    return partner_gated_contrast(float(delta), reward.get("partner_matches")), (
        "measured_signed_linear" if source == "replacement" else "measured_no_remote"
    )


def calculate_reward(
    selected_answer: str | None,
    target: str,
    probabilities: Mapping[str, Mapping[str, float]] | None,
    budget: str | Contract | None,
    format_violations: int = 0,
    weights: RewardWeights = RewardWeights(),
    *,
    rule: RewardRule = RewardRule(),
    needs_collaboration: bool | int | None = None,
    counterfactual_status: str | None = None,
    actual_remote_blocks: int | None = None,
    official_partner: str | None = None,
    requested_partner: str | None = None,
    contrast_metric: str = DEFAULT_CONTRAST_METRIC,
    planner_credit: str = "replacement",
    no_remote_probability: float | None = None,
) -> dict[str, Any]:
    """Compute the probability reward with an explicit human necessity gate.

    Conditions must be ``original``, ``replace_local``, ``replace_cross_case``,
    and ``replace_same_case``. Each contains the same normalized option mapping.
    Use ``probabilities=None`` only for an invalid/unavailable answer; a correct
    answer without all four readings is rejected rather than silently rewarded.
    ``budget=None`` is reserved for rejected malformed contracts. Valid contracts
    require an explicit human ``needs_collaboration`` label. A false label zeros
    only the collaboration bonus, including under correctness ablations; the
    probability readings, answer reward, and penalties remain unchanged.

    A caller may explicitly pass ``counterfactual_status="skipped_wrong_answer"``
    with ``probabilities=None`` after observing an incorrect answer. This shortcut
    is valid only when correctness gating is enabled: the collaboration term is
    then identically zero, so no replacement readings are needed. Its ``Jswap``
    is ``None`` to distinguish an unmeasured contrast from a measured zero.
    """
    _text(target, "target")
    if selected_answer is not None and type(selected_answer) is not str:
        raise ValueError("selected_answer must be a string or None")
    if type(format_violations) is not int or format_violations < 0:
        raise ValueError("format_violations must be a nonnegative integer")
    if not isinstance(weights, RewardWeights):
        raise ValueError("weights must be RewardWeights")
    if not isinstance(rule, RewardRule):
        raise ValueError("rule must be RewardRule")
    tier = budget.budget if isinstance(budget, Contract) else budget
    if tier is None:
        if format_violations == 0:
            raise ValueError("only malformed contracts may omit a budget")
        if selected_answer is not None or probabilities is not None:
            raise ValueError("malformed contracts may receive only format penalties")
        blocks = 0
    else:
        if type(tier) is not str or tier not in BUDGET_BLOCKS:
            raise ValueError("budget must be one of the four research-plan tiers")
        blocks = BUDGET_BLOCKS[tier]
    if actual_remote_blocks is not None:
        if type(actual_remote_blocks) is not int or actual_remote_blocks != blocks:
            raise ValueError("actual remote block count must match the committed budget")
        blocks = actual_remote_blocks
    necessity = (
        None
        if tier is None and needs_collaboration is None
        else normalize_needs_collaboration(needs_collaboration)
    )
    if isinstance(budget, Contract):
        requested_partner = budget.collaborator
    partner_matches = None
    if official_partner is not None and tier is not None:
        if not isinstance(requested_partner, str) or not requested_partner:
            raise ValueError("a labeled partner requires the actual requested collaborator")
        partner_matches = requested_partner == official_partner
    signed = contrast_metric in SIGNED_CONTRAST_METRICS
    if planner_credit not in ("replacement", "no_remote") or (
        planner_credit == "no_remote" and not signed
    ):
        raise ValueError("no_remote planner credit requires a signed linear contrast")
    correct = selected_answer == target
    if counterfactual_status not in (None, "skipped_wrong_answer"):
        raise ValueError("counterfactual_status must be None or skipped_wrong_answer")
    skipped_wrong_answer = counterfactual_status == "skipped_wrong_answer"
    if skipped_wrong_answer:
        if not rule.require_correct:
            raise ValueError("wrong-answer counterfactual skips require correctness gating")
        if tier is None or selected_answer is None or correct:
            raise ValueError(
                "wrong-answer counterfactual skips require an incorrect answer and valid budget"
            )
        if probabilities is not None:
            raise ValueError("skipped counterfactuals must not supply probability readings")
    selected_probabilities: dict[str, float] = {}
    jswap = None
    contrast = None
    if probabilities is None:
        if correct:
            raise ValueError("a correct answer requires all four probability readings")
    else:
        if not isinstance(probabilities, Mapping) or set(probabilities) != set(CONDITIONS):
            raise ValueError("exactly four named probability conditions are required")
        labels: set[str] | None = None
        for name in CONDITIONS:
            mapping = probabilities[name]
            if not isinstance(mapping, Mapping) or len(mapping) < 2:
                raise ValueError("each condition must score every answer option")
            if labels is None:
                labels = set(mapping)
            elif set(mapping) != labels:
                raise ValueError("all conditions must score the same answer options")
            values = list(mapping.values())
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
                for value in values
            ):
                raise ValueError("probabilities must be finite numbers in [0,1]")
            if not math.isclose(math.fsum(values), 1.0, rel_tol=1e-7, abs_tol=1e-7):
                raise ValueError("option probabilities must sum to one in every condition")
            if target not in mapping:
                raise ValueError("target must be a supplied option")
            if selected_answer in mapping:
                selected_probabilities[name] = float(mapping[selected_answer])
        if selected_probabilities:
            contrast = collaboration_contrast(
                selected_probabilities["original"],
                {name: selected_probabilities[name] for name in rule.active_controls},
                metric=contrast_metric,
            )
            jswap = contrast["value"]
    answer_reward = weights.answer * float(correct)
    correctness_gate = correct or not rule.require_correct
    decision_delta = None
    if no_remote_probability is not None:
        if (
            planner_credit != "no_remote"
            or type(no_remote_probability) not in (int, float)
            or not 0 <= no_remote_probability <= 1
            or "original" not in selected_probabilities
        ):
            raise ValueError("a no-remote comparison requires two measured target probabilities")
        decision_delta = selected_probabilities["original"] - no_remote_probability
    if planner_credit == "no_remote" and necessity and correctness_gate and decision_delta is None:
        raise ValueError("active no-remote planner credit requires its local-only reading")
    planner_signal = decision_delta if planner_credit == "no_remote" else jswap
    ungated_collaboration_reward = (
        0.0
        if planner_signal is None
        else weights.collaboration
        * float(correctness_gate)
        * (planner_signal if signed else max(planner_signal, 0.0))
    )
    collaboration_gate = None if necessity is None else int(necessity)
    collaboration_bonus_eligible = (
        tier is not None and necessity is True and correctness_gate and partner_matches is not False
    )
    collaboration_reward = (
        partner_gated_contrast(ungated_collaboration_reward, partner_matches)
        if necessity is True
        else 0.0
    )
    communication_penalty = weights.communication * blocks / 256.0
    format_penalty = weights.format * format_violations
    components = (
        answer_reward,
        collaboration_reward,
        -communication_penalty,
        -format_penalty,
    )
    if any(not math.isfinite(value) for value in components):
        raise ValueError("weighted reward components must remain finite")
    try:
        total = math.fsum(components)
    except OverflowError as exc:
        raise ValueError("total reward must remain finite") from exc
    if not math.isfinite(total):
        raise ValueError("total reward must remain finite")
    return {
        "reward": total,
        "total": total,
        "answer_reward": answer_reward,
        "collaboration_reward": collaboration_reward,
        "reward_gate_policy": (
            "human_needs_collaboration_and_unique_partner_v2"
            if partner_matches is not None
            else "human_needs_collaboration_v1"
        ),
        "official_partner": official_partner,
        "requested_partner": requested_partner,
        "partner_matches": partner_matches,
        "needs_collaboration": necessity,
        "collaboration_gate": collaboration_gate,
        "collaboration_bonus_eligible": collaboration_bonus_eligible,
        "ungated_collaboration_reward": ungated_collaboration_reward,
        "communication_penalty": communication_penalty,
        "format_penalty": format_penalty,
        "Jswap": jswap,
        "contrast_metric": contrast_metric,
        "collaboration_contrast": contrast,
        **(
            {
                "planner_credit": planner_credit,
                "S_no_remote": no_remote_probability,
                "D_no_remote": decision_delta,
            }
            if planner_credit == "no_remote"
            else {}
        ),
        "counterfactual_status": (
            "skipped_wrong_answer"
            if skipped_wrong_answer
            else "computed"
            if probabilities is not None
            else "unavailable"
        ),
        "selected_answer": selected_answer,
        "answer_correct": correct,
        "format_violations": format_violations,
        "budget": tier,
        "remote_blocks": blocks,
        "probabilities": selected_probabilities,
        "S0": selected_probabilities.get("original"),
        "S1": selected_probabilities.get("replace_local"),
        "S2": selected_probabilities.get("replace_cross_case"),
        "S3": selected_probabilities.get("replace_same_case"),
        "skip_reason": "valid_incorrect_answer" if skipped_wrong_answer else None,
        "scored": bool(selected_probabilities),
        "weights": weights.as_dict(),
        "rule": {**rule.as_dict(), "positive_part": False} if signed else rule.as_dict(),
        **({"signed_contrast": True} if signed else {}),
    }


def invalid_contract_reward(
    format_violations: int = 1,
    weights: RewardWeights = RewardWeights(),
    *,
    rule: RewardRule = RewardRule(),
    needs_collaboration: bool | int | None = None,
) -> dict[str, Any]:
    if type(format_violations) is not int or format_violations < 1:
        raise ValueError("an invalid contract must have at least one format violation")
    return calculate_reward(
        None,
        "__unavailable__",
        None,
        None,
        format_violations,
        weights,
        rule=rule,
        needs_collaboration=needs_collaboration,
    )
