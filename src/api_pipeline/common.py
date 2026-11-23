"""Small shared configuration and path helpers; no workflow or model imports."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

PINNED_VERSIONS = {"torch": "2.8.0", "transformers": "4.56.1", "peft": "0.18.1",
                   "accelerate": "1.12.0", "safetensors": "0.7.0"}


_SECRET = re.compile(r"sk-or-(?:v1-)?[A-Za-z0-9_-]{16,}|(?i:Bearer\s+\S+)")


class PipelineError(RuntimeError):
    pass


class SelectorOperationalError(PipelineError):
    """An exhausted selector request, never a student-policy/semantic failure."""

    def __init__(self, *, reason: str, attempts: int, stage: str):
        self.reason, self.attempts, self.stage = reason, attempts, stage
        super().__init__(f"selector request failed: {reason}; {attempts} HTTP attempts; stage={stage}")

    def public(self):
        return {"reason": self.reason, "attempts": self.attempts, "stage": self.stage}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if _SECRET.search(text):
        raise PipelineError("credential-shaped text cannot be saved in pipeline metadata")
    path.write_text(text)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PipelineError("duplicate configuration or receipt field")
            result[key] = value
        return result
    def nonfinite(value):
        raise PipelineError("nonfinite configuration or receipt value")
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise PipelineError("nonfinite configuration or receipt number")
        return number
    value = json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=nonfinite, parse_float=finite_float)
    if type(value) is not dict:
        raise PipelineError("configuration/receipt must be a JSON object")
    return value


def project_root():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src/api_pipeline").is_dir():
            return candidate
    raise PipelineError("cannot locate CoView project root from pyproject.toml and src/api_pipeline")
