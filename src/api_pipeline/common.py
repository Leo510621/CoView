"""Small shared configuration and path helpers; no workflow or model imports."""

from __future__ import annotations

import re

PINNED_VERSIONS = {
    "torch": "2.8.0",
    "transformers": "4.56.1",
    "peft": "0.18.1",
    "accelerate": "1.12.0",
    "safetensors": "0.7.0",
}


_SECRET = re.compile(r"sk-or-(?:v1-)?[A-Za-z0-9_-]{16,}|(?i:Bearer\s+\S+)")


class PipelineError(RuntimeError):
    pass


class SelectorOperationalError(PipelineError):
    """An exhausted selector request, never a student-policy/semantic failure."""

    def __init__(self, *, reason: str, attempts: int, stage: str):
        self.reason, self.attempts, self.stage = reason, attempts, stage
        super().__init__(
            f"selector request failed: {reason}; {attempts} HTTP attempts; stage={stage}"
        )

    def public(self):
        return {"reason": self.reason, "attempts": self.attempts, "stage": self.stage}
