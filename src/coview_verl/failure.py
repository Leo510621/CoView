"""Typed, secret-free failure receipts for the campaign supervisor."""

from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path


def classify_failure(error):
    from api_pipeline.common import SelectorOperationalError

    if not isinstance(error, SelectorOperationalError):
        return {"retry_class": "code_or_unknown", "selector_reason": None}
    reason = error.reason
    if reason in {"http_401", "http_402", "http_403"}:
        kind = "permanent_auth"
    elif reason in {
        "timeout",
        "transport_error",
        "request_deadline",
        "http_408",
        "http_425",
        "http_429",
    } or (reason.startswith("http_") and reason[5:].isdigit() and 500 <= int(reason[5:]) <= 599):
        kind = "transient_network"
    else:
        kind = "code_or_unknown"
    return {"retry_class": kind, "selector_reason": reason}


def write_failure_receipt(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def record_worker_failure(root, driver_pid, error, global_step, selector_archive):
    receipt = {
        "at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "driver_pid": driver_pid,
        "worker_pid": os.getpid(),
        "global_step": global_step,
        "error_type": type(error).__name__,
        "selector_archive": str(selector_archive),
        **classify_failure(error),
    }
    write_failure_receipt(Path(root) / f"worker-failure-driver-{driver_pid}.json", receipt)
    return receipt


def record_stage_failure(root, driver_pid, error):
    path = Path(root) / f"worker-failure-driver-{driver_pid}.json"
    receipt = json.loads(path.read_text()) if path.is_file() else None
    if not receipt or receipt.get("driver_pid") != driver_pid:
        receipt = {
            "driver_pid": driver_pid,
            "worker_pid": None,
            "global_step": None,
            "error_type": type(error).__name__,
            "retry_class": "code_or_unknown",
            "selector_reason": None,
        }
    receipt["at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    write_failure_receipt(Path(root) / "stage-failure.json", receipt)
    return receipt
