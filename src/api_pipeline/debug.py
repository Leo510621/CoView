"""Opt-in, durable stage traces. Never feed diagnostics back into model prompts."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import wraps
import base64
import fcntl
import io
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import uuid

import numpy as np
from PIL import Image

_active = ContextVar("coview_debug_trace", default=None)
_scope = ContextVar("coview_debug_scope", default={})
_secret = re.compile(r"sk-or-(?:v1-)?[A-Za-z0-9_-]{16,}|(?i:Bearer\s+\S+)")
_private_fields = {
    "authorization",
    "api_key",
    "api-key",
    "x-api-key",
    "password",
    "secret",
    "access_token",
    "headers",
}


def current_scope():
    """Copy application identifiers without exposing mutable context state."""
    return dict(_scope.get())


def safe(value, *, trace=None):
    """Retain actual scalar I/O and save decoded images as immutable PNG files."""
    trace = trace if trace is not None else _active.get()
    if isinstance(value, str):
        if value.startswith("data:image/") and ";base64," in value:
            media_type, encoded = value.split(";base64,", 1)
            try:
                body = base64.b64decode(encoded, validate=True)
                with Image.open(io.BytesIO(body)) as source:
                    pixels = np.array(
                        source if source.mode in ("L", "RGB", "RGBA") else source.convert("RGB")
                    )
            except Exception as exc:
                return {
                    "encoding": "invalid_image",
                    "media_type": media_type[5:],
                    "error_type": type(exc).__name__,
                }
            result = safe(pixels, trace=trace)
            return {**result, "source_encoding": media_type[5:], "source_bytes": len(body)}
        return _secret.sub("[REDACTED]", value)
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"nonfinite": str(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return safe(value.item(), trace=trace)
    if isinstance(value, Image.Image):
        return safe(np.array(value), trace=trace)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: safe(getattr(value, field.name), trace=trace) for field in fields(value)
        }
    if isinstance(value, np.ndarray):
        if trace is None:
            return {"recording": "disabled", "shape": list(value.shape), "dtype": str(value.dtype)}
        return trace.array_artifact(value)
    if isinstance(value, Exception):
        result = {"error_type": type(value).__name__, "message": safe(str(value), trace=trace)}
        if hasattr(value, "violation_count"):
            result.update(
                violation_count=value.violation_count,
                violations=safe(value.violations, trace=trace),
            )
        return result
    if isinstance(value, Mapping):
        return {
            str(k): "[REDACTED]" if str(k).lower() in _private_fields else safe(v, trace=trace)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [safe(v, trace=trace) for v in value]
    return {"type": getattr(value, "__name__", type(value).__name__)}


class Trace:
    def __init__(self, root: Path, execution_mode="live", *, capture_tensors=True):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.execution_mode = execution_mode
        if type(capture_tensors) is not bool:
            raise ValueError("capture_tensors must be boolean")
        self.capture_tensors = capture_tensors
        self.sequence = 0
        self._thread_lock = threading.RLock()

    def array_artifact(self, value):
        array = np.asarray(value)
        image = array.dtype == np.uint8 and (
            array.ndim == 2 or array.ndim == 3 and array.shape[-1] in (3, 4)
        )
        if not image and not self.capture_tensors:
            return {
                "recording": "tensor_capture_disabled",
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "preview": safe(array.reshape(-1)[:8].tolist(), trace=self),
            }
        array = np.array(array, copy=True)
        directory = self.root / "artifacts"
        directory.mkdir(exist_ok=True)
        fd, name = tempfile.mkstemp(
            dir=directory,
            prefix="image-" if image else "array-",
            suffix=".png" if image else ".npy",
        )
        path = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                if image:
                    Image.fromarray(array).save(stream, format="PNG")
                else:
                    np.save(stream, array, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            path.chmod(0o400)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return {
            "artifact": str(path),
            "encoding": "png" if image else "npy",
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "bytes": path.stat().st_size,
        }

    def emit(self, tag, status="ok", **fields):
        if not re.fullmatch(r"debug_[a-z0-9_]+", tag):
            raise ValueError("invalid debug marker")
        serialization_error = None
        try:
            values = safe({**_scope.get(), **fields}, trace=self)
        except Exception as exc:
            serialization_error = exc
            status = "error"
            values = {
                "trace_recording_error": type(exc).__name__,
                "error": _secret.sub("[REDACTED]", str(exc)),
            }
        with self._thread_lock, (self.root / ".debug.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                self.sequence += 1
                row = {
                    **values,
                    "marker": "[" + tag + "]",
                    "tag": tag,
                    "status": status,
                    "sequence": self.sequence,
                    "event_id": uuid.uuid4().hex,
                    "pid": os.getpid(),
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "execution_mode": self.execution_mode,
                }
                encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
                with (self.root / "debug.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(encoded + "\n")
                with (self.root / "debug.log").open("a", encoding="utf-8") as stream:
                    stream.write(row["marker"] + " " + encoded + "\n")
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        if serialization_error is not None:
            raise serialization_error


@contextmanager
def tracing(trace):
    token = _active.set(trace)
    try:
        yield trace
    finally:
        _active.reset(token)


@contextmanager
def scope(**values):
    token = _scope.set({**_scope.get(), **values})
    try:
        yield
    finally:
        _scope.reset(token)


def emit(tag, status="ok", **fields):
    trace = _active.get()
    if trace is not None:
        trace.emit(tag, status, **fields)


def require(tag, checks, **fields):
    checks = {key: bool(value) for key, value in checks.items()}
    passed = all(checks.values()) and bool(checks)
    emit(tag, "pass" if passed else "fail", checks=checks, **fields)
    if not passed:
        raise ValueError(tag + ": " + ", ".join(k for k, v in checks.items() if not v))


def traced(tag, rp):
    def decorate(function):
        signature = inspect.signature(function)

        def begin(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            emit(tag, "start", rp=rp, input=dict(bound.arguments))
            return time.perf_counter()

        def failure(exc, started):
            details = {}
            if hasattr(exc, "violation_count"):
                details = {
                    "violation_count": exc.violation_count,
                    "violations": list(exc.violations),
                }
            emit(
                tag,
                "error",
                rp=rp,
                error_type=type(exc).__name__,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                **details,
            )

        if inspect.iscoroutinefunction(function):

            @wraps(function)
            async def asynchronous(*args, **kwargs):
                if _active.get() is None:
                    return await function(*args, **kwargs)
                started = begin(args, kwargs)
                try:
                    result = await function(*args, **kwargs)
                except Exception as exc:
                    failure(exc, started)
                    raise
                emit(
                    tag,
                    "ok",
                    rp=rp,
                    output=result,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )
                return result

            return asynchronous

        @wraps(function)
        def wrapped(*args, **kwargs):
            if _active.get() is None:
                return function(*args, **kwargs)
            started = begin(args, kwargs)
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                failure(exc, started)
                raise
            emit(tag, "ok", rp=rp, output=result, elapsed_ms=(time.perf_counter() - started) * 1000)
            return result

        return wrapped

    return decorate
