"""Evidence selector transport for the local vLLM OpenAI-compatible server.

One dialect, one model, one price table. The client owns request shaping
(text plus base64 images), bounded retry, and truthful cost accounting from the
token counts the service reports.

Configuration keys (all read from ``selector_api`` in the method config):

    backend                  must be "local_vllm"; the hosted selector was removed
    model                    served model name, e.g. "qwen32b"
    base_url                 "http://127.0.0.1:8001/v1"
    max_concurrency          client-side in-flight request cap
    max_attempts             HTTP attempts per call
    timeout_s                per-attempt deadline
    max_new_tokens           total output ceiling
    reasoning_max_tokens     thinking budget, or None to disable thinking
    prompt_usd_per_million   billed input price
    completion_usd_per_million
"""

from __future__ import annotations

import base64
import http.client
import json
import re
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
import heapq
import itertools
from pathlib import Path

from PIL import Image
from typing import TypedDict

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_IMAGES = 8
_MAX_IMAGE_BYTES = 20 * 1024**2
_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
# Model Studio wraps JSON answers in a markdown fence; strip it before parsing.
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


class SelectorCall(TypedDict):
    """Exact shape of one recorded selector call.

    Downstream code stores and filters these records by key; a missing key used
    to surface only as a KeyError deep inside a live rollout. Every record is
    built by `_new_call`, so the key set is guaranteed complete.
    """

    stage: str
    backend: str
    folder: str
    attempt: int
    attempts: int
    status: str
    http_status: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    seconds: float


_BACKEND = "local_vllm"


def _new_call(stage, folder):
    """All fields present from the start; failures keep the same shape."""
    return SelectorCall(
        stage=str(stage),
        backend=_BACKEND,
        folder=str(folder),
        attempt=0,
        attempts=0,
        status="pending",
        http_status=0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
        seconds=0.0,
    )


class SelectorError(RuntimeError):
    """One selector call failed. ``retryable`` is decided before it is raised."""

    def __init__(self, reason, *, retryable=False, status=None, usage=None):
        self.reason, self.retryable, self.status = reason, retryable, status
        # A truncated or rejected reply still bills; keep its usage so the
        # ledger records the real charge instead of zero.
        self.usage = usage if isinstance(usage, dict) else None
        super().__init__(reason)


def _data_url(part):
    path = Path(part["image"]).resolve(strict=True)
    if path.stat().st_size > _MAX_IMAGE_BYTES:
        raise SelectorError("image_too_large")
    with Image.open(path) as image:
        kind, image_format = image.format, image.format
    if kind not in _MIME:
        raise SelectorError("unsupported_image_format:" + str(image_format))
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:" + _MIME[kind] + ";base64," + encoded}}


def _wire_messages(messages):
    """Convert the internal typed parts into OpenAI multimodal content."""
    rendered, images = [], 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            raise SelectorError("selector messages must use typed content parts")
        parts = []
        for part in content:
            kind = part.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "image":
                images += 1
                if images > _MAX_IMAGES:
                    raise SelectorError("too_many_images")
                parts.append(_data_url(part))
            else:
                raise SelectorError("unsupported_content_part:" + str(kind))
        rendered.append({"role": message["role"], "content": parts})
    if not images:
        raise SelectorError("selector call requires image evidence")
    return rendered


def _json_instruction(schema):
    return "Return one JSON object matching this schema.\nJSON Schema:\n" + json.dumps(
        schema, ensure_ascii=False, sort_keys=True, allow_nan=False
    )


def _is_local(config):
    return config.get("backend") == "local_vllm"


def build_payload(config, payload):
    """Turn a caller payload into the exact body this service accepts."""
    if not _is_local(config):
        raise SelectorError("selector backend must be local_vllm")
    schema = payload["response_format"]["json_schema"]["schema"]
    messages = _wire_messages(payload["messages"])
    messages[0]["content"].append({"type": "text", "text": _json_instruction(schema)})
    maximum = int(payload.get("max_tokens", config["max_new_tokens"]))
    body = {
        "model": config["model"],
        "messages": messages,
        "max_tokens": maximum,
        "temperature": 0,
        "top_p": 1,
        "stream": False,
    }
    # Local vLLM: grammar-constrained JSON via the same schema; no thinking flags.
    body["max_tokens"] = int(config["max_new_tokens"])
    body["response_format"] = deepcopy(payload["response_format"])
    return body


def _post(url, key, body, timeout):
    secure = url.startswith("https://")
    remainder = url[len("https://") :] if secure else url[len("http://") :]
    host, _, path = remainder.partition("/")
    path = "/" + path.strip("/") + "/chat/completions"
    factory = http.client.HTTPSConnection if secure else http.client.HTTPConnection
    connection = factory(host, timeout=timeout)
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={
                "Authorization": "Bearer " + (key or "local"),
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        return response.status, response.read()
    except (OSError, http.client.HTTPException) as error:
        # A timeout or dropped connection is a transport failure, not a
        # programming error: it must enter the retry path like a 503 does.
        raise SelectorError("transport_" + type(error).__name__, retryable=True) from None
    finally:
        connection.close()


def _decode(status, raw):
    """Return the message text of a completed chat call or raise SelectorError."""
    retryable = status in _RETRY_STATUS
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise SelectorError("invalid_response_json", retryable=retryable, status=status) from None
    if status != 200:
        detail = response.get("error") if isinstance(response, dict) else None
        raise SelectorError(
            "http_" + str(status) + (": " + str(detail) if detail else ""),
            retryable=retryable,
            status=status,
            usage=response.get("usage") if isinstance(response, dict) else None,
        )
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise SelectorError("invalid_choices", retryable=True, status=status)
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        # A truncated answer is a budget problem, not an outage: the caller
        # retries with a larger ceiling. It still bills, so keep the usage.
        raise SelectorError(
            "finish_reason_" + str(choice.get("finish_reason")),
            status=status,
            usage=response.get("usage"),
        )
    content = (choice.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise SelectorError(
            "empty_content", retryable=True, status=status, usage=response.get("usage")
        )
    cleaned = _FENCE.sub(r"\1", content)
    try:
        json.loads(cleaned)
    except ValueError:
        raise SelectorError(
            "content_not_json", retryable=True, status=status, usage=response.get("usage")
        ) from None
    # Normalise in place: every downstream consumer reads message.content.
    choice["message"]["content"] = cleaned
    return response


def _check_schema(response, schema):
    """Reject a reply that parses as JSON but does not match the request schema.

    The service is free to drift from the requested structure. Without this the
    failure surfaced only in parse_choice, outside the retry loop, and killed
    the stage instead of costing one more call.
    """
    if not isinstance(schema, dict):
        return
    from .selector_protocol import validate_schema

    content = response["choices"][0]["message"]["content"]
    try:
        validate_schema(json.loads(content), schema)
    except Exception as error:
        raise SelectorError(
            "schema_invalid: " + str(error)[:160],
            retryable=True,
            status=200,
            usage=response.get("usage"),
        ) from None


class _PrioritySlots:
    """Bounded in-flight calls; a lower priority value is admitted first, FIFO within a level."""

    def __init__(self, slots):
        self._free, self._waiting = int(slots), []
        self._order, self._condition = itertools.count(), threading.Condition()

    @contextmanager
    def acquire(self, priority=0):
        with self._condition:
            ticket = (priority, next(self._order))
            heapq.heappush(self._waiting, ticket)
            while self._free == 0 or self._waiting[0] != ticket:
                self._condition.wait()
            heapq.heappop(self._waiting)
            self._free -= 1
            self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._free += 1
                self._condition.notify_all()


class EvidenceClient:
    """Selector calls with bounded retry and exact cost accounting."""

    def __init__(self, config, root):
        self.config = dict(config)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.calls = []
        self._lock = threading.Lock()
        self._slots = _PrioritySlots(int(self.config.get("max_concurrency", 1)))
        self._key = None
        self._closed = False
        # Attribute surface used by multi_region_helper; set by the worker.
        self.semantic_quality_gate = True
        self.geometry_profile = None
        self.region_max_attempts = self.config.get("max_attempts", 3)
        self.local_evidence_mode = "tiles_v3"
        self.multi_region_options = {}
        self.enforce_note_word_limit = False
        if not _is_local(self.config):
            raise SelectorError(
                "selector backend must be local_vllm; the hosted selector was removed"
            )
        self.backend = _BACKEND
        self.metadata = {
            "backend": "local_vllm_openai",
            "model": self.config["model"],
            "base_url": self.config["base_url"],
            "price_usd_per_million": {
                "prompt": self.config["prompt_usd_per_million"],
                "completion": self.config["completion_usd_per_million"],
            },
        }

    # -- credential -------------------------------------------------------
    def start(self):
        if self._closed:
            raise SelectorError("selector is closed")
        if self._key is None:
            self._key = "local"
        return dict(self.metadata)

    # -- cost -------------------------------------------------------------
    def _cost(self, usage):
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        return (
            prompt * self.config["prompt_usd_per_million"]
            + completion * self.config["completion_usd_per_million"]
        ) / 1e6

    # -- transport --------------------------------------------------------
    def _call_folder(self, stage):
        with self._lock:
            self._folder_serial = getattr(self, "_folder_serial", len(self.calls)) + 1
            number = self._folder_serial
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(stage))[:120] or "selector"
        folder = self.root / "calls" / f"{number:05d}-{safe}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def complete_with_record(self, stage, payload, priority=0):
        """Send one selector call; return (response, record).

        ``priority`` only orders admission when calls wait for a slot
        (lower first); the request body and retries are unchanged.
        """
        self.start()
        # A truncated reply is recoverable: retry with a larger ceiling instead
        # of killing the stage. The service does not enforce maxLength in the
        # decoding grammar, so an unbounded think block can exhaust any budget.
        config = dict(self.config)
        body = json.dumps(
            build_payload(config, payload), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        attempts = int(self.config.get("max_attempts", 3))
        timeout = float(self.config.get("timeout_s", 180.0))
        schema = ((payload.get("response_format") or {}).get("json_schema") or {}).get("schema")
        folder = self._call_folder(stage)
        record = _new_call(stage, folder.relative_to(self.root))
        record["backend"] = self.backend
        started = time.perf_counter()
        with self._slots.acquire(priority):
            for attempt in range(1, attempts + 1):
                record["attempts"] = record["attempt"] = attempt
                try:
                    status, raw = _post(self.config["base_url"], self._key, body, timeout)
                    response = _decode(status, raw)
                    _check_schema(response, schema)
                    break
                except SelectorError as error:
                    record["last_error"] = error.reason
                    if error.reason.startswith("finish_reason_length") and attempt < attempts:
                        config["max_new_tokens"] = min(config["max_new_tokens"] * 2, 32768)
                        body = json.dumps(
                            build_payload(config, payload), ensure_ascii=False, allow_nan=False
                        ).encode("utf-8")
                        record["escalated_max_tokens"] = config["max_new_tokens"]
                        continue
                    if error.usage:
                        record.update(
                            prompt_tokens=error.usage.get("prompt_tokens") or 0,
                            completion_tokens=error.usage.get("completion_tokens") or 0,
                            cost_usd=self._cost(error.usage),
                        )
                    if not error.retryable or attempt == attempts:
                        try:
                            (folder / "failed-response.json").write_text(
                                json.dumps(
                                    {
                                        "reason": error.reason,
                                        "status": error.status,
                                        "http_status": error.status,
                                    },
                                    indent=2,
                                )
                                + "\n",
                                encoding="utf-8",
                            )
                        except OSError:
                            pass
                        # Record failures too: without them a stage that dies on
                        # one truncated answer leaves no trace in the ledger.
                        record.update(
                            status="failed",
                            http_status=error.status or 0,
                            seconds=time.perf_counter() - started,
                            reason=error.reason,
                            retryable=error.retryable,
                        )
                        with self._lock:
                            self.calls.append(record)
                        self.save_usage(record)
                        raise
                    time.sleep(min(30.0, 3.0 * 2 ** (attempt - 1)))
        (folder / "response.json").write_text(
            json.dumps(response, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        usage = response.get("usage") or {}
        record.update(
            status="ok",
            http_status=status,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=self._cost(usage),
            seconds=time.perf_counter() - started,
        )
        with self._lock:
            self.calls.append(record)
        self.save_usage(record)
        return response, record

    def complete(self, stage, payload):
        return self.complete_with_record(stage, payload)[0]

    # -- accounting -------------------------------------------------------
    def save_usage(self, record=None):
        if record is not None:
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            with (self.root / "calls.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        with self._lock:
            total = sum(call.get("cost_usd") or 0.0 for call in self.calls)
            calls = len(self.calls)
        (self.root / "usage.json").write_text(
            json.dumps(
                {"calls": calls, "cost_usd": round(total, 6), "model": self.config["model"]},
                indent=2,
            )
            + "\n"
        )

    def close(self):
        self._closed, self._key = True, None
