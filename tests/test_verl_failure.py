import json
from api_pipeline.common import SelectorOperationalError
from coview_verl.failure import classify_failure, record_worker_failure, record_stage_failure


def test_only_typed_transient_errors_retry():
    for reason in ("timeout", "transport_error", "request_deadline", "http_429", "http_503"):
        error = SelectorOperationalError(reason=reason, attempts=3, stage="selection")
        assert classify_failure(error)["retry_class"] == "transient_network"
    for reason in ("http_401", "http_402", "http_403"):
        assert (
            classify_failure(
                SelectorOperationalError(reason=reason, attempts=1, stage="selection")
            )["retry_class"]
            == "permanent_auth"
        )
    for reason in ("invalid_response_json", "length", "provider_error", "http_400"):
        assert (
            classify_failure(
                SelectorOperationalError(reason=reason, attempts=3, stage="selection")
            )["retry_class"]
            == "code_or_unknown"
        )
    assert classify_failure(OSError("disk full"))["retry_class"] == "code_or_unknown"
    assert classify_failure(RuntimeError("timeout text"))["retry_class"] == "code_or_unknown"


def test_driver_uses_only_its_worker_receipt(tmp_path):
    error = SelectorOperationalError(reason="timeout", attempts=3, stage="selection")
    record_worker_failure(tmp_path, 123, error, 7, tmp_path / "selector")
    row = record_stage_failure(tmp_path, 123, RuntimeError("Ray wrapper"))
    assert row["retry_class"] == "transient_network"
    assert row["global_step"] == 7
    row = record_stage_failure(tmp_path, 124, RuntimeError("new code error"))
    assert row["retry_class"] == "code_or_unknown"
    assert json.loads((tmp_path / "stage-failure.json").read_text())["driver_pid"] == 124
