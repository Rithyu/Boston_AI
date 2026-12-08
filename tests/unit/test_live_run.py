"""Run-report helpers: which model answered, outcomes by priority, latency with None for not measured."""

from __future__ import annotations

from evaluation.live_run import by_priority, latency_by_backend, models_used
from infrastructure.orchestrator import RoutingLogRow


def row(backend, outcome, priority=1, model=None, latency_ms=None):
    return RoutingLogRow(event_id="e", decision_id="d", request_id="r", backend=backend, reason_code="x", reason="x",
                         priority=priority, request_wall_unix=1.0, frames=1, outcome=outcome, model=model,
                         latency_ms=latency_ms)


def test_models_used_counts_only_answered_calls_with_the_reported_model():
    log = [row("cloud", "ok", model="gemini-3.7-flash-001", latency_ms=1200.0),
           row("cloud", "failed", model="gemini-flash-latest"), row("local", "ok", model="moondream:1.8b", latency_ms=7000.0),
           row("local", "refused", priority=5)]
    assert models_used(log) == {"cloud:gemini-3.7-flash-001": 1, "local:moondream:1.8b": 1}
    assert by_priority(log) == {"p1 failed": 1, "p1 ok": 2, "p5 refused": 1}


def test_latency_is_none_when_no_call_was_answered():
    lat = latency_by_backend([row("local", "ok", latency_ms=7000.0), row("cloud", "failed")])
    assert lat["local"]["n"] == 1 and lat["local"]["p50"] == 7000.0
    assert lat["cloud"] == {"n": 0, "p50": None, "p99": None}


# The live report must say which detector produced its timings. Found while building the Performance page: reports
# from `main.py live --device mps` recorded only the config default (detector_device 'cpu').

def test_detector_profile_records_the_device_actually_used():
    from types import SimpleNamespace

    from evaluation.live_run import detector_profile

    prof = detector_profile(SimpleNamespace(device="mps", imgsz=640, conf=0.25, weights_name="yolo11n.pt"))
    assert (prof["device"], prof["imgsz"], prof["conf"], prof["weights"]) == ("mps", 640, 0.25, "yolo11n.pt")


def test_detector_profile_unknown_fields_are_none_not_zero():
    from types import SimpleNamespace

    from evaluation.live_run import detector_profile

    prof = detector_profile(SimpleNamespace())
    assert prof["device"] is None and prof["imgsz"] is None and prof["weights"] is None
