"""Report readers behind the API: provenance labels, not-measured handling, and table arithmetic from files.
Moved from test_dashboard_sources.py with server/data/sources.py (D-060); the tests of functions removed with the
Streamlit results view (phases, tests_summary, first_requests, calls_per_s, answered_latency_ms) went with them."""

from __future__ import annotations

from pathlib import Path

from server.data import sources as src


def report(data, name="live_vlm_x.json"):
    return src.Report(Path(name), data)


def test_condition_label_comes_from_the_report():
    assert report({"condition": {"controlled": True}}).condition == "controlled"
    assert report({"condition": {"controlled": False, "interfering": ["brave", "code"]}}).condition == \
        "uncontrolled (brave, code running)"
    assert "predates TESTING.md 4a" in report({}).condition


def test_suspend_status_is_none_when_not_recorded():
    assert report({}).suspend_ok is None
    assert report({"suspend": {"run_invalid": False}}).suspend_ok is True
    assert report({"suspend": {"run_invalid": True}}).suspend_ok is False


def row(event, priority, outcome, backend="local", latency_ms=None):
    return {"event_id": event, "priority": priority, "outcome": outcome, "backend": backend, "latency_ms": latency_ms}


def test_priority_table_counts_distinct_events_answered_vs_sent():
    r = report({"routing_log": [row("a", 1, "failed", "cloud"), row("a", 1, "ok", latency_ms=7000.0),
                                row("b", 5, "refused"), row("c", 5, "evicted"), row("d", 3, "ok", latency_ms=9000.0)]})
    assert src.priority_table(r) == [{"priority": 1, "answered": 1, "sent": 1}, {"priority": 3, "answered": 1, "sent": 1},
                                     {"priority": 5, "answered": 0, "sent": 2}]
