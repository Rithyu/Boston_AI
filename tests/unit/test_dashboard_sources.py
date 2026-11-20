"""The results view's readers: provenance labels, not-measured handling, and table arithmetic from files."""

from __future__ import annotations

from pathlib import Path

from dashboard import sources as src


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
    assert src.first_requests(r) == 4
    assert src.calls_per_s(src.answered_latency_ms(r, "local")) == 1000 / 8000
    assert src.calls_per_s(src.answered_latency_ms(r, "cloud")) is None  # not measured, never 0


def test_phases_and_reported_rate_are_read_verbatim(tmp_path):
    p = tmp_path / "PROGRESS.md"
    p.write_text("## Phase 4: VLM and routing (2026-11-20). Status: accepted\n"
                 "## Phase 2: Trigger (2026-11-19/20). Status: steps 1-4 complete, awaiting review\n"
                 "free tier: about 0.17/s (reported ~10 requests per minute; not measured)\n", encoding="utf-8")
    assert src.phases(p) == [{"phase": "Phase 4: VLM and routing", "status": "accepted"},
                             {"phase": "Phase 2: Trigger", "status": "steps 1-4 complete, awaiting review"}]
    assert src.reported_cloud_rpm(p) == 10
    p.write_text("nothing here", encoding="utf-8")
    assert src.reported_cloud_rpm(p) is None


def test_tests_summary_reads_the_newest_junit_file(tmp_path):
    assert src.tests_summary(tmp_path) is None
    (tmp_path / "pytest_1.xml").write_text(
        '<testsuites><testsuite name="pytest" errors="0" failures="1" skipped="2" tests="10" '
        'timestamp="2026-11-20T12:00:00"/></testsuites>', encoding="utf-8")
    t = src.tests_summary(tmp_path)
    assert t["tests"] == 10 and t["failures"] == 1 and t["skipped"] == 2 and t["source"] == "pytest_1.xml"
