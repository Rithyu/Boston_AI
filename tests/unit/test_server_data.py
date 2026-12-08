"""The server data layer (server/data): rows read from the fixture database and from report files. A value that was not
measured or not recorded comes back as None (shown as "not measured"), never as 0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from server.data import db, reports

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "wh026.db"


@pytest.fixture()
def repo():
    r = db.open_db(FIXTURE)
    yield r
    r.close()


def _run(repo):
    return db.runs(repo)[-1]["run_id"]


def test_run_info_states_mode_machine_and_condition(repo):
    info = db.run_info(repo, _run(repo))
    assert info["playback_mode"] in ("stepped", "realtime")
    assert info["machine"] is None or isinstance(info["machine"], str)
    assert info["condition"] is None or info["condition"].startswith(("controlled", "uncontrolled"))


def test_events_are_in_scene_seconds_and_carry_their_downstream_outcome(repo):
    run = _run(repo)
    t0 = db.scene_t0(repo, run, 5.0)
    evs = db.events(repo, run, t0)
    assert evs and all(-1.0 <= e["t_start"] <= e["t_end"] <= 61.0 for e in evs)
    assert {e["verdict"] for e in evs} <= {None, "supported", "unsupported", "uncertain"}
    assert all(isinstance(e["tracks"], list) for e in evs)


def test_hops_of_a_traced_event_have_no_time_on_the_first_hop(repo):
    run = _run(repo)
    eid, n = db.traced_events(repo, run)[0]
    hp = db.hops(repo, run, eid)
    assert len(hp) == n and hp[0]["ms_since_prev"] is None
    assert all(h["ms_since_prev"] is not None and h["ms_since_prev"] >= 0 for h in hp[1:])


def test_status_series_and_latest_status_agree(repo):
    run = _run(repo)
    series = db.status_series(repo, run, db.scene_t0(repo, run, 5.0))
    latest = db.agent_status(repo, run)
    assert {s["agent"] for s in series} == {a["agent"] for a in latest}


def _write(d: Path, name: str, data: dict) -> None:
    (d / name).write_text(json.dumps(data), encoding="utf-8")


def test_live_rows_leave_unrecorded_fields_as_none(tmp_path):
    _write(tmp_path, "live_stub_20260101-000000.json", {
        "mode": "live realtime 1x, YOLO + slow loop 'stub'", "perception": {}, "routing": {}, "config": {}})
    _write(tmp_path, "live_vlm_20260101-000001.json", {
        "mode": "live realtime 1x, YOLO + slow loop 'vlm'", "detector": {"device": "mps"},
        "perception": {"detect_batch_ms": {"p50": 80.0, "p99": 120.0}, "dropped_per_camera": {"a": 0, "b": 3}},
        "routing": {"latency_ms": {"local": {"n": 2, "p50": 3000.0, "p99": 4000.0}}},
        "routing_log": [{"backend": "local", "outcome": "ok", "latency_ms": 3000.0},
                        {"backend": "local", "outcome": "refused", "latency_ms": None}],
        "config": {"vlm_local_model": "m"}})
    stub, vlm = reports.live_rows(tmp_path)
    assert stub["device"] is None and stub["dropped_total"] is None and stub["detect_p50_ms"] is None
    assert stub["vlm_p50_ms"] is None and stub["local_model"] is None and stub["machine"] is None
    assert vlm["device"] == "mps" and vlm["dropped_total"] == 3 and vlm["local_model"] == "m"
    assert vlm["local_latencies_ms"] == [3000.0]
    assert vlm["decoded_total"] is None and stub["decoded_total"] is None  # not recorded: never a made-up 0


def test_live_rows_carry_the_decoded_total_the_dropped_frames_are_counted_against(tmp_path):
    _write(tmp_path, "live_vlm_20260101-000000.json", {
        "mode": "live realtime 1x, YOLO + slow loop 'vlm'",
        "perception": {"dropped_per_camera": {"a": 2, "b": 5}, "decoded_per_camera": {"a": 300, "b": 300}},
        "routing": {}, "config": {}})
    (row,) = reports.live_rows(tmp_path)
    assert row["dropped_total"] == 7 and row["decoded_total"] == 600
    assert sorted(row["dropped_per_camera"]) == ["a", "b"]  # the chart's camera count comes from these keys


def test_perception_and_bench_rows_without_figures_are_none(tmp_path):
    _write(tmp_path, "perception_stepped_cpu_20260101-000000.json", {"report": {"device": "cpu"}, "args": {}})
    _write(tmp_path, "vlm_bench_x_20260101-000000.json", {"model": "x", "summary": {}})
    (p,), (b,) = reports.perception_rows(tmp_path), reports.bench_rows(tmp_path)
    assert p["device"] == "cpu" and p["detect_p50_ms"] is None and p["images_per_s"] is None
    assert b["model"] == "x" and b["warm_p50_ms"] is None and b["n_ok"] is None
    assert reports.machines([p], [b]) == []


def test_a_run_that_has_stored_nothing_yet_starts_at_its_configured_scene_start(tmp_path, repo):
    """PLAY selects a new run at once; before its first row its clock origin is the configured t0_unix, which is what
    the first observation gives for a finished run."""
    import sqlite3

    copy = tmp_path / "copy.db"
    src = sqlite3.connect(f"file:{FIXTURE}?mode=ro", uri=True)
    dst = sqlite3.connect(copy)
    src.backup(dst)
    src.close()
    cols = [r[1] for r in dst.execute("PRAGMA table_info(runs)")]
    sel = ", ".join("'just_started'" if c == "run_id" else "NULL" if c == "ended_wall" else c for c in cols)
    dst.execute(f"INSERT INTO runs ({', '.join(cols)}) SELECT {sel} FROM runs LIMIT 1")
    dst.commit()
    dst.close()
    r = db.open_db(copy)
    try:
        cfg = json.loads(next(x for x in r.runs() if x["run_id"] == "just_started")["config_json"])
        assert db.scene_t0(r, "just_started", 5.0) == cfg["t0_unix"] == db.scene_t0(repo, _run(repo), 5.0)
    finally:
        r.close()
