"""The JSON API (server/app.py) on the committed fixture database: every endpoint answers, missing values stay null,
and every failure is a JSON error, never a traceback. The fixture has no incidents and the test needs no frames."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from server.app import create_app

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "wh026.db"


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)


@pytest.fixture()
def run(client):
    meta = client.get("/api/meta").json()
    assert meta["db"] == "wh026.db" and meta["default_run"]
    return meta["default_run"]


def test_run_states_mode_machine_condition_and_counts(client, run):
    r = client.get(f"/api/runs/{run}").json()
    assert r["playback_mode"] in ("stepped", "realtime")
    assert r["condition"] is None or r["condition"].startswith(("controlled", "uncontrolled"))
    assert r["counts"]["events"] > 0 and r["counts"]["incidents"] == 0
    assert len(r["cameras"]) == 4 and r["src_size"] == [1280, 720]


def test_every_run_endpoint_answers(client, run):
    for path in ("events", "incidents", "overlays", "map", "agents", "routing", "traces"):
        res = client.get(f"/api/runs/{run}/{path}")
        assert res.status_code == 200, (path, res.text)


def test_event_detail_keeps_unmeasured_values_null(client, run):
    events = client.get(f"/api/runs/{run}/events").json()
    e = events[0]
    d = client.get(f"/api/runs/{run}/events/{e['event_id']}").json()
    assert d["event"]["event_id"] == e["event_id"]
    assert d["routing"] and d["hops"][0]["ms_since_prev"] is None
    for r in d["reasoning"]:  # the fixture's slow loop is the stub: a model latency it did not measure stays null
        assert r["latency_ms"] is None or r["latency_ms"] >= 0


def test_unknown_run_and_event_are_json_404(client, run):
    res = client.get("/api/runs/nope/events")
    assert res.status_code == 404 and res.json()["type"] == "http"
    res = client.get(f"/api/runs/{run}/events/ffffffffffffffffffffffffffffffff")
    assert res.status_code == 404 and "no event" in res.json()["error"]


def test_chat_on_a_missing_camera_is_no_records_without_a_model(client, run):
    res = client.post(f"/api/runs/{run}/chat", json={"question": "What happened on camera 7?"}).json()
    assert res["no_records"] is True and res["model_called"] is False
    assert res["cited"] == [] and res["rows"] == []
    assert "No records match" in res["answer"]


def test_chat_with_rows_shows_its_sql_and_rows(client, run):
    res = client.post(f"/api/runs/{run}/chat", json={"question": "What happened on camera 2?"}).json()
    assert res["no_records"] is False and res["model_called"] is False
    assert res["rows"] and res["sql"] and set(res["cited"]) <= set(res["retrieved"])


def test_reports_answer_with_lists_even_when_there_are_none(tmp_path, monkeypatch):
    monkeypatch.setenv("VS_DATA_ROOT", str(tmp_path))
    c = TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    for kind in ("perception", "live", "bench", "triage"):
        assert c.get(f"/api/reports/{kind}").json() == []
    assert c.get("/api/reports/score").json() is None
    assert c.get("/api/reports/nope").status_code == 404


def test_no_database_is_a_clear_503(tmp_path):
    c = TestClient(create_app(tmp_path / "missing.db", web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    meta = c.get("/api/meta").json()
    assert meta["db"] is None and meta["runs"] == [] and "precompute" in meta["problem"]
    res = c.get("/api/runs/x/events")
    assert res.status_code == 503 and "precompute" in res.json()["error"]


def test_a_corrupt_database_is_a_json_error_not_a_traceback(tmp_path):
    bad = tmp_path / "corrupt.db"
    bad.write_bytes(b"this is not a sqlite database" * 100)
    c = TestClient(create_app(bad, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    res = c.get("/api/meta")
    assert res.status_code == 500
    body = res.json()
    assert body["type"] and "Traceback" not in res.text


def test_spa_fallback_serves_index_for_client_routes(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    c = TestClient(create_app(FIXTURE, web_dist=dist))
    assert "id=root" in c.get("/incidents/abc").text
    assert c.get("/../../etc/passwd").status_code in (200, 404)  # never a file outside dist
    assert "root:" not in c.get("/../../etc/passwd").text


def test_an_unknown_api_path_is_a_json_404_not_the_app_page(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    c = TestClient(create_app(FIXTURE, web_dist=dist))
    res = c.get("/api/runs/x/no-such-thing")
    assert res.status_code == 404 and res.json()["type"] == "http" and "id=root" not in res.text


def test_floor_plane_tracks_reach_the_map_overlays_and_events(tmp_path):
    import shutil
    import sqlite3

    from database.sqlite_repository import SqliteRepository

    db = tmp_path / "copy.db"
    src = sqlite3.connect(FIXTURE)
    dst = sqlite3.connect(db)
    src.backup(dst)
    src.close()
    dst.close()
    repo = SqliteRepository(db)
    run_id = repo.latest_run()
    tid, = repo.con.execute("SELECT track_id FROM event_objects o JOIN events e ON e.event_id=o.event_id "
                            "WHERE e.run_id=? LIMIT 1", (run_id,)).fetchone()
    repo.put_artifact(run_id, "ground_tracks", {
        "summary": {"global_tracks": 1}, "identity_status": "tentative",
        "global_tracks": [{"gid": "G7", "label": "person", "identity_status": "tentative", "cameras": [tid.split(":")[0]],
                           "members": [{"track_id": tid}], "path": [[0.0, 1.0, 2.0]]}]})
    repo.close()
    c = TestClient(create_app(db, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    m = c.get(f"/api/runs/{run_id}/map").json()
    assert m["global_tracks"][0]["gid"] == "G7" and m["global_tracks"][0]["identity_status"] == "tentative"
    ev = [e for e in c.get(f"/api/runs/{run_id}/events").json() if tid in e["tracks"]]
    assert ev and all(e["global_ids"] == ["G7"] for e in ev)
    cam, num = tid.rsplit(":", 1)
    rows = [r for frame in c.get(f"/api/runs/{run_id}/overlays").json()[cam].values() for r in frame if r[0] == int(num)]
    assert rows and all(r[7] == "G7" for r in rows)
    shutil.rmtree(tmp_path / "no-dist", ignore_errors=True)


def test_a_run_without_floor_plane_tracks_says_so_with_null(client, run):
    m = client.get(f"/api/runs/{run}/map").json()
    assert m["global_tracks"] is None and m["ground_summary"] is None


def test_detector_named_from_artifact_then_recording_meta(tmp_path, monkeypatch):
    """The status bar's detector (D-065): the run artifact's own record first; for older runs the recording's
    meta.json, where no setting means yolo11n.pt; None when nothing records it (shown as "not recorded")."""
    import json as _json

    from server.data import db as dbmod

    assert dbmod._detector({"detector": "yoloe-11s-wh026.pt"}, {}, "pipeline_x") == "yoloe-11s-wh026.pt"
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "meta.json").write_text(_json.dumps({"config": {}}), encoding="utf-8")
    monkeypatch.setattr(dbmod, "PROJECT_ROOT", tmp_path)
    assert dbmod._detector({"source_run": "rec"}, {}, "pipeline_x") == "yolo11n.pt"
    (rec / "meta.json").write_text(_json.dumps({"config": {"weights_subpath": "weights/yoloe-11s-wh026.pt"}}), encoding="utf-8")
    assert dbmod._detector({"source_run": "rec"}, {}, "pipeline_x") == "yoloe-11s-wh026.pt"
    assert dbmod._detector({}, {"weights_subpath": "weights/yolo11n.pt"}, "live_1") == "yolo11n.pt"
    assert dbmod._detector({}, {}, "pipeline_x") is None
