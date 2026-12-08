"""The visualizer's data (/api/runs/{run}/how, /how/bus, /how/tour/{event}; server/data/how.py) on the committed
fixture database. Each test checks that a chapter's figures are the stored rows: the channel table is the code's,
the bus replay loses and invents nothing, the triage counts add up, and the tour shows stored messages."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from infrastructure.event_bus import CHANNELS
from server.app import create_app
from server.data import how

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "wh026.db"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VS_DATA_ROOT", str(tmp_path))  # no report files, no answer key: only the database speaks
    return TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)


@pytest.fixture()
def run(client):
    return client.get("/api/meta").json()["default_run"]


@pytest.fixture()
def con():
    c = sqlite3.connect(f"file:{FIXTURE}?mode=ro", uri=True)
    yield c
    c.close()


def test_topology_is_the_code_channel_table(client, run):
    topo = client.get(f"/api/runs/{run}/how").json()["topology"]
    spec = {s.name: s for s in CHANNELS}
    for c in topo["channels"]:
        s = spec[c["name"]]
        assert c["capacity"] == s.capacity and c["policy"] == s.policy.value
        assert c["to"] == [x.value for x in s.consumers]
    assert {c["name"] for c in topo["channels"]} | {c["name"] for c in topo["left_out"]} == set(spec)
    assert {c["name"] for c in topo["left_out"]} == {"frames", "incidents", "agent_status"}
    for a in topo["agents"]:
        assert (ROOT / a["file"]).is_file(), a


def test_bus_replay_has_every_stored_row_of_the_drawn_channels(client, run, con):
    b = client.get(f"/api/runs/{run}/how/bus").json()
    drawn = set(b["channels"])
    stored = con.execute("SELECT topic, count(*) FROM bus_log WHERE run_id=? GROUP BY topic", (run,)).fetchall()
    assert b["n"] == sum(n for t, n in stored if t in drawn)
    assert b["left_out"] == {t: n for t, n in stored if t not in drawn}
    # the clock starts at the run's first publish of any topic, so the first drawn row may come later than 0
    assert b["t"] == sorted(b["t"]) and 0 <= b["t"][0] and b["t"][-1] <= b["span_s"]
    assert set(b["ok"]) <= {0, 1}
    assert sum(1 - x for x in b["ok"]) == con.execute(
        "SELECT count(*) FROM bus_log WHERE run_id=? AND accepted=0 AND topic IN (%s)" % ",".join("?" * len(drawn)),
        (run, *drawn)).fetchone()[0]


def test_a_fan_out_publish_goes_once_to_each_consumer(client, run):
    b = client.get(f"/api/runs/{run}/how/bus").json()
    k = b["channels"].index("reasoning_results")
    to = [b["to"][i] for i in range(b["n"]) if b["c"][i] == k]
    assert to and to.count("verifier") == to.count("memory") == len(to) // 2


def test_triage_counts_add_up_to_the_stored_events(client, run, con):
    t = client.get(f"/api/runs/{run}/how").json()["triage"]
    assert t["candidates"] == con.execute("SELECT count(*) FROM events WHERE run_id=?", (run,)).fetchone()[0]
    assert sum(t["first"].values()) == t["candidates"]
    assert sum(t["after_send"].values()) == t["sent"]
    assert t["verified"] <= t["after_send"].get("answered", 0)
    assert len(t["arrival"]["sent"]) == t["sent"]
    assert len(t["arrival"]["answered"]) == t["after_send"].get("answered", 0)
    log = json.loads(con.execute("SELECT json FROM run_artifacts WHERE run_id=? AND name='routing_log'",
                                 (run,)).fetchone()[0])
    assert sum(p["sent"] for p in t["priority"]) == len({r["event_id"] for r in log})


def test_the_stub_slow_loop_gives_no_model_latency_and_no_invented_default(client, run):
    basis = client.get(f"/api/runs/{run}/how").json()["basis"]
    assert basis["local"]["p50_ms"] is None and basis["local"]["n"] == 0  # the fixture's slow loop is the stub
    assert basis["options"] == []  # no report files in this data root either
    assert basis["cameras"] == 4 and basis["fps"] > 0 and basis["scene_s"] > 0


def test_tour_shows_each_stored_hop_and_its_stored_message(client, run, con):
    choices = client.get(f"/api/runs/{run}/how").json()["tour"]
    assert choices["default"] in {e["event_id"] for e in choices["events"]}
    eid = choices["default"]
    hops = client.get(f"/api/runs/{run}/how/tour/{eid}").json()
    assert [h["hop"] for h in hops] == list(range(len(hops)))
    assert hops[0]["ms_since_prev"] is None
    for h in hops:
        assert h["message"] is not None or h["note"], h
    cand = next(h for h in hops if h["message_type"] == "EventCandidate")
    stored = json.loads(con.execute("SELECT candidate_json FROM events WHERE event_id=?", (eid,)).fetchone()[0])
    assert cand["message"] == stored and cand["table"] == "events.candidate_json"


def test_unknown_tour_event_is_a_json_404(client, run):
    res = client.get(f"/api/runs/{run}/how/tour/ffffffffffffffffffffffffffffffff")
    assert res.status_code == 404 and "no stored trace" in res.json()["error"]


def test_how_without_a_database_is_a_clear_503(tmp_path):
    c = TestClient(create_app(tmp_path / "missing.db", web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    res = c.get("/api/runs/x/how")
    assert res.status_code == 503 and "precompute" in res.json()["error"]


def test_answer_key_overlap_needs_type_camera_zone_and_time():
    ev = {"type": "zone_entry", "camera": "Camera_0003", "zone": "aisle_lane", "t_start": 9.8, "t_end": 10.8}
    key = [
        {"event_id": "hit", "type": "zone_entry", "camera_ids": ["Camera_0003"], "zone_id": "aisle_lane", "t_start": 9.4, "t_end": 11.4},
        {"event_id": "other_cam", "type": "zone_entry", "camera_ids": ["Camera_0002"], "zone_id": "aisle_lane", "t_start": 9.4, "t_end": 11.4},
        {"event_id": "other_zone", "type": "zone_entry", "camera_ids": ["Camera_0003"], "zone_id": "dock", "t_start": 9.4, "t_end": 11.4},
        {"event_id": "later", "type": "zone_entry", "camera_ids": ["Camera_0003"], "zone_id": "aisle_lane", "t_start": 28.4, "t_end": 30.4},
        {"event_id": "other_type", "type": "zone_exit", "camera_ids": ["Camera_0003"], "zone_id": "aisle_lane", "t_start": 9.4, "t_end": 11.4},
    ]
    assert how.answer_key_overlaps(ev, key) == ["hit"]


# ---------------------------------------------------------------- chapters 3, 4, 6, 7, 8

def test_perception_frame_tracks_are_the_stored_observations(client, run, con):
    p = client.get(f"/api/runs/{run}/how/perception?camera=Camera_0003&frame=49").json()
    stored = con.execute("SELECT o.track_id FROM track_observations o JOIN tracks t ON t.run_id=o.run_id AND "
                         "t.track_id=o.track_id WHERE o.run_id=? AND o.frame_index=49 AND t.camera_id='Camera_0003'",
                         (run,)).fetchall()
    assert sorted(t["track_id"] for t in p["tracks"]) == sorted(r[0] for r in stored)
    assert [f["frame"] for f in p["filmstrip"]] == [39, 44, 49, 54, 59]  # one second apart at the run's 5 fps
    # The recorded SceneStates are data, not in the repo: either the stored file's detections, or None (not stored).
    if p["scene_state"] is not None:
        assert p["scene_state"]["frame"]["frame_index"] == 49
        assert len(p["detections"]) == len(p["scene_state"]["frame"]["detections"])
    else:
        assert p["detections"] is None


def test_perception_needs_a_camera_and_an_integer_frame(client, run):
    assert client.get(f"/api/runs/{run}/how/perception?frame=1").status_code == 400
    assert client.get(f"/api/runs/{run}/how/perception?camera=Camera_0000&frame=x").status_code == 400


def test_trigger_rules_zones_and_paths_come_from_config_and_rows(client, run, con):
    t = client.get(f"/api/runs/{run}/how/trigger")
    assert t.status_code == 200, t.text  # triggers.yaml and the clip set are repo files, not data
    d = t.json()
    assert set(d["config"]) >= {"appearance", "disappearance", "zone", "stationary", "event_window_s"}
    assert len(d["tracks"]) == con.execute("SELECT count(*) FROM tracks WHERE run_id=?", (run,)).fetchone()[0]


def test_trigger_on_the_repo_clip_set(run):
    from agents.trigger_agent import point_in_polygon
    c = TestClient(create_app(FIXTURE, web_dist=ROOT / "no-dist"), raise_server_exceptions=False)
    d = c.get(f"/api/runs/{run}/how/trigger").json()
    key = json.loads((ROOT / "data" / "annotations" / "wh026.json").read_text(encoding="utf-8"))
    zones = {cam["camera_id"]: [z["zone_id"] for z in cam["zones"]] for cam in key["cameras"]}
    assert {k: [z["zone_id"] for z in v] for k, v in d["zones"].items()} == zones
    for path in d["zone_paths"].values():
        poly = next(z["polygon"] for z in d["zones"][path["camera"]] if z["zone_id"] == path["zone_id"])
        for _, x, y, inside in path["points"]:
            assert inside == point_in_polygon(x, y, poly)


def test_reasoning_setup_is_the_code_prompts(client, run):
    from agents.reasoner_agent import SYSTEM_PROMPT, TEXT_SYSTEM_PROMPT
    from agents.router_agent import _QUESTIONS
    r = client.get(f"/api/runs/{run}/how/reasoning").json()
    assert r["questions"] == _QUESTIONS
    assert r["system_prompt"] in (SYSTEM_PROMPT, TEXT_SYSTEM_PROMPT, None)
    assert r["system_prompt"] == (None if r["json_mode"] is None else SYSTEM_PROMPT if r["json_mode"] else TEXT_SYSTEM_PROMPT)


def test_memory_counts_are_the_run_rows(client, run, con):
    m = {t["table"]: t["rows"] for t in client.get(f"/api/runs/{run}/how/memory").json()["tables"]}
    assert m["events"] == con.execute("SELECT count(*) FROM events WHERE run_id=?", (run,)).fetchone()[0]
    assert m["bus_log"] == con.execute("SELECT count(*) FROM bus_log WHERE run_id=?", (run,)).fetchone()[0]
    assert m["incidents"] == 0  # the fixture has no incidents: a real zero, not a missing value


def test_correlation_settings_are_the_code_defaults_and_gaps_come_from_rationales():
    from services.correlation import OneToOneConfig
    assert how._RATIONALE.search("x; gap +11.8 s, ground distance 15.9, implied 1.3 m/s").groups() == ("+11.8", "15.9")
    assert how._RATIONALE.search("no numbers here") is None
    c = TestClient(create_app(FIXTURE, web_dist=ROOT / "no-dist"), raise_server_exceptions=False)
    run = c.get("/api/meta").json()["default_run"]
    d = c.get(f"/api/runs/{run}/how/correlation").json()
    assert d["config"] == OneToOneConfig().model_dump() and d["incidents"] == []


def test_replayed_answers_are_not_model_latencies(monkeypatch):
    """A replay (D-063) waits out recorded latencies; only real model calls may set the calculator's default."""
    rows = [{"backend": "local", "outcome": "ok", "model": "recorded:gemma3:4b", "latency_ms": 9000.0},
            {"backend": "local", "outcome": "ok", "model": "gemma3:4b", "latency_ms": 7000.0},
            {"backend": "local", "outcome": "ok", "model": "stub", "latency_ms": 1.0}]
    monkeypatch.setattr(how, "_routing_log", lambda repo, run_id: rows)
    assert how.local_call_ms(None, "r") == {"p50_ms": 7000.0, "n": 1, "models": ["gemma3:4b"]}
