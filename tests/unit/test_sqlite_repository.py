"""SqliteRepository (build Phase 5): WAL, schema v2, immutability, lossless round trips, SQL filters, and a reader
that reads alongside a writer."""

from __future__ import annotations

import asyncio
import sqlite3
import time

import pytest

from agents.stub_agents import StubReasoner, StubRouter, StubVerifier
from database.sqlite_repository import MissingParent, SqliteRepository, open_read_only
from models.events import AgentName, EventStatus, EventType, IdentityStatus
from models.messages import EventQuery, IncidentRecord
from tests.unit.test_stub_agents import CAM, T0, candidate, ctx, state


@pytest.fixture
def repo(tmp_path):
    r = SqliteRepository(tmp_path / "m.db")
    r.apply_schema()
    r.begin_run("run1", "wh026", "stepped", "{}")
    yield r
    r.close()


def _reason(c):
    rt = StubRouter(120.0)
    d = rt.decide(c, ctx())
    return d, asyncio.run(StubReasoner().reason(rt.build_request(c, d, time.time())))


def test_wal_and_schema_v2(repo):
    assert repo.journal_mode() == "wal"
    assert repo.schema_version() == "2"
    assert repo.con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    tables = {r[0] for r in repo.con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"message_json", "bus_log", "trace_hops", "agent_status_log", "run_artifacts"} <= tables
    repo.apply_schema()  # idempotent
    assert repo.schema_version() == "2"


def test_event_round_trip_is_lossless_and_status_follows_the_messages(repo):
    c = candidate()
    rec = repo.insert_event("run1", c)
    assert rec.status is EventStatus.RECORDED and rec.candidate == c
    d, res = _reason(c)
    repo.insert_routing(d)
    assert repo.get_event(c.message_id).status is EventStatus.ROUTED
    repo.insert_reasoning(res)
    repo.insert_scene_states("run1", [state(i) for i in range(10)])
    v = StubVerifier().verify(res, repo.track_facts("run1", [CAM], T0, T0 + 1))
    repo.insert_verification(v)
    got = repo.get_event(c.message_id)
    assert got.status is EventStatus.VERIFIED
    assert got.routing == d and got.reasoning == res and got.verification == v  # exact messages back
    assert repo.con.execute("SELECT status FROM events").fetchone()[0] == "verified"  # cached column refreshed


def test_track_facts_round_trip_exact_tracks_in_order(repo):
    states = [state(i) for i in range(10)]
    repo.insert_scene_states("run1", states)
    facts = repo.track_facts("run1", [CAM], T0, T0 + 1.0)
    assert facts.tracks == [t for s in states if s.timestamp_unix <= T0 + 1.0 for t in s.tracks]
    assert repo.con.execute("SELECT n_observations FROM tracks").fetchone()[0] == 10


def test_reasoning_and_stored_messages_are_immutable(repo):
    c = candidate()
    repo.insert_event("run1", c)
    d, res = _reason(c)
    repo.insert_routing(d)
    repo.insert_reasoning(res)
    with pytest.raises(ValueError):
        repo.insert_reasoning(res)  # insert-only
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        repo.con.execute("UPDATE reasoning_results SET raw_text='edited'")
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        repo.con.execute("UPDATE message_json SET json='{}'")


def test_children_before_their_parent_raise_missing_parent(repo):
    c = candidate()
    d, res = _reason(c)
    with pytest.raises(MissingParent):
        repo.insert_routing(d)
    repo.insert_event("run1", c)
    v = StubVerifier().verify(res, repo.track_facts("run1", [CAM], T0, T0 + 1))
    with pytest.raises(MissingParent):
        repo.insert_verification(v)  # its reasoning result is not stored yet


def test_sql_filters(repo):
    repo.insert_scene_states("run1", [state(i) for i in range(5)])  # gives Camera_0003:1 the label person
    a, b = candidate(t=10.0), candidate(t=30.0)
    for c in (a, b):
        repo.insert_event("run1", c)
    ids = lambda q, **kw: repo.query_event_ids(q, "run1", **kw)  # noqa: E731
    assert ids(EventQuery(camera_ids=[CAM])) == [a.message_id, b.message_id]  # ordered by start
    assert ids(EventQuery(camera_ids=["Camera_0007"])) == []
    assert ids(EventQuery(event_types=[EventType.ZONE_EXIT])) == []
    assert ids(EventQuery(t_from_unix=T0 + 20, t_to_unix=T0 + 40)) == [b.message_id]
    assert ids(EventQuery(t_from_unix=T0 + 70, t_to_unix=T0 + 80)) == []
    assert ids(EventQuery(object_label="person")) == [a.message_id, b.message_id]
    assert ids(EventQuery(object_label="forklift")) == []
    assert ids(EventQuery(), track_ids=[f"{CAM}:1"], zone_id="aisle_lane") == [a.message_id, b.message_id]
    assert ids(EventQuery(), started_after_unix=a.t_start_unix) == [b.message_id]
    assert ids(EventQuery(), exclude_event_ids=[a.message_id]) == [b.message_id]
    assert ids(EventQuery(limit=1)) == [a.message_id] and repo.count_events(EventQuery(limit=1), "run1") == 2
    sql, args = repo.query_sql(EventQuery(camera_ids=[CAM]), "run1")
    assert "?" in sql and CAM in args and CAM not in sql  # parameterised, never interpolated


def test_incident_links_events_and_records_tentative_identity(repo):
    a, b = candidate(t=10.0), candidate(t=30.0)
    for c in (a, b):
        repo.insert_event("run1", c)
    inc = IncidentRecord(camera_id=CAM, timestamp_unix=T0, source_agent=AgentName.CORRELATION,
                         event_ids=[a.message_id, b.message_id], camera_ids=[CAM], same_object=True,
                         identity_status=IdentityStatus.TENTATIVE, rationale="transit fits")
    repo.insert_incident("run1", inc)
    assert repo.get_event(a.message_id).incident_id == inc.incident_id
    assert repo.incidents("run1") == [inc]


def test_read_only_connection_cannot_write(repo, tmp_path):
    ro = open_read_only(tmp_path / "m.db")
    with pytest.raises(sqlite3.OperationalError):
        ro.con.execute("INSERT INTO runs VALUES ('x', 1, NULL, 'a', 'stepped', '{}', NULL)")
    with pytest.raises(PermissionError):
        ro.apply_schema()
    with pytest.raises(FileNotFoundError):
        open_read_only(tmp_path / "missing.db")
    ro.close()


def test_a_reader_reads_while_a_write_is_open(repo, tmp_path):
    """WAL: the dashboard's reader neither blocks on nor sees an uncommitted write; it sees it once committed."""
    a = candidate(t=10.0)
    repo.insert_event("run1", a)
    ro = open_read_only(tmp_path / "m.db")
    repo.con.execute("BEGIN IMMEDIATE")  # writer holds the write lock
    repo.con.execute("UPDATE runs SET clip_set_id='changed' WHERE run_id='run1'")
    t = time.perf_counter()
    assert ro.runs()[0]["clip_set_id"] == "wh026"  # old snapshot, immediately
    assert ro.get_event(a.message_id) is not None
    assert time.perf_counter() - t < 1.0  # did not wait on the writer (busy_timeout is 5 s)
    repo.con.execute("COMMIT")
    assert ro.runs()[0]["clip_set_id"] == "changed"
    ro.close()


def test_run_helpers(repo):
    repo.insert_scene_states("run1", [state(i) for i in range(5)])
    repo.insert_event("run1", candidate(t=10.0))
    assert repo.run_cameras("run1") == [CAM]
    assert repo.run_time_range("run1") == (T0, T0 + 4 / 5)
    assert repo.run_event_types("run1") == ["zone_entry"] and repo.run_labels("run1") == ["person"]
    assert repo.run_zones("run1") == ["aisle_lane"] and f"{CAM}:1" in repo.run_track_ids("run1")
    assert repo.latest_run() == "run1"
    repo.put_artifact("run1", "report", {"a": 1})
    assert repo.artifact("run1", "report") == {"a": 1} and repo.artifact("run1", "nope") is None
