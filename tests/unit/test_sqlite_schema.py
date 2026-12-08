"""database/schema.sql applies cleanly and enforces rules 4 and 6 and reasoning immutability."""

from __future__ import annotations

import sqlite3

import pytest

from database.repository import SCHEMA_PATH


@pytest.fixture()
def db():
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("INSERT INTO runs VALUES ('r1', 1.0, NULL, 'wh026', 'stepped', '{}', NULL)")
    yield con
    con.close()


def add_event(con, eid="e1", **over):
    row = dict(event_id=eid, run_id="r1", event_type="object_appearance", status="recorded",
               primary_camera_id="Camera_0000", t_start_unix=1.0, t_end_unix=2.0, detected_unix=2.0,
               trigger_rule="track.appearance", trigger_reason="r", trigger_confidence=0.5, priority=5,
               zone_id=None, identity_status=None, validation_ref=None, candidate_json="{}", created_wall=1.0)
    row.update(over)
    cols = ",".join(row)
    con.execute(f"INSERT INTO events ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))


def test_reasoning_result_model_and_table_agree(db):
    """Every ReasoningResult field is a column or is named here as not persisted, and every column is a field."""
    from models.messages import ReasoningResult

    field_to_column = {"message_id": "result_id", "event_id": "event_id", "request_id": "request_id",
                       "backend": "backend", "model": "model", "raw_text": "raw_text", "description": "description",
                       "claims": "claims_json", "uncertainty": "uncertainty", "confidence": "confidence",
                       "latency_ms": "latency_ms", "input_tokens": "input_tokens", "output_tokens": "output_tokens",
                       "cost_usd": "cost_usd", "error": "error", "emitted_at_unix": "created_wall"}
    not_persisted = {"camera_id", "timestamp_unix", "source_agent",  # implied by the event row
                     "emitted_at_perf",                                # process-local clock, meaningless on disk
                     "schema_version",                                 # one per database, schema_meta
                     "evidence"}                                       # stored through the evidence tables
    fields = set(ReasoningResult.model_fields)
    assert fields == set(field_to_column) | not_persisted, fields ^ (set(field_to_column) | not_persisted)
    columns = {r[1] for r in db.execute("PRAGMA table_info(reasoning_results)")}
    assert columns == set(field_to_column.values()), columns ^ set(field_to_column.values())


def test_schema_is_idempotent(db):
    db.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert db.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone() == ("2",)  # v2: D-048


def test_expected_tables(db):
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"events", "tracks", "track_observations", "evidence", "event_evidence", "reasoning_results",
            "verification_results", "routing_decisions", "incidents", "metrics", "runs"} <= names


def test_zone_event_needs_zone(db):
    with pytest.raises(sqlite3.IntegrityError):
        add_event(db, event_type="zone_entry")


def test_cross_camera_needs_identity_and_validated_needs_ref(db):
    with pytest.raises(sqlite3.IntegrityError):
        add_event(db, event_type="cross_camera_movement")
    with pytest.raises(sqlite3.IntegrityError):
        add_event(db, "e2", event_type="cross_camera_movement", identity_status="validated")
    add_event(db, "e3", event_type="cross_camera_movement", identity_status="tentative")


def test_incident_validated_needs_ref(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO incidents VALUES ('i1','r1',1,'validated',NULL,'x',1.0)")
    db.execute("INSERT INTO incidents VALUES ('i2','r1',1,'tentative',NULL,'x',1.0)")


def test_reasoning_is_immutable(db):
    add_event(db)
    db.execute("INSERT INTO reasoning_results (result_id,event_id,request_id,backend,model,raw_text,claims_json,"
               "uncertainty,created_wall) VALUES ('rr','e1','q','local','m','original','[]','uncertain',1.0)")
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        db.execute("UPDATE reasoning_results SET raw_text='edited' WHERE result_id='rr'")
    assert db.execute("SELECT raw_text FROM reasoning_results").fetchone() == ("original",)


def test_last_evidence_link_cannot_be_deleted(db):
    add_event(db)
    for eid in ("ev1", "ev2"):
        db.execute("INSERT INTO evidence (evidence_id,kind,camera_id,uri,frame_index,t_start_unix,t_end_unix) "
                   "VALUES (?, 'frame','Camera_0000','v.mp4',3,1.0,1.0)", (eid,))
        db.execute("INSERT INTO event_evidence VALUES ('e1', ?)", (eid,))
    db.execute("DELETE FROM event_evidence WHERE evidence_id='ev1'")
    with pytest.raises(sqlite3.IntegrityError, match="at least one evidence"):
        db.execute("DELETE FROM event_evidence WHERE evidence_id='ev2'")


def test_track_id_must_carry_camera(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO tracks VALUES ('r1','Camera_0001:3','Camera_0000','person',1,2,0.9,3)")
