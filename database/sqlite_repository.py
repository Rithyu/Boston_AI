"""SQLite implementation of EventRepository (build Phase 5, Review Phase 2 Step 1).

One connection, owned by one thread (SqliteMemory runs every call on its own single-thread executor). The
database is in WAL mode, so a dashboard process can read with `open_read_only()` while a run writes.

Every message is stored twice on purpose: relational columns for SQL (chat retrieval, dashboard filters) and
the exact message JSON (`events.candidate_json`, `message_json`) so a stored event reconstructs losslessly.
Status is derived by `agents.memory_common.derive_record`, the same function InMemoryMemory uses; the
`events.status` column is a cached copy of it for SQL filtering, refreshed on every related write.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from agents.memory_common import derive_record
from database.repository import SCHEMA_PATH, EventRepository
from models.messages import (
    AgentStatus,
    EventCandidate,
    EventQuery,
    EventRecord,
    IncidentRecord,
    ObjectTrack,
    ReasoningResult,
    RoutingDecision,
    SceneState,
    TrackFacts,
    VerificationResult,
)

SCHEMA_VERSION = "2"


class MissingParent(LookupError):
    """A message refers to an event (or reasoning result) not stored yet. The caller may retry it later."""


def _connect(path: str | Path, read_only: bool) -> sqlite3.Connection:
    if read_only:
        con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, check_same_thread=False)
    else:
        con = sqlite3.connect(str(path), check_same_thread=False)
        if str(path) != ":memory:":
            mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if mode.lower() != "wal":
                raise RuntimeError(f"could not put {path} in WAL mode (got {mode})")
        con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=5000")
    return con


class SqliteRepository(EventRepository):
    def __init__(self, path: str | Path, *, read_only: bool = False):
        self.path = path
        self.read_only = read_only
        self.con = _connect(path, read_only)

    # ------------------------------------------------------------------ lifecycle
    def apply_schema(self) -> None:
        if self.read_only:
            raise PermissionError("read-only repository")
        self.con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.con.execute("PRAGMA foreign_keys=ON")  # executescript may reset per-connection state

    def schema_version(self) -> str | None:
        try:
            row = self.con.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
        except sqlite3.OperationalError:
            return None
        return row[0] if row else None

    def journal_mode(self) -> str:
        return self.con.execute("PRAGMA journal_mode").fetchone()[0]

    def begin_run(self, run_id: str, clip_set_id: str, playback_mode: str, config_json: str,
                  code_version: str | None = None) -> None:
        with self.con:
            self.con.execute("INSERT INTO runs (run_id, started_wall, ended_wall, clip_set_id, playback_mode, "
                             "config_json, code_version) VALUES (?, ?, NULL, ?, ?, ?, ?)",
                             (run_id, time.time(), clip_set_id, playback_mode, config_json, code_version))

    def end_run(self, run_id: str) -> None:
        with self.con:
            self.con.execute("UPDATE runs SET ended_wall=? WHERE run_id=?", (time.time(), run_id))

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------ writes
    def insert_scene_states(self, run_id: str, states: Sequence[SceneState]) -> None:
        with self.con:
            for s in states:
                for t in s.tracks:
                    self.con.execute(
                        "INSERT INTO tracks (run_id, track_id, camera_id, label, first_seen_unix, last_seen_unix, "
                        "max_confidence, n_observations) VALUES (?, ?, ?, ?, ?, ?, ?, 1) "
                        "ON CONFLICT(run_id, track_id) DO UPDATE SET "
                        "first_seen_unix=min(first_seen_unix, excluded.first_seen_unix), "
                        "last_seen_unix=max(last_seen_unix, excluded.last_seen_unix), "
                        "max_confidence=max(max_confidence, excluded.max_confidence), "
                        "n_observations=n_observations+1",
                        (run_id, t.track_id, t.camera_id, t.label, s.timestamp_unix, s.timestamp_unix, t.confidence))
                    b = t.bbox
                    self.con.execute(
                        "INSERT INTO track_observations (run_id, track_id, t_unix, frame_index, x1, y1, x2, y2, "
                        "confidence, state, track_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (run_id, t.track_id, s.timestamp_unix, s.frame.frame_index, b.x1, b.y1, b.x2, b.y2,
                         t.confidence, t.state.value, t.model_dump_json()))

    def insert_event(self, run_id: str, candidate: EventCandidate) -> EventRecord:
        c = candidate
        with self.con:
            self.con.execute(
                "INSERT INTO events (event_id, run_id, event_type, status, primary_camera_id, t_start_unix, "
                "t_end_unix, detected_unix, trigger_rule, trigger_reason, trigger_confidence, priority, zone_id, "
                "identity_status, validation_ref, candidate_json, created_wall) "
                "VALUES (?, ?, ?, 'recorded', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (c.message_id, run_id, c.event_type.value, c.camera_id, c.t_start_unix, c.t_end_unix,
                 c.timestamp_unix, c.trigger_rule, c.reason, c.trigger_confidence, c.priority, c.zone_id,
                 c.identity_status.value if c.identity_status else None, c.validation_ref, c.model_dump_json(),
                 c.emitted_at_unix))
            for cam in dict.fromkeys(c.camera_ids):
                self.con.execute("INSERT INTO event_cameras (event_id, camera_id) VALUES (?, ?)", (c.message_id, cam))
            for tid in dict.fromkeys(c.object_ids):
                self.con.execute("INSERT INTO event_objects (event_id, track_id) VALUES (?, ?)", (c.message_id, tid))
            for ev in c.evidence:
                self.con.execute(
                    "INSERT OR IGNORE INTO evidence (evidence_id, kind, camera_id, uri, frame_index, frame_end_index, "
                    "t_start_unix, t_end_unix) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (ev.evidence_id, ev.kind.value, ev.camera_id, ev.uri, ev.frame_index, ev.frame_end_index,
                     ev.t_start_unix, ev.t_end_unix))
                self.con.execute("INSERT OR IGNORE INTO event_evidence (event_id, evidence_id) VALUES (?, ?)",
                                 (c.message_id, ev.evidence_id))
        record = self.get_event(c.message_id)
        assert record is not None
        return record

    def _run_of(self, event_id: str) -> str:
        row = self.con.execute("SELECT run_id FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            raise MissingParent(f"event {event_id} not recorded yet")
        return row[0]

    def _store_json(self, run_id: str, message_type: str, event_id: str | None, msg) -> None:
        self.con.execute("INSERT INTO message_json (message_id, run_id, message_type, event_id, json, created_wall) "
                         "VALUES (?, ?, ?, ?, ?, ?)",
                         (msg.message_id, run_id, message_type, event_id, msg.model_dump_json(), msg.emitted_at_unix))

    def insert_routing(self, decision: RoutingDecision) -> None:
        d = decision
        run_id = self._run_of(d.event_id)
        with self.con:
            self.con.execute(
                "INSERT INTO routing_decisions (decision_id, event_id, route, reason_code, reason, inputs_json, "
                "fallback_from, decided_wall) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (d.message_id, d.event_id, d.route.value, d.reason_code, d.reason, d.inputs.model_dump_json(),
                 d.fallback_from.value if d.fallback_from else None, d.emitted_at_unix))
            self._store_json(run_id, "RoutingDecision", d.event_id, d)
        self._refresh_status(d.event_id)

    def insert_reasoning(self, result: ReasoningResult) -> None:
        r = result
        run_id = self._run_of(r.event_id)
        if self.con.execute("SELECT 1 FROM reasoning_results WHERE result_id=?", (r.message_id,)).fetchone():
            raise ValueError(f"reasoning result {r.message_id} already recorded; reasoning is insert-only")
        with self.con:
            self.con.execute(
                "INSERT INTO reasoning_results (result_id, event_id, request_id, backend, model, raw_text, description, "
                "claims_json, uncertainty, confidence, latency_ms, input_tokens, output_tokens, cost_usd, error, "
                "created_wall) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (r.message_id, r.event_id, r.request_id, r.backend.value, r.model, r.raw_text, r.description,
                 json.dumps([c.model_dump(mode="json") for c in r.claims]), r.uncertainty.value, r.confidence,
                 r.latency_ms, r.input_tokens, r.output_tokens, r.cost_usd, r.error, r.emitted_at_unix))
            self._store_json(run_id, "ReasoningResult", r.event_id, r)
        self._refresh_status(r.event_id)

    def insert_verification(self, result: VerificationResult) -> None:
        v = result
        run_id = self._run_of(v.event_id)
        if not self.con.execute("SELECT 1 FROM reasoning_results WHERE result_id=?",
                                (v.reasoning_result_id,)).fetchone():
            raise MissingParent(f"reasoning result {v.reasoning_result_id} not recorded yet")
        with self.con:
            self.con.execute(
                "INSERT INTO verification_results (verification_id, reasoning_result_id, event_id, verdict, checks_json, "
                "checked_against_json, created_wall) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (v.message_id, v.reasoning_result_id, v.event_id, v.verdict.value,
                 json.dumps([c.model_dump(mode="json") for c in v.checks]), json.dumps(v.checked_against),
                 v.emitted_at_unix))
            self._store_json(run_id, "VerificationResult", v.event_id, v)
        self._refresh_status(v.event_id)

    def insert_incident(self, run_id: str, incident: IncidentRecord) -> None:
        i = incident
        for eid in i.event_ids:
            self._run_of(eid)  # every linked event must exist (MissingParent otherwise)
        with self.con:
            self.con.execute(
                "INSERT INTO incidents (incident_id, run_id, same_object, identity_status, validation_ref, rationale, "
                "created_wall) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (i.incident_id, run_id, int(i.same_object), i.identity_status.value, i.validation_ref, i.rationale,
                 i.emitted_at_unix))
            for eid in dict.fromkeys(i.event_ids):
                self.con.execute("INSERT INTO incident_events (incident_id, event_id) VALUES (?, ?)",
                                 (i.incident_id, eid))
            self._store_json(run_id, "IncidentRecord", None, i)

    def record_metric(self, run_id: str, name: str, value: float, unit: str, n_samples: int) -> None:
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO metrics (run_id, name, value, unit, n_samples, collected_wall) "
                             "VALUES (?, ?, ?, ?, ?, ?)", (run_id, name, value, unit, n_samples, time.time()))

    def _refresh_status(self, event_id: str) -> None:
        rec = self.get_event(event_id)
        if rec is not None:
            with self.con:
                self.con.execute("UPDATE events SET status=? WHERE event_id=?", (rec.status.value, event_id))

    # ------------------------------------------------------------------ run log (v2)
    def insert_bus_log(self, run_id: str, entries: Iterable) -> int:
        rows = [(run_id, e.seq, e.topic, e.consumer, e.message_id, e.message_type, e.source_agent, e.camera_id,
                 e.timestamp_unix, e.emitted_at_perf, e.published_perf, e.event_id, int(e.accepted)) for e in entries]
        with self.con:
            self.con.executemany("INSERT OR IGNORE INTO bus_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        return len(rows)

    def replace_trace(self, run_id: str, event_id: str, hops: Sequence) -> None:
        with self.con:
            self.con.execute("DELETE FROM trace_hops WHERE run_id=? AND event_id=?", (run_id, event_id))
            self.con.executemany(
                "INSERT INTO trace_hops VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(run_id, event_id, k, h.agent, h.action, h.message_id, h.message_type, h.perf, h.ms_since_prev)
                 for k, h in enumerate(hops)])

    def insert_agent_status(self, run_id: str, seq: int, status: AgentStatus, scene_unix: float | None) -> None:
        with self.con:
            self.con.execute(
                "INSERT INTO agent_status_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, seq, status.agent.value, status.loop.value, status.state.value, status.detail,
                 json.dumps(status.counters), json.dumps(status.metrics), status.emitted_at_unix, scene_unix))

    def put_artifact(self, run_id: str, name: str, doc) -> None:
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO run_artifacts VALUES (?, ?, ?, ?)",
                             (run_id, name, json.dumps(doc, default=str), time.time()))

    def upsert_scene_summary(self, run_id: str, camera_id: str, window_start: float, window_end: float,
                             counts: dict, text: str) -> None:
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO scene_summaries VALUES (?, ?, ?, ?, ?, ?, 'deterministic')",
                             (run_id, camera_id, window_start, window_end, json.dumps(counts, sort_keys=True), text))

    # ------------------------------------------------------------------ reads
    def _messages(self, event_id: str, message_type: str, model):
        rows = self.con.execute("SELECT json FROM message_json WHERE event_id=? AND message_type=? ORDER BY rowid",
                                (event_id, message_type)).fetchall()
        return [model.model_validate_json(r[0]) for r in rows]

    def routing_history(self, event_id: str) -> list[RoutingDecision]:
        return self._messages(event_id, "RoutingDecision", RoutingDecision)

    def reasoning_attempts(self, event_id: str) -> list[ReasoningResult]:
        return self._messages(event_id, "ReasoningResult", ReasoningResult)

    def verifications(self, event_id: str) -> list[VerificationResult]:
        return self._messages(event_id, "VerificationResult", VerificationResult)

    def get_event(self, event_id: str) -> EventRecord | None:
        row = self.con.execute("SELECT candidate_json FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            return None
        cand = EventCandidate.model_validate_json(row[0])
        ver = self.verifications(event_id)
        inc = self.con.execute("SELECT incident_id FROM incident_events WHERE event_id=? ORDER BY rowid LIMIT 1",
                               (event_id,)).fetchone()
        return derive_record(cand, self.routing_history(event_id), self.reasoning_attempts(event_id),
                             ver[-1] if ver else None, inc[0] if inc else None)

    def query_event_ids(self, query: EventQuery, run_id: str | None = None, **extra) -> list[str]:
        """The SQL behind query_events: event ids matching every given filter, ordered by start time."""
        sql, args = self.query_sql(query, run_id, **extra)
        return [r[0] for r in self.con.execute(sql, args)]

    def count_events(self, query: EventQuery, run_id: str | None = None, **extra) -> int:
        """How many events match, ignoring query.limit."""
        sql, args = self.query_sql(query, run_id, count=True, **extra)
        return int(self.con.execute(sql, args).fetchone()[0])

    @staticmethod
    def query_sql(query: EventQuery, run_id: str | None = None, *, track_ids: Sequence[str] | None = None,
                  zone_id: str | None = None, started_after_unix: float | None = None,
                  exclude_event_ids: Sequence[str] | None = None, count: bool = False) -> tuple[str, list]:
        """Parameterised SQL for an EventQuery. Public so the chat page can show exactly what ran.
        Extra filters beyond EventQuery (the chatbot's): events involving any of track_ids; zone_id;
        events that start strictly after started_after_unix ("what happened after X"); exclude_event_ids."""
        where, args = [], []
        if run_id is not None:
            where.append("e.run_id = ?")
            args.append(run_id)
        if query.event_ids is not None:
            where.append(f"e.event_id IN ({','.join('?' * len(query.event_ids))})")
            args += list(query.event_ids)
        if query.camera_ids is not None:
            where.append("e.event_id IN (SELECT event_id FROM event_cameras WHERE camera_id IN "
                         f"({','.join('?' * len(query.camera_ids))}))")
            args += list(query.camera_ids)
        if query.event_types is not None:
            where.append(f"e.event_type IN ({','.join('?' * len(query.event_types))})")
            args += [t.value for t in query.event_types]
        if query.t_from_unix is not None:
            where.append("e.t_end_unix >= ?")
            args.append(query.t_from_unix)
        if query.t_to_unix is not None:
            where.append("e.t_start_unix <= ?")
            args.append(query.t_to_unix)
        if query.object_label is not None:
            where.append("e.event_id IN (SELECT o.event_id FROM event_objects o JOIN tracks t "
                         "ON t.track_id = o.track_id AND t.run_id = e.run_id WHERE t.label = ?)")
            args.append(query.object_label)
        if track_ids is not None:
            where.append(f"e.event_id IN (SELECT event_id FROM event_objects WHERE track_id IN "
                         f"({','.join('?' * len(track_ids))}))")
            args += list(track_ids)
        if zone_id is not None:
            where.append("e.zone_id = ?")
            args.append(zone_id)
        if started_after_unix is not None:
            where.append("e.t_start_unix > ?")
            args.append(started_after_unix)
        if exclude_event_ids:
            where.append(f"e.event_id NOT IN ({','.join('?' * len(exclude_event_ids))})")
            args += list(exclude_event_ids)
        sql = "SELECT count(*) FROM events e" if count else "SELECT e.event_id FROM events e"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if not count:
            sql += " ORDER BY e.t_start_unix, e.event_id LIMIT ?"
            args.append(query.limit)
        return sql, args

    def query_events(self, query: EventQuery, run_id: str | None = None, **extra) -> list[EventRecord]:
        out = [self.get_event(eid) for eid in self.query_event_ids(query, run_id, **extra)]
        return [r for r in out if r is not None]

    def track_facts(self, run_id: str, camera_ids: Sequence[str], t_start_unix: float,
                    t_end_unix: float) -> TrackFacts:
        cams = list(camera_ids)
        rows = self.con.execute(
            f"SELECT t.camera_id, o.track_json FROM track_observations o JOIN tracks t "
            f"ON t.run_id = o.run_id AND t.track_id = o.track_id "
            f"WHERE o.run_id = ? AND t.camera_id IN ({','.join('?' * len(cams))}) AND o.t_unix BETWEEN ? AND ? "
            f"ORDER BY o.rowid", [run_id, *cams, t_start_unix, t_end_unix]).fetchall()
        order = {c: k for k, c in enumerate(cams)}
        rows.sort(key=lambda r: order[r[0]])  # stable: per camera in the order given, then arrival order
        return TrackFacts(camera_ids=cams, t_start_unix=t_start_unix, t_end_unix=t_end_unix,
                          tracks=[ObjectTrack.model_validate_json(r[1]) for r in rows])

    def incidents(self, run_id: str) -> list[IncidentRecord]:
        rows = self.con.execute("SELECT json FROM message_json WHERE run_id=? AND message_type='IncidentRecord' "
                                "ORDER BY rowid", (run_id,)).fetchall()
        return [IncidentRecord.model_validate_json(r[0]) for r in rows]

    def runs(self) -> list[dict]:
        cur = self.con.execute("SELECT run_id, started_wall, ended_wall, clip_set_id, playback_mode, config_json, "
                               "code_version FROM runs ORDER BY started_wall")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def artifact(self, run_id: str, name: str):
        row = self.con.execute("SELECT json FROM run_artifacts WHERE run_id=? AND name=?", (run_id, name)).fetchone()
        return None if row is None else json.loads(row[0])

    def scene_summaries(self, run_id: str, camera_id: str | None = None) -> list[dict]:
        sql = ("SELECT camera_id, window_start_unix, window_end_unix, counts_json, summary_text FROM scene_summaries "
               "WHERE run_id=?")
        args: list = [run_id]
        if camera_id is not None:
            sql += " AND camera_id=?"
            args.append(camera_id)
        rows = self.con.execute(sql + " ORDER BY camera_id, window_start_unix", args).fetchall()
        return [{"camera_id": r[0], "window_start_unix": r[1], "window_end_unix": r[2], "counts": json.loads(r[3]),
                 "text": r[4]} for r in rows]

    def run_cameras(self, run_id: str) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT DISTINCT camera_id FROM tracks WHERE run_id=? UNION SELECT DISTINCT c.camera_id FROM event_cameras c "
            "JOIN events e ON e.event_id = c.event_id WHERE e.run_id=? ORDER BY 1", (run_id, run_id))]

    def run_time_range(self, run_id: str) -> tuple[float, float] | None:
        """Scene-time span the run observed (from track observations, else events)."""
        row = self.con.execute("SELECT min(t_unix), max(t_unix) FROM track_observations WHERE run_id=?",
                               (run_id,)).fetchone()
        if row and row[0] is not None:
            return float(row[0]), float(row[1])
        row = self.con.execute("SELECT min(t_start_unix), max(t_end_unix) FROM events WHERE run_id=?",
                               (run_id,)).fetchone()
        return None if row is None or row[0] is None else (float(row[0]), float(row[1]))

    def run_labels(self, run_id: str) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT label FROM tracks WHERE run_id=? ORDER BY 1", (run_id,))]

    def run_zones(self, run_id: str) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT DISTINCT zone_id FROM events WHERE run_id=? AND zone_id IS NOT NULL ORDER BY 1", (run_id,))]

    def run_track_ids(self, run_id: str) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT track_id FROM tracks WHERE run_id=? UNION "
                                               "SELECT o.track_id FROM event_objects o JOIN events e "
                                               "ON e.event_id = o.event_id WHERE e.run_id=?", (run_id, run_id))}

    def latest_run(self) -> str | None:
        row = self.con.execute("SELECT run_id FROM runs ORDER BY started_wall DESC LIMIT 1").fetchone()
        return None if row is None else row[0]

    def run_event_types(self, run_id: str) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT event_type FROM events WHERE run_id=? ORDER BY 1",
                                               (run_id,))]


def open_read_only(path: str | Path) -> SqliteRepository:
    """For the dashboard and the chatbot: cannot write, reads alongside a writing run (WAL)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"no database at {path}")
    return SqliteRepository(path, read_only=True)
