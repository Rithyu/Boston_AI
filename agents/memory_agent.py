"""SqliteMemory: the persistent Memory agent (build Phase 5, Review Phase 2 Step 1).

Same public surface as `agents.stub_agents.InMemoryMemory`, backed by `SqliteRepository`. Status comes from
`agents.memory_common.derive_record`, the function InMemoryMemory uses, so the two agree by construction.

Threading. One single-thread executor owns the SQLite connection; every SQL statement runs there, so the
connection is never shared between threads. Writes are queued on it in arrival order (FIFO) and not awaited one
by one; a read that needs SQL is queued behind them, so it sees every earlier write.

Hot reads stay in process. The Pipeline reads memory inside a run (get_event, track_facts for the Verifier).
Answering those through the memory thread costs a thread hand-off per call, and under a stepped replay the
hand-off waits on the GIL: measured, the first nine calls of a burst took 17-101 ms each and the Router evicted
9 of 90 requests that the in-memory run reasoned. So the agent keeps two bounded in-process views and answers
from them when they cover the question, and from SQL otherwise:
  recent events  the last `recent_events_cap` events (candidate, routing, reasoning, verification), LRU;
  recent tracks  per camera, the last `facts_horizon_s` scene seconds of track snapshots.
Both are caches of what is also written to SQLite; the database stays the record.

Out-of-order arrival. The Pipeline feeds memory from separate channels with one worker each, so a routing
decision can arrive before its candidate, and a verification before its reasoning. InMemoryMemory tolerates
that; so does this: a message whose parent is not stored yet is parked on the memory thread and written the
moment the parent arrives. Parked messages still waiting at close are reported, never dropped silently.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.base import MemoryAgent
from agents.memory_common import derive_record
from agents.stub_agents import _status
from database.sqlite_repository import MissingParent, SqliteRepository
from infrastructure.event_bus import ChannelStats
from models.events import AgentName, LoopSide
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


@dataclass
class _Recent:
    candidate: EventCandidate | None = None
    routing: list[RoutingDecision] = field(default_factory=list)
    reasoning: list[ReasoningResult] = field(default_factory=list)
    verification: VerificationResult | None = None
    incident_id: str | None = None


class SqliteMemory(MemoryAgent):
    def __init__(self, db_path: str | Path, run_id: str, *, short_term_s: float, fps: float, clip_set_id: str,
                 playback_mode: str, config_json: str, code_version: str | None = None,
                 recent_events_cap: int = 512, facts_horizon_s: float | None = None,
                 summary_window_s: float = 30.0, scene_batch: int = 64, scene_flush_s: float = 0.5,
                 max_inflight: int = 1024):
        """short_term_s, fps: as InMemoryMemory (config memory_short_term_s, working fps).
        recent_events_cap: events kept in process (= the candidates.memory channel capacity); older ones from SQL.
        facts_horizon_s: scene seconds of track snapshots kept in process per camera (default 2 x short_term_s);
            a track_facts window reaching further back is answered from SQL.
        summary_window_s: length of each deterministic scene-summary window (config memory_short_term_s).
        scene_batch, scene_flush_s: SceneStates are written in one transaction per batch (one per state fell
            behind a stepped run and dropped states, measured: 99 of 1200). A batch goes when it holds
            scene_batch states or its oldest is scene_flush_s wall seconds old, and always before any SQL read.
        max_inflight: past this many queued writes, the caller awaits the oldest (back-pressure, bounded memory)."""
        self.run_id = run_id
        self.db_path = Path(db_path)
        self.short_term_len = max(1, round(short_term_s * fps))
        self.recent_events_cap = recent_events_cap
        self.facts_horizon_s = 2 * short_term_s if facts_horizon_s is None else facts_horizon_s
        self.summary_window_s = summary_window_s
        self.scene_batch, self.scene_flush_s, self.max_inflight = scene_batch, scene_flush_s, max_inflight
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-sqlite")
        self.repo: SqliteRepository = self._ex.submit(self._open, clip_set_id, playback_mode, config_json,
                                                      code_version).result()
        # loop-side state
        self._short: dict[str, deque[SceneState]] = {}
        self._events: OrderedDict[str, _Recent] = OrderedDict()
        self._events_evicted = 0
        self._n_candidates = 0
        self._facts: dict[str, deque[tuple[float, ObjectTrack]]] = {}
        self._facts_dropped_upto: dict[str, float] = {}  # per camera: newest scene time no longer held in process
        self._facts_from_sql = 0
        self._events_from_sql = 0
        self._result_ids: set[str] = set()
        self._scene_buf: list[SceneState] = []
        self._scene_finished: list[tuple] = []
        self._scene_buf_since = 0.0
        self._writes: deque = deque()  # futures of queued writes; a failed write's error is re-raised on a later call
        self._summary_origin: float | None = None
        self._windows: dict[str, tuple[int, Counter, dict[str, set[str]]]] = {}
        self._received = 0
        self._high_water = 0
        self._evicted = 0
        self._closed = False
        # memory-thread state
        self._waiting: dict[str, list[tuple[str, Any]]] = {}  # parent id -> parked (kind, message)
        self._n_waiting = 0  # written on the memory thread only; an int read is safe from the loop

    # ------------------------------------------------------------------ memory thread
    def _open(self, clip_set_id: str, playback_mode: str, config_json: str, code_version: str | None):
        repo = SqliteRepository(self.db_path)
        repo.apply_schema()
        repo.begin_run(self.run_id, clip_set_id, playback_mode, config_json, code_version)
        return repo

    def _park(self, parent: str, kind: str, msg) -> None:
        self._waiting.setdefault(parent, []).append((kind, msg))
        self._n_waiting += 1

    def _try(self, kind: str, msg) -> None:
        r = self.repo
        try:
            if kind == "candidate":
                r.insert_event(self.run_id, msg)
                self._release(msg.message_id)
            elif kind == "routing":
                r.insert_routing(msg)
            elif kind == "reasoning":
                r.insert_reasoning(msg)
                self._release(msg.message_id)
            elif kind == "verification":
                if r.get_event(msg.event_id) is None:
                    return self._park(msg.event_id, kind, msg)
                r.insert_verification(msg)
            elif kind == "incident":
                missing = next((e for e in msg.event_ids if r.get_event(e) is None), None)
                if missing is not None:
                    return self._park(missing, kind, msg)
                r.insert_incident(self.run_id, msg)
        except MissingParent:
            parent = msg.reasoning_result_id if kind == "verification" else msg.event_id
            self._park(parent, kind, msg)

    def _release(self, parent: str) -> None:
        parked = self._waiting.pop(parent, [])
        self._n_waiting -= len(parked)
        for kind, msg in parked:
            self._try(kind, msg)

    def _w_scene_states(self, states: list[SceneState], finished: list[tuple]) -> None:
        self.repo.insert_scene_states(self.run_id, states)
        for w in finished:
            self.repo.upsert_scene_summary(self.run_id, *w)

    @property
    def waiting(self) -> int:
        """Messages parked because their parent (candidate or reasoning result) has not been stored yet."""
        return self._n_waiting

    # ------------------------------------------------------------------ queueing
    def _flush_scene(self) -> None:
        """Queue the buffered SceneStates on the memory thread. FIFO executor: any later read sees them."""
        if self._scene_buf or self._scene_finished:
            self._writes.append(self._ex.submit(self._w_scene_states, self._scene_buf, self._scene_finished))
            self._scene_buf, self._scene_finished = [], []

    def _check_writes(self) -> None:
        while self._writes and self._writes[0].done():
            self._writes.popleft().result()  # raises a failed write's exception here, not never

    async def _queue(self, kind: str, msg) -> None:
        self._flush_scene()
        self._writes.append(self._ex.submit(self._try, kind, msg))
        self._check_writes()
        while len(self._writes) > self.max_inflight:
            await asyncio.wrap_future(self._writes[0])
            self._check_writes()

    async def _sql(self, fn: Callable, *args):
        self._flush_scene()
        self._check_writes()
        return await asyncio.wrap_future(self._ex.submit(fn, *args))

    def _sql_sync(self, fn: Callable, *args):
        self._flush_scene()
        return self._ex.submit(fn, *args).result()

    def submit(self, fn: Callable[[SqliteRepository], Any]):
        """Run fn(repo) on the memory thread, after every queued write (for the run recorder). Returns a Future."""
        self._flush_scene()
        return self._ex.submit(fn, self.repo)

    def _entry(self, event_id: str) -> _Recent:
        e = self._events.get(event_id)
        if e is None:
            e = self._events[event_id] = _Recent()
            while len(self._events) > self.recent_events_cap:
                self._events.popitem(last=False)
                self._events_evicted += 1
        else:
            self._events.move_to_end(event_id)
        return e

    # ------------------------------------------------------------------ writes
    async def record_scene_states(self, states: Sequence[SceneState]) -> None:
        for s in states:
            self._received += 1
            q = self._short.setdefault(s.camera_id, deque(maxlen=self.short_term_len))
            if len(q) == q.maxlen:
                self._evicted += 1
            q.append(s)
            self._high_water = max(self._high_water, len(q))
            f = self._facts.setdefault(s.camera_id, deque())
            f.extend((s.timestamp_unix, t) for t in s.tracks)
            while f and f[0][0] < s.timestamp_unix - self.facts_horizon_s:
                ts, _ = f.popleft()
                self._facts_dropped_upto[s.camera_id] = max(ts, self._facts_dropped_upto.get(s.camera_id, ts))
        if not self._scene_buf:
            self._scene_buf_since = time.monotonic()
        self._scene_buf.extend(states)
        self._scene_finished.extend(self._roll_summaries(states))
        if len(self._scene_buf) >= self.scene_batch or time.monotonic() - self._scene_buf_since >= self.scene_flush_s:
            self._flush_scene()
        self._check_writes()

    async def record_candidate(self, candidate: EventCandidate) -> EventRecord:
        self._received += 1
        self._n_candidates += 1
        e = self._entry(candidate.message_id)
        e.candidate = candidate
        await self._queue("candidate", candidate)
        return derive_record(candidate, e.routing, e.reasoning, e.verification, e.incident_id)

    async def record_routing(self, decision: RoutingDecision) -> None:
        self._received += 1
        self._entry(decision.event_id).routing.append(decision)  # all kept; the latest is current
        await self._queue("routing", decision)

    async def record_reasoning(self, result: ReasoningResult) -> None:
        """Insert-only per result, as InMemoryMemory: recording the same result twice raises ValueError."""
        self._received += 1
        if result.message_id in self._result_ids:
            raise ValueError(f"reasoning result {result.message_id} already recorded; reasoning is insert-only")
        self._result_ids.add(result.message_id)
        self._entry(result.event_id).reasoning.append(result)
        await self._queue("reasoning", result)

    async def record_verification(self, result: VerificationResult) -> None:
        self._received += 1
        self._entry(result.event_id).verification = result
        await self._queue("verification", result)

    async def record_incident(self, incident: IncidentRecord) -> None:
        self._received += 1
        for eid in incident.event_ids:  # also before the event itself arrives, as the SQL side parks it
            e = self._entry(eid)
            if e.incident_id is None:
                e.incident_id = incident.incident_id
        await self._queue("incident", incident)

    # ------------------------------------------------------------------ reads
    async def get_event(self, event_id: str) -> EventRecord | None:
        e = self._events.get(event_id)
        if e is not None and e.candidate is not None:
            return derive_record(e.candidate, e.routing, e.reasoning, e.verification, e.incident_id)
        self._events_from_sql += 1
        return await self._sql(self.repo.get_event, event_id)

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        return await self._sql(self.repo.query_events, query, self.run_id)

    async def track_facts(self, camera_ids: Sequence[str], t_start_unix: float, t_end_unix: float) -> TrackFacts:
        cams = list(camera_ids)
        if all(t_start_unix > self._facts_dropped_upto.get(c, -math.inf) for c in cams):
            tracks = [t for c in cams for ts, t in self._facts.get(c, ()) if t_start_unix <= ts <= t_end_unix]
            return TrackFacts(camera_ids=cams, t_start_unix=t_start_unix, t_end_unix=t_end_unix, tracks=tracks)
        self._facts_from_sql += 1
        return await self._sql(self.repo.track_facts, self.run_id, cams, t_start_unix, t_end_unix)

    def routing_history(self, event_id: str) -> list[RoutingDecision]:
        e = self._events.get(event_id)
        if e is not None and e.candidate is not None:
            return list(e.routing)
        return self._sql_sync(self.repo.routing_history, event_id)

    def reasoning_attempts(self, event_id: str) -> list[ReasoningResult]:
        e = self._events.get(event_id)
        if e is not None and e.candidate is not None:
            return list(e.reasoning)
        return self._sql_sync(self.repo.reasoning_attempts, event_id)

    @property
    def incidents(self) -> list[IncidentRecord]:
        return self._sql_sync(self.repo.incidents, self.run_id)

    def short_term(self, camera_id: str) -> Sequence[SceneState]:
        return tuple(self._short.get(camera_id, ()))

    async def scene_summary(self, camera_id: str, window_s: float) -> str:
        """Same text as InMemoryMemory.scene_summary; events counted over the recent-event cache."""
        recent = self.short_term(camera_id)
        if not recent:
            return f"{camera_id}: no observations"
        t_end = recent[-1].timestamp_unix
        labels = Counter(t.label for s in recent if s.timestamp_unix >= t_end - window_s for t in s.tracks)
        events = sum(1 for e in self._events.values() if e.candidate is not None
                     and camera_id in e.candidate.camera_ids and e.candidate.t_end_unix >= t_end - window_s)
        parts = ", ".join(f"{n} {lab} observations" for lab, n in labels.most_common()) or "no tracks"
        return f"{camera_id}, last {window_s:g} s: {parts}; {events} events"

    # ------------------------------------------------------------------ deterministic rolling summaries
    def _roll_summaries(self, states: Sequence[SceneState]) -> list[tuple]:
        """Per camera, fixed windows of summary_window_s scene seconds from the first frame of the run.
        A window is written when the camera's next window starts, and at close."""
        finished = []
        for s in states:
            if self._summary_origin is None:
                self._summary_origin = s.timestamp_unix
            k = math.floor((s.timestamp_unix - self._summary_origin) / self.summary_window_s)
            cur = self._windows.get(s.camera_id)
            if cur is not None and cur[0] != k:
                finished.append(self._summary_row(s.camera_id, *cur))
                cur = None
            if cur is None:
                cur = (k, Counter(), {})
                self._windows[s.camera_id] = cur
            for t in s.tracks:
                cur[1][t.label] += 1
                cur[2].setdefault(t.label, set()).add(t.track_id)
        return finished

    def _summary_row(self, camera_id: str, k: int, obs: Counter, tracks: dict[str, set[str]]) -> tuple:
        assert self._summary_origin is not None
        w0 = self._summary_origin + k * self.summary_window_s
        w1 = w0 + self.summary_window_s
        rel0, rel1 = k * self.summary_window_s, (k + 1) * self.summary_window_s
        counts = {"tracks": {lab: len(ids) for lab, ids in sorted(tracks.items())},
                  "observations": dict(sorted(obs.items()))}
        parts = [f"{len(tracks[lab])} {lab} track{'s' if len(tracks[lab]) != 1 else ''} "
                 f"({obs[lab]} observation{'s' if obs[lab] != 1 else ''})"
                 for lab in sorted(tracks, key=lambda lab: (-len(tracks[lab]), lab))]
        text = f"{camera_id}, {rel0:g}-{rel1:g} s: " + ("; ".join(parts) if parts else "no tracks")
        return camera_id, w0, w1, counts, text

    # ------------------------------------------------------------------ status, close
    def stats(self) -> ChannelStats:
        """As InMemoryMemory: published = items received, delivered = items received, dropped = short-term evictions."""
        return ChannelStats(published=self._received, delivered=self._received, dropped=self._evicted,
                            high_water=self._high_water)

    def status(self) -> AgentStatus:
        return _status(AgentName.MEMORY, LoopSide.SLOW, self._received, received=self._received,
                       events=self._n_candidates, short_term_evicted=self._evicted,
                       waiting_for_parent=self.waiting, writes_queued=len(self._writes),
                       recent_events_evicted=self._events_evicted, events_read_from_sql=self._events_from_sql,
                       facts_read_from_sql=self._facts_from_sql)

    def close(self) -> dict[str, int]:
        """Write open summary windows, end the run, close the connection. Returns what was left unwritten."""
        if self._closed:
            return {"waiting_for_parent": 0}
        self._flush_scene()
        rows = [self._summary_row(cam, *w) for cam, w in self._windows.items()]
        self._windows.clear()

        def finish(repo: SqliteRepository) -> int:
            for w in rows:
                repo.upsert_scene_summary(self.run_id, *w)
            if self._waiting:
                repo.put_artifact(self.run_id, "memory_unwritten", {
                    "waiting_for_parent": {p: [k for k, _ in v] for p, v in self._waiting.items()}})
            repo.end_run(self.run_id)
            left = self._n_waiting
            repo.close()
            return left

        left = self._ex.submit(finish, self.repo).result()
        self._ex.shutdown(wait=True)
        while self._writes:
            self._writes.popleft().result()
        self._closed = True
        return {"waiting_for_parent": left}

    def put_artifact(self, name: str, doc) -> None:
        """Attach a named JSON document (report, routing log, machine) to this run."""
        self._sql_sync(self.repo.put_artifact, self.run_id, name, json.loads(json.dumps(doc, default=str)))
