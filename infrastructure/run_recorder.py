"""RunRecorder: makes a pipeline run replayable from one SQLite database (Review Phase 2 Step 1).

What it writes (schema v2 tables), all through SqliteMemory's single memory thread:
  bus_log           every bus publish, captured by the EventBus observer hook (the bus's own log is a bounded
                    deque, so polling it could miss entries; the observer sees every one)
  trace_hops        per-event hop lists from the Tracer, rewritten whenever an event gains hops
  agent_status_log  Pipeline.status() for every agent, once per status interval and once at the end
  run_artifacts     the routing log and anything the caller attaches (report, machine, condition)

Bounds: captured bus entries wait in a buffer of at most `max_pending`; past that, entries are counted as
dropped (reported in the `recorder` artifact), never silently lost. Nothing here runs on the fast loop's work:
the observer only appends to a deque, and writes happen on the memory thread.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agents.memory_agent import SqliteMemory
from infrastructure.event_bus import EventBus, LogEntry

_REPO = Path(__file__).resolve().parent.parent


class RunRecorder:
    def __init__(self, memory: SqliteMemory, interval_s: float, max_pending: int = 50_000):
        self.memory = memory
        self.run_id = memory.run_id
        self.interval_s = interval_s
        self.max_pending = max_pending
        self._bus: EventBus | None = None
        self._tracer = None
        self._status_fn: Callable[[], dict] | None = None
        self._pending: deque[LogEntry] = deque()
        self._dropped = 0
        self._written = 0
        self._status_seq = 0
        self._trace_lens: dict[str, int] = {}
        self._scene_unix: float | None = None
        self._stop: asyncio.Event | None = None  # created in start(), inside the running loop
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------ wiring
    def observe(self, topic: str, msg: object) -> None:
        """EventBus observer. Called right after the bus appended its LogEntry, so bus.log[-1] is that entry."""
        if self._bus is None:
            return
        if len(self._pending) >= self.max_pending:
            self._dropped += 1
            return
        entry = self._bus.log[-1]
        self._pending.append(entry)
        if entry.message_type == "SceneState":
            self._scene_unix = entry.timestamp_unix if self._scene_unix is None else max(self._scene_unix,
                                                                                          entry.timestamp_unix)

    def attach(self, bus: EventBus, tracer, status_fn: Callable[[], dict]) -> None:
        """bus must have been built with observer=recorder.observe."""
        self._bus, self._tracer, self._status_fn = bus, tracer, status_fn

    # ------------------------------------------------------------------ loop
    async def _loop(self) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass
            await self._flush_once()

    def start(self) -> None:
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="run-recorder")

    async def stop(self, routing_log: list | None = None, extra: dict[str, Any] | None = None) -> dict[str, int]:
        """Final flush: remaining bus entries, every trace, a last status sample, the routing log."""
        if self._stop is not None:
            self._stop.set()
        if self._task is not None:
            await self._task
        await self._flush_once()
        summary = {"bus_entries_written": self._written, "bus_entries_dropped": self._dropped,
                   "status_samples": self._status_seq, "traced_events": len(self._trace_lens),
                   "max_pending": self.max_pending}
        docs = {"recorder": summary, **(extra or {})}
        if routing_log is not None:
            docs["routing_log"] = [asdict(r) for r in routing_log]
        for name, doc in docs.items():
            await asyncio.wrap_future(self.memory.submit(lambda repo, n=name, d=doc: repo.put_artifact(self.run_id, n, d)))
        return summary

    async def _flush_once(self) -> None:
        entries = []
        while self._pending:
            entries.append(self._pending.popleft())
        traces = []
        if self._tracer is not None:
            for eid in self._tracer.event_ids():
                hops = self._tracer.trace(eid)
                if len(hops) != self._trace_lens.get(eid):
                    self._trace_lens[eid] = len(hops)
                    traces.append((eid, hops))
        statuses = []
        if self._status_fn is not None:
            for st in self._status_fn().values():
                self._status_seq += 1
                statuses.append((self._status_seq, st))
        scene = self._scene_unix
        run_id = self.run_id

        def write(repo) -> int:
            n = repo.insert_bus_log(run_id, entries) if entries else 0
            for eid, hops in traces:
                repo.replace_trace(run_id, eid, hops)
            for seq, st in statuses:
                repo.insert_agent_status(run_id, seq, st, scene)
            return n

        self._written += await asyncio.wrap_future(self.memory.submit(write))


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}"


def open_memory(settings, db: Path, run_id: str, fps: float, playback_mode: str):
    """SqliteMemory for one run in `db` (created with schema v2 if absent)."""
    from agents.memory_agent import SqliteMemory

    db.parent.mkdir(parents=True, exist_ok=True)
    return SqliteMemory(db, run_id, short_term_s=settings.memory_short_term_s, fps=fps,
                        clip_set_id=Path(settings.clip_set_path).stem, playback_mode=playback_mode,
                        config_json=json.dumps({**settings.safe_dump(), "data_root": portable_path(settings.data_root)},
                                               default=str), code_version=code_version(),
                        summary_window_s=settings.memory_short_term_s)


def portable_path(path) -> str:  # type: ignore[no-untyped-def]
    """A path inside the repo as repo-relative POSIX text (stored in databases that may be committed or moved
    between the Mac and Windows); any other path unchanged."""
    p, root = Path(path).resolve(), _REPO
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return str(p)


def code_version() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=_REPO).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5,
                               cwd=_REPO).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return (sha + ("+uncommitted" if dirty else "")) or None
