"""Persistence interface for MemoryAgent. Phase 3 implements SqliteRepository.

The repository is synchronous and owned by one thread, because a sqlite3
connection is not shared across threads. MemoryAgent wraps it with async
methods that dispatch to that thread.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from models.messages import (
    EventCandidate,
    EventQuery,
    EventRecord,
    IncidentRecord,
    ReasoningResult,
    RoutingDecision,
    SceneState,
    TrackFacts,
    VerificationResult,
)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class EventRepository(ABC):
    @abstractmethod
    def apply_schema(self) -> None: ...

    @abstractmethod
    def begin_run(self, run_id: str, clip_set_id: str, playback_mode: str, config_json: str) -> None: ...

    @abstractmethod
    def end_run(self, run_id: str) -> None: ...

    @abstractmethod
    def insert_scene_states(self, run_id: str, states: Sequence[SceneState]) -> None:
        """Upsert tracks and insert track_observations in one transaction."""

    @abstractmethod
    def insert_event(self, run_id: str, candidate: EventCandidate) -> EventRecord:
        """events + event_cameras + event_objects + evidence + event_evidence,
        in one transaction. A candidate without evidence cannot exist (schema)."""

    @abstractmethod
    def insert_routing(self, decision: RoutingDecision) -> None: ...

    @abstractmethod
    def insert_reasoning(self, result: ReasoningResult) -> None: ...

    @abstractmethod
    def insert_verification(self, result: VerificationResult) -> None: ...

    @abstractmethod
    def insert_incident(self, run_id: str, incident: IncidentRecord) -> None: ...

    @abstractmethod
    def record_metric(self, run_id: str, name: str, value: float, unit: str, n_samples: int) -> None:
        """Only measured values. A metric that was never measured has no row."""

    @abstractmethod
    def get_event(self, event_id: str) -> EventRecord | None: ...

    @abstractmethod
    def query_events(self, query: EventQuery) -> list[EventRecord]: ...

    @abstractmethod
    def track_facts(self, run_id: str, camera_ids: Sequence[str], t_start_unix: float, t_end_unix: float) -> TrackFacts: ...

    @abstractmethod
    def close(self) -> None: ...
