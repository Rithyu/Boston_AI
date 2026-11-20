"""Abstract interfaces for the six agents (rule 1, rule 10).

Phase 0 contains no implementations. Each concrete agent will live in its
own module (agents/perception.py, ...) and subclass one interface here.

Design rules encoded here:

* Agent logic is a set of plain methods that take a message and return a
  message. Wiring to channels lives in the runtime (main.py), so every
  agent can be unit-tested by calling methods directly with no bus.
* Fast-loop agents (Perception, Trigger) subclass FastLoopAgent. Its
  __init_subclass__ rejects any coroutine method, so a fast-loop agent
  cannot `await` anything, a VLM included (rule 2).
* Slow-loop agents may be async where they do I/O.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from infrastructure.video_manager import DecodedFrame
from models.events import AgentName, LoopSide
from models.messages import (
    AgentStatus,
    EventCandidate,
    EventQuery,
    EventRecord,
    IncidentRecord,
    ReasoningRequest,
    ReasoningResult,
    RoutingContext,
    RoutingDecision,
    SceneState,
    TrackFacts,
    VerificationResult,
)


class Agent(ABC):
    name: ClassVar[AgentName]
    loop_side: ClassVar[LoopSide]

    @abstractmethod
    def status(self) -> AgentStatus:
        """Current heartbeat. Metrics not yet collected are None (rule 8)."""


class FastLoopAgent(Agent):
    """Base for agents on the per-frame path. Coroutine methods are forbidden."""

    loop_side: ClassVar[LoopSide] = LoopSide.FAST

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for attr, value in vars(cls).items():
            fn = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
            if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
                raise TypeError(
                    f"{cls.__name__}.{attr} is async; fast-loop agents may not await (rule 2)"
                )


class SlowLoopAgent(Agent):
    loop_side: ClassVar[LoopSide] = LoopSide.SLOW


# --------------------------------------------------------------------------
# Fast loop
# --------------------------------------------------------------------------


class PerceptionAgent(FastLoopAgent):
    """Detect and track objects on every frame it is given.

    Input:  a batch of DecodedFrames, at most one per camera
    Output: one SceneState per input frame, same order
    Runs on: the dedicated single-thread detector executor (never the
             shared default executor), so slow-loop work cannot queue
             ahead of it.
    Track ids: '<camera_id>:<int>', unique per camera within a run.
    """

    name: ClassVar[AgentName] = AgentName.PERCEPTION

    @abstractmethod
    def process_batch(self, frames: Sequence[DecodedFrame]) -> list[SceneState]:
        """Detector + per-camera tracker. Synchronous and CPU-bound. Must
        not raise on an empty frame or zero detections."""

    @abstractmethod
    def reset(self, camera_id: str | None = None) -> None:
        """Drop tracker state for one camera, or for all cameras."""


class TriggerRule(ABC):
    """One configurable rule. Pure: state in, candidates out. Rules keep
    their own bounded history (e.g. per-track dwell)."""

    rule_id: str  # e.g. "zone.entry", "track.stationary"

    @abstractmethod
    def on_scene_state(self, state: SceneState) -> list[EventCandidate]: ...

    def on_tick(self, now_scene_unix: float) -> list[EventCandidate]:
        """Temporal rules (timeouts, periodic keyframes). Default: none."""
        return []

    def on_end_of_stream(self, end_scene_unix: float) -> list[EventCandidate]:
        """A prerecorded stream has ended: close open episodes (e.g. a stationary
        dwell still running at the last frame). Default: none."""
        return []


class TriggerAgent(FastLoopAgent):
    """Detect meaningful change and emit EventCandidates with the reason.

    Mechanisms: per-camera track rules (appearance, disappearance, zone
    entry/exit, stationary, interaction), generic visual change, and
    periodic keyframe inspection. Every rule sees one camera's tracks and
    emits candidates with one camera_id; cross-camera claims belong to the
    correlation service (D-030). Cooldowns and de-duplication live here,
    so the same physical event does not fire on every frame.

    Budget: Trigger runs inline on the fast loop and must stay cheap
    (target < 2 ms per SceneState; measured, not assumed).
    """

    name: ClassVar[AgentName] = AgentName.TRIGGER

    @property
    @abstractmethod
    def rules(self) -> Sequence[TriggerRule]: ...

    @abstractmethod
    def on_scene_state(self, state: SceneState) -> list[EventCandidate]: ...

    @abstractmethod
    def on_tick(self, now_scene_unix: float) -> list[EventCandidate]: ...

    def on_end_of_stream(self, end_scene_unix: float) -> list[EventCandidate]:
        """A prerecorded stream has ended: emit what open episodes have become. Default: none."""
        return []


# --------------------------------------------------------------------------
# Slow loop
# --------------------------------------------------------------------------


class RouterAgent(SlowLoopAgent):
    """Decide LOCAL / CLOUD / MORE_EVIDENCE / SKIP for each candidate.

    Every call returns a RoutingDecision carrying reason_code, reason and
    an inputs snapshot. All decisions are logged, including SKIPs.
    Deterministic given (candidate, context), so it is unit-testable as a table.
    """

    name: ClassVar[AgentName] = AgentName.ROUTER

    @abstractmethod
    def decide(self, candidate: EventCandidate, context: RoutingContext) -> RoutingDecision: ...

    @abstractmethod
    def build_request(
        self, candidate: EventCandidate, decision: RoutingDecision, wall_now_unix: float
    ) -> ReasoningRequest | None:
        """None unless decision.route is LOCAL or CLOUD."""

    @abstractmethod
    def on_reasoner_saturated(self, candidate: EventCandidate, decision: RoutingDecision) -> RoutingDecision:
        """The reasoning_requests channel refused the request (DROP_NEWEST, docs/ARCHITECTURE.md section 3).
        Return the SKIP decision to record instead, with reason_code=reasoner_saturated."""

    @abstractmethod
    def on_evicted(self, candidate: EventCandidate, decision: RoutingDecision | None,
                   context: RoutingContext) -> RoutingDecision:
        """A queued candidate (decision None) or request was evicted by a more urgent one (DROP_LOWEST_PRIORITY,
        D-040). Return the SKIP decision to record, with reason_code=evicted_lowest_priority."""

    @abstractmethod
    def on_backend_failure(
        self, failed: ReasoningResult, candidate: EventCandidate, context: RoutingContext
    ) -> RoutingDecision:
        """Fallback after a failed call: cloud->local, local->SKIP (with reason).
        Rule 7: a cloud outage must never stop local processing."""


class ReasonerAgent(SlowLoopAgent):
    """Interpret selected evidence with a VLM and return structured claims.

    Never raises on backend failure. It returns a ReasoningResult with
    `error` set and uncertainty=insufficient_evidence. raw_text is stored
    verbatim. Claims are split into observation and inference.
    """

    name: ClassVar[AgentName] = AgentName.REASONER

    @abstractmethod
    async def reason(self, request: ReasoningRequest) -> ReasoningResult: ...


class VerifierAgent(SlowLoopAgent):
    """Check each claim against recorded tracks and evidence.

    Pure and deterministic. Verdict rules: any unsupported observation makes
    the result unsupported. All checkable observations supported (and at
    least one) makes it supported. Anything else is uncertain. Inference
    claims are never 'supported', only uncertain or unsupported (when they
    contradict a fact).
    """

    name: ClassVar[AgentName] = AgentName.VERIFIER

    @abstractmethod
    def verify(self, result: ReasoningResult, facts: TrackFacts) -> VerificationResult: ...


class MemoryAgent(SlowLoopAgent):
    """SQLite long-term store, bounded short-term cache, retrieval for chat.

    All SQLite work happens on one dedicated thread (one connection). The
    async methods hand work to that thread and never block the event loop.
    """

    name: ClassVar[AgentName] = AgentName.MEMORY

    # writes
    @abstractmethod
    async def record_scene_states(self, states: Sequence[SceneState]) -> None:
        """Batch-insert track observations (used by the Verifier)."""

    @abstractmethod
    async def record_candidate(self, candidate: EventCandidate) -> EventRecord: ...

    @abstractmethod
    async def record_routing(self, decision: RoutingDecision) -> None: ...

    @abstractmethod
    async def record_reasoning(self, result: ReasoningResult) -> None:
        """Insert-only. Reasoning rows are immutable."""

    @abstractmethod
    async def record_verification(self, result: VerificationResult) -> None: ...

    @abstractmethod
    async def record_incident(self, incident: IncidentRecord) -> None: ...

    # reads
    @abstractmethod
    async def get_event(self, event_id: str) -> EventRecord | None: ...

    @abstractmethod
    async def query_events(self, query: EventQuery) -> list[EventRecord]: ...

    @abstractmethod
    async def track_facts(self, camera_ids: Sequence[str], t_start_unix: float, t_end_unix: float) -> TrackFacts: ...

    @abstractmethod
    def short_term(self, camera_id: str) -> Sequence[SceneState]:
        """Bounded recent history (fixed-size deque per camera). Synchronous, in-memory."""

    @abstractmethod
    async def scene_summary(self, camera_id: str, window_s: float) -> str:
        """Rolling deterministic summary (counts per label, events) for a window."""
