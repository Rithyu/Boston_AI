"""Phase 3 stand-ins for Router, Reasoner, Verifier and Memory.

Each is a real implementation of its real interface (agents/base.py) that returns
canned data, so it can be swapped for the Phase 4-6 implementation without
changing a single caller. Nothing here calls a model, the network or a database.

  StubRouter          always routes LOCAL, with a reason string; SKIP on saturation or failure
  StubReasoner        a valid ReasoningResult with a fixed description, uncertainty=uncertain
  StubVerifier        a valid VerificationResult, always uncertain (no claims to check)
  InMemoryMemory      dict-backed store with the real method signatures; short-term history
                      bounded per camera (D-038); long-term is an in-process stand-in for SQLite
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter, deque
from collections.abc import Sequence

from agents.base import MemoryAgent, ReasonerAgent, RouterAgent, VerifierAgent
from infrastructure.event_bus import ChannelStats
from models.events import (
    AgentName,
    AgentState,
    BackendKind,
    EventStatus,
    LoopSide,
    RouteChoice,
    UncertaintyLevel,
    VerificationVerdict,
)
from models.messages import (
    GLOBAL_CAMERA_ID,
    AgentStatus,
    EventCandidate,
    EventQuery,
    EventRecord,
    IncidentRecord,
    ObjectTrack,
    ReasoningRequest,
    ReasoningResult,
    RoutingContext,
    RoutingDecision,
    RoutingInputs,
    SceneState,
    TrackFacts,
    VerificationResult,
)


def _status(agent: AgentName, loop: LoopSide, n: int, **counters: int) -> AgentStatus:
    return AgentStatus(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=agent, agent=agent,
                       loop=loop, state=AgentState.RUNNING if n else AgentState.STARTING, counters=counters)


class StubRouter(RouterAgent):
    def __init__(self, request_deadline_s: float):
        """request_deadline_s: wall seconds a request stays wanted (config: vlm_local_timeout_s)."""
        self.request_deadline_s = request_deadline_s
        self.decisions = 0

    def decide(self, candidate: EventCandidate, context: RoutingContext) -> RoutingDecision:
        self.decisions += 1
        return self._decision(candidate, context, RouteChoice.LOCAL, "stub_always_local",
                              "Phase 3 stub router: every candidate goes to the local backend")

    def build_request(self, candidate: EventCandidate, decision: RoutingDecision,
                      wall_now_unix: float) -> ReasoningRequest | None:
        if decision.route not in (RouteChoice.LOCAL, RouteChoice.CLOUD):
            return None
        return ReasoningRequest(
            camera_id=candidate.camera_id, timestamp_unix=candidate.timestamp_unix, source_agent=AgentName.ROUTER,
            event_id=candidate.message_id, routing_decision_id=decision.message_id,
            backend=BackendKind.LOCAL if decision.route is RouteChoice.LOCAL else BackendKind.CLOUD,
            evidence=list(candidate.evidence)[:8], prompt_id="stub.describe",
            question=f"Describe what happens: {candidate.reason}"[:2000],
            deadline_unix=wall_now_unix + self.request_deadline_s)

    def on_reasoner_saturated(self, candidate: EventCandidate, decision: RoutingDecision) -> RoutingDecision:
        return RoutingDecision(
            camera_id=decision.camera_id, timestamp_unix=decision.timestamp_unix, source_agent=AgentName.ROUTER,
            event_id=decision.event_id, route=RouteChoice.SKIP, reason_code="reasoner_saturated",
            reason="reasoning_requests refused the request (queue full); event stays recorded without reasoning",
            inputs=decision.inputs, fallback_from=decision.route)

    def on_evicted(self, candidate: EventCandidate, decision: RoutingDecision | None,
                   context: RoutingContext) -> RoutingDecision:
        return self._decision(candidate, context, RouteChoice.SKIP, "evicted_lowest_priority",
                              "evicted from the queue by a more urgent item; event stays recorded without reasoning",
                              fallback_from=decision.route if decision is not None else None)

    def on_backend_failure(self, failed: ReasoningResult, candidate: EventCandidate,
                           context: RoutingContext) -> RoutingDecision:
        return self._decision(candidate, context, RouteChoice.SKIP, "backend_failed",
                              f"stub router: {failed.backend.value} backend failed: {failed.error}"[:500],
                              fallback_from=RouteChoice.LOCAL)

    def status(self) -> AgentStatus:
        return _status(AgentName.ROUTER, LoopSide.SLOW, self.decisions, decisions=self.decisions)

    def _decision(self, c: EventCandidate, ctx: RoutingContext, route: RouteChoice, code: str, reason: str,
                  fallback_from: RouteChoice | None = None) -> RoutingDecision:
        inputs = RoutingInputs(
            complexity=0.0,  # canned: the stub does not assess complexity
            trigger_confidence=c.trigger_confidence, local_available=ctx.local_available,
            cloud_available=ctx.cloud_available, local_queue_depth=ctx.local_queue_depth,
            cloud_calls_remaining=ctx.cloud_calls_remaining, budget_remaining_usd=ctx.budget_remaining_usd,
            candidate_age_s=max(0.0, ctx.now_scene_unix - c.timestamp_unix))
        return RoutingDecision(camera_id=c.camera_id, timestamp_unix=ctx.now_scene_unix, source_agent=AgentName.ROUTER,
                               event_id=c.message_id, route=route, reason_code=code, reason=reason, inputs=inputs,
                               fallback_from=fallback_from)


class StubReasoner(ReasonerAgent):
    DESCRIPTION = "Phase 3 stub reasoner: no model was called; this description is canned."

    def __init__(self, latency_s: float = 0.0, fail: bool = False):
        """latency_s: how long each call awaits (tests use it to model a slow backend). fail: return errors."""
        self.latency_s = latency_s
        self.fail = fail
        self.calls = 0

    async def reason(self, request: ReasoningRequest) -> ReasoningResult:
        t = time.perf_counter()
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        self.calls += 1
        common = dict(camera_id=request.camera_id, timestamp_unix=request.timestamp_unix,
                      source_agent=AgentName.REASONER, request_id=request.message_id, event_id=request.event_id,
                      backend=request.backend, model="stub", evidence=list(request.evidence),
                      latency_ms=(time.perf_counter() - t) * 1000)
        if self.fail:
            return ReasoningResult(raw_text="", uncertainty=UncertaintyLevel.INSUFFICIENT_EVIDENCE,
                                   error="stub backend configured to fail", **common)
        return ReasoningResult(raw_text=self.DESCRIPTION, description=self.DESCRIPTION, claims=[],
                               uncertainty=UncertaintyLevel.UNCERTAIN, **common)

    def status(self) -> AgentStatus:
        return _status(AgentName.REASONER, LoopSide.SLOW, self.calls, calls=self.calls)


class StubVerifier(VerifierAgent):
    def __init__(self) -> None:
        self.verified = 0

    def verify(self, result: ReasoningResult, facts: TrackFacts) -> VerificationResult:
        self.verified += 1
        return VerificationResult(
            camera_id=result.camera_id, timestamp_unix=result.timestamp_unix, source_agent=AgentName.VERIFIER,
            reasoning_result_id=result.message_id, event_id=result.event_id, verdict=VerificationVerdict.UNCERTAIN,
            checks=[], checked_against=[t.track_id for t in facts.tracks][:200])

    def status(self) -> AgentStatus:
        return _status(AgentName.VERIFIER, LoopSide.SLOW, self.verified, verified=self.verified)


class InMemoryMemory(MemoryAgent):
    """Dicts instead of SQLite. Short-term SceneState history is bounded per camera (maxlen = short_term_s * fps)."""

    def __init__(self, short_term_s: float, fps: float):
        self.short_term_len = max(1, round(short_term_s * fps))
        self._short: dict[str, deque[SceneState]] = {}
        self._tracks: dict[str, list[tuple[float, ObjectTrack]]] = {}
        self._candidates: dict[str, EventCandidate] = {}
        self._routing: dict[str, list[RoutingDecision]] = {}
        self._reasoning: dict[str, list[ReasoningResult]] = {}
        self._result_ids: set[str] = set()
        self._verification: dict[str, VerificationResult] = {}
        self.incidents: list[IncidentRecord] = []
        self._received = 0
        self._high_water = 0
        self._evicted = 0

    # writes
    async def record_scene_states(self, states: Sequence[SceneState]) -> None:
        for s in states:
            self._received += 1
            q = self._short.setdefault(s.camera_id, deque(maxlen=self.short_term_len))
            if len(q) == q.maxlen:
                self._evicted += 1
            q.append(s)
            self._high_water = max(self._high_water, len(q))
            self._tracks.setdefault(s.camera_id, []).extend((s.timestamp_unix, t) for t in s.tracks)

    async def record_candidate(self, candidate: EventCandidate) -> EventRecord:
        self._received += 1
        self._candidates[candidate.message_id] = candidate
        record = await self.get_event(candidate.message_id)
        assert record is not None
        return record

    async def record_routing(self, decision: RoutingDecision) -> None:
        self._received += 1
        self._routing.setdefault(decision.event_id, []).append(decision)  # all kept; the latest is current

    async def record_reasoning(self, result: ReasoningResult) -> None:
        """Insert-only per result. One event can have several (a failed cloud call, then the local fallback)."""
        self._received += 1
        if result.message_id in self._result_ids:
            raise ValueError(f"reasoning result {result.message_id} already recorded; reasoning is insert-only")
        self._result_ids.add(result.message_id)
        self._reasoning.setdefault(result.event_id, []).append(result)

    async def record_verification(self, result: VerificationResult) -> None:
        self._received += 1
        self._verification[result.event_id] = result

    async def record_incident(self, incident: IncidentRecord) -> None:
        self._received += 1
        self.incidents.append(incident)

    # reads
    async def get_event(self, event_id: str) -> EventRecord | None:
        c = self._candidates.get(event_id)
        if c is None:
            return None
        decisions, attempts = self._routing.get(event_id, []), self._reasoning.get(event_id, [])
        routing = decisions[-1] if decisions else None
        ok = [r for r in attempts if r.error is None]
        reasoning = ok[-1] if ok else (attempts[-1] if attempts else None)  # latest success, else latest failure
        verification = self._verification.get(event_id)
        if verification is not None and (reasoning is None or verification.reasoning_result_id != reasoning.message_id):
            verification = None  # not yet consistent: the reasoning it refers to has not arrived
        if verification is not None:
            status = EventStatus.VERIFIED
        elif reasoning is not None and reasoning.error is None:
            status = EventStatus.REASONED
        elif routing is not None and routing.route is not RouteChoice.SKIP and reasoning is not None \
                and routing.emitted_at_perf > reasoning.emitted_at_perf:
            status = EventStatus.ROUTED  # a fallback request is in flight after a failed attempt
        elif reasoning is not None:
            status = EventStatus.FAILED  # every attempt failed (reasoning_unavailable)
        elif routing is not None:
            status = EventStatus.SKIPPED if routing.route is RouteChoice.SKIP else EventStatus.ROUTED
        else:
            status = EventStatus.RECORDED
        return EventRecord(camera_id=c.camera_id, timestamp_unix=c.timestamp_unix, source_agent=AgentName.MEMORY,
                           event_id=event_id, status=status, candidate=c, routing=routing, reasoning=reasoning,
                           verification=verification)

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        out = []
        for eid, c in self._candidates.items():
            if query.event_ids is not None and eid not in query.event_ids:
                continue
            if query.camera_ids is not None and not set(c.camera_ids) & set(query.camera_ids):
                continue
            if query.event_types is not None and c.event_type not in query.event_types:
                continue
            if query.t_from_unix is not None and c.t_end_unix < query.t_from_unix:
                continue
            if query.t_to_unix is not None and c.t_start_unix > query.t_to_unix:
                continue
            rec = await self.get_event(eid)
            if rec is not None:
                out.append(rec)
        out.sort(key=lambda r: r.candidate.t_start_unix)
        return out[: query.limit]

    async def track_facts(self, camera_ids: Sequence[str], t_start_unix: float, t_end_unix: float) -> TrackFacts:
        tracks = [t for cam in camera_ids for ts, t in self._tracks.get(cam, []) if t_start_unix <= ts <= t_end_unix]
        return TrackFacts(camera_ids=list(camera_ids), t_start_unix=t_start_unix, t_end_unix=t_end_unix, tracks=tracks)

    def routing_history(self, event_id: str) -> list[RoutingDecision]:
        return list(self._routing.get(event_id, []))

    def reasoning_attempts(self, event_id: str) -> list[ReasoningResult]:
        return list(self._reasoning.get(event_id, []))

    def short_term(self, camera_id: str) -> Sequence[SceneState]:
        return tuple(self._short.get(camera_id, ()))

    async def scene_summary(self, camera_id: str, window_s: float) -> str:
        recent = self.short_term(camera_id)
        if not recent:
            return f"{camera_id}: no observations"
        t_end = recent[-1].timestamp_unix
        labels = Counter(t.label for s in recent if s.timestamp_unix >= t_end - window_s for t in s.tracks)
        events = sum(1 for c in self._candidates.values()
                     if camera_id in c.camera_ids and c.t_end_unix >= t_end - window_s)
        parts = ", ".join(f"{n} {lab} observations" for lab, n in labels.most_common()) or "no tracks"
        return f"{camera_id}, last {window_s:g} s: {parts}; {events} events"

    def stats(self) -> ChannelStats:
        """Ingestion counts: published = items received, delivered = items stored, dropped = short-term evictions."""
        return ChannelStats(published=self._received, delivered=self._received, dropped=self._evicted,
                            high_water=self._high_water)

    def status(self) -> AgentStatus:
        return _status(AgentName.MEMORY, LoopSide.SLOW, self._received, received=self._received,
                       events=len(self._candidates), short_term_evicted=self._evicted)
