"""TriageRouter: which candidates earn a VLM call, and on which backend (Phase 4, D-040).

Arrival outruns a real VLM (D-038 correction), so routing is triage first, local vs cloud second.
Every candidate is recorded and scored whatever happens here (D-013); this decides only who gets a call.

decide(), in order. The first rule that fires decides, and its reason_code is logged:
  1. stale              scene-time age > router_max_candidate_age_s
  2. low_track_quality  trigger_confidence (the track's mean detection confidence) < G (class-agnostic)
  3. coalesced          a call was already made for one of the same tracks within W s at equal or higher
                        urgency (priority number <= this one's). A more urgent candidate is never coalesced
                        by a less urgent one: in arrival order that deleted every zone entry (D-040)
  4. backend:
     multi_object       >= 2 tracks or >= 2 cameras, and the cloud is usable           -> CLOUD
     local_unavailable  local down, cloud usable                                       -> CLOUD
     no_backend         neither usable                                                 -> SKIP
     local_too_slow     the last measured local latency would push the result past the max age,
                        and the cloud is usable                                        -> CLOUD
     local_default      otherwise                                                      -> LOCAL
"The cloud is usable" = reachable, and within the per-run call cap and cost cap.

Priority itself is enforced by the channels (most urgent served first, least urgent evicted; every
eviction recorded through on_evicted). Fallback (PHASES step 7): the Reasoner retries a failed cloud call
once; on_backend_failure then routes to LOCAL; a failed local call ends in SKIP reasoning_unavailable.
Escalation: an uncertain local result goes to the cloud only when router_escalate_max_priority is set
(None = off; no value has been set).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

from agents.base import RouterAgent
from models.events import AgentName, AgentState, BackendKind, LoopSide, RouteChoice, UncertaintyLevel
from models.messages import (
    GLOBAL_CAMERA_ID,
    AgentStatus,
    EventCandidate,
    ReasoningRequest,
    ReasoningResult,
    RoutingContext,
    RoutingDecision,
    RoutingInputs,
)
from services.frame_selection import Strategy, select_keyframes

PROMPT_ID = "event.describe.v1"

_QUESTIONS = {
    "object_appearance": "An object was first detected in these frames. What is it, and what is it doing?",
    "object_disappearance": "A tracked object was last seen in these frames and then lost. What was it, and "
                            "is there a visible reason it left view (walked out, occluded, picked up)?",
    "zone_entry": "A tracked object entered a marked zone in these frames. What entered, and what is it doing?",
    "zone_exit": "A tracked object left a marked zone in these frames. What left, and what is it doing?",
    "stationary_object": "A tracked object stayed still across these frames. What is it, and what is it "
                         "doing (waiting, working, parked, left behind)?",
}


@dataclass(frozen=True)
class RouterConfig:
    min_trigger_confidence: float      # G
    coalesce_window_s: float           # W
    max_age_s: float
    local_timeout_s: float
    cloud_timeout_s: float
    max_frames: int
    fps: dict[str, float]
    frame_strategy: Strategy = "evidence_plus_uniform"
    escalate_max_priority: int | None = None
    local_max_frames: int | None = None  # None = max_frames; moondream takes 1 (D-041)

    @classmethod
    def from_settings(cls, s, fps: dict[str, float]) -> RouterConfig:  # type: ignore[no-untyped-def]
        return cls(min_trigger_confidence=s.router_min_trigger_confidence, coalesce_window_s=s.router_coalesce_window_s,
                   max_age_s=s.router_max_candidate_age_s, local_timeout_s=s.vlm_local_timeout_s,
                   cloud_timeout_s=s.vlm_cloud_timeout_s, max_frames=s.vlm_max_frames_per_event, fps=dict(fps),
                   frame_strategy=s.vlm_frame_strategy, escalate_max_priority=s.router_escalate_max_priority,
                   local_max_frames=s.vlm_local_max_images)


def _cloud_usable(ctx: RoutingContext) -> bool:
    return (ctx.cloud_available and (ctx.cloud_calls_remaining is None or ctx.cloud_calls_remaining > 0)
            and (ctx.budget_remaining_usd is None or ctx.budget_remaining_usd > 0))


def error_code(result: ReasoningResult) -> str:
    """The Reasoner writes errors as '<code>: <detail>' (agents/reasoner_agent.py)."""
    return (result.error or "").split(":", 1)[0].strip() or "error"


class TriageRouter(RouterAgent):
    def __init__(self, cfg: RouterConfig):
        self.cfg = cfg
        self._last_call: dict[str, tuple[float, int, str]] = {}  # track -> (scene t, priority, event id)
        self.last_latency_ms: dict[BackendKind, float] = {}
        self._escalated: set[str] = set()
        self.counts: Counter[str] = Counter()

    # -- decide
    def decide(self, candidate: EventCandidate, context: RoutingContext) -> RoutingDecision:
        c, cfg = candidate, self.cfg
        age = max(0.0, context.now_scene_unix - c.timestamp_unix)
        if age > cfg.max_age_s:
            return self._skip(c, context, "stale", f"candidate is {age:.1f} s old (> {cfg.max_age_s:g} s)")
        if c.trigger_confidence < cfg.min_trigger_confidence:
            return self._skip(c, context, "low_track_quality",
                              f"track mean detection confidence {c.trigger_confidence:.3f} < {cfg.min_trigger_confidence:g} "
                              "(quality gate, class-agnostic); recorded without a VLM call")
        for o in c.object_ids:
            prev = self._last_call.get(o)
            if prev and c.timestamp_unix - prev[0] < cfg.coalesce_window_s and prev[1] <= c.priority:
                return self._skip(c, context, "coalesced",
                                  f"track {o} already sent to a VLM {c.timestamp_unix - prev[0]:.1f} s earlier "
                                  f"(event {prev[2]}, priority {prev[1]} <= {c.priority}; window {cfg.coalesce_window_s:g} s)")
        cloud = _cloud_usable(context)
        multi = len(c.object_ids) >= 2 or len(c.camera_ids) >= 2
        if multi and cloud:
            return self._call(c, context, RouteChoice.CLOUD, "multi_object",
                              f"{len(c.object_ids)} tracks on {len(c.camera_ids)} cameras; cloud usable")
        if not context.local_available:
            if cloud:
                return self._call(c, context, RouteChoice.CLOUD, "local_unavailable", "local backend down; cloud usable")
            return self._skip(c, context, "no_backend", "local backend down and cloud not usable")
        lat = self.last_latency_ms.get(BackendKind.LOCAL)
        if lat is not None and age + lat / 1000 > cfg.max_age_s and cloud:
            return self._call(c, context, RouteChoice.CLOUD, "local_too_slow",
                              f"last local call took {lat / 1000:.1f} s; at age {age:.1f} s the result would be stale")
        return self._call(c, context, RouteChoice.LOCAL, "local_default",
                          "single-object event; local backend available" + ("" if cloud else "; cloud not usable"))

    def build_request(self, candidate: EventCandidate, decision: RoutingDecision,
                      wall_now_unix: float) -> ReasoningRequest | None:
        if decision.route not in (RouteChoice.LOCAL, RouteChoice.CLOUD):
            return None
        c, cfg = candidate, self.cfg
        n = cfg.max_frames
        if decision.route is RouteChoice.LOCAL and cfg.local_max_frames is not None:
            n = min(n, cfg.local_max_frames)  # with n = 1 this is the Trigger's own first evidence frame
        frames = select_keyframes(c, n=n, fps=cfg.fps, strategy=cfg.frame_strategy)
        t0 = c.t_start_unix
        facts = [f"event type: {c.event_type.value}", f"camera: {c.camera_id}",
                 f"trigger: {c.reason}"[:300],
                 f"window: {c.t_end_unix - c.t_start_unix:.1f} s; frames at "
                 + ", ".join(f"+{f.t_start_unix - t0:.1f} s" for f in frames)]
        if c.zone_id:
            facts.append(f"zone: {c.zone_id}")
        timeout = cfg.cloud_timeout_s if decision.route is RouteChoice.CLOUD else cfg.local_timeout_s
        return ReasoningRequest(
            camera_id=c.camera_id, timestamp_unix=c.timestamp_unix, source_agent=AgentName.ROUTER,
            event_id=c.message_id, routing_decision_id=decision.message_id,
            backend=BackendKind.CLOUD if decision.route is RouteChoice.CLOUD else BackendKind.LOCAL,
            evidence=frames, prompt_id=PROMPT_ID,
            question=_QUESTIONS.get(c.event_type.value, "Describe what happens in these frames."),
            context_facts=facts, deadline_unix=wall_now_unix + timeout)

    # -- what happened to a request
    def on_reasoner_saturated(self, candidate: EventCandidate, decision: RoutingDecision) -> RoutingDecision:
        self._forget(candidate)
        self.counts["reasoner_saturated"] += 1
        return RoutingDecision(
            camera_id=decision.camera_id, timestamp_unix=decision.timestamp_unix, source_agent=AgentName.ROUTER,
            event_id=decision.event_id, route=RouteChoice.SKIP, reason_code="reasoner_saturated",
            reason="reasoning_requests refused the request: everything queued is at least as urgent",
            inputs=decision.inputs, fallback_from=decision.route)

    def on_evicted(self, candidate: EventCandidate, decision: RoutingDecision | None,
                   context: RoutingContext) -> RoutingDecision:
        self._forget(candidate)
        return self._skip(candidate, context, "evicted_lowest_priority",
                          f"priority {candidate.priority}: evicted from the queue by a more urgent item",
                          fallback_from=decision.route if decision is not None and decision.route is not RouteChoice.SKIP
                          else None)

    def on_backend_failure(self, failed: ReasoningResult, candidate: EventCandidate,
                           context: RoutingContext) -> RoutingDecision:
        code = error_code(failed)
        if code == "deadline":
            return self._skip(candidate, context, "stale", f"request expired before the call: {failed.error}"[:500],
                              fallback_from=RouteChoice(failed.backend.value))
        if failed.backend is BackendKind.CLOUD and context.local_available:
            return self._call(candidate, context, RouteChoice.LOCAL, "cloud_failed_fallback_local",
                              f"cloud failed after retry ({failed.error}); falling back to local"[:500],
                              fallback_from=RouteChoice.CLOUD)
        return self._skip(candidate, context, "reasoning_unavailable",
                          f"{failed.backend.value} failed ({failed.error}); no further backend; "
                          "event recorded without reasoning"[:500], fallback_from=RouteChoice(failed.backend.value))

    def observe(self, result: ReasoningResult) -> None:
        """Measured recent latency per backend: the last measured call (rule 8: only what was measured)."""
        if result.latency_ms is not None and result.error is None:
            self.last_latency_ms[result.backend] = result.latency_ms

    def on_result(self, result: ReasoningResult, candidate: EventCandidate,
                  context: RoutingContext) -> RoutingDecision | None:
        """Escalate an uncertain local result to the cloud, once, when configured. None = nothing more to do."""
        p = self.cfg.escalate_max_priority
        if (p is None or result.error is not None or result.backend is not BackendKind.LOCAL
                or result.uncertainty is UncertaintyLevel.CONFIDENT or candidate.priority > p
                or candidate.message_id in self._escalated or not _cloud_usable(context)):
            return None
        self._escalated.add(candidate.message_id)
        return self._call(candidate, context, RouteChoice.CLOUD, "local_low_confidence",
                          f"local result was {result.uncertainty.value}; priority {candidate.priority} <= {p}",
                          register=False)

    def status(self) -> AgentStatus:
        n = sum(self.counts.values())
        return AgentStatus(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.ROUTER,
                           agent=AgentName.ROUTER, loop=LoopSide.SLOW,
                           state=AgentState.RUNNING if n else AgentState.STARTING,
                           counters={"decisions": n, **{f"route_{k}": v for k, v in self.counts.items()}})

    # -- internals
    def _forget(self, c: EventCandidate) -> None:
        for o in c.object_ids:
            if o in self._last_call and self._last_call[o][2] == c.message_id:
                del self._last_call[o]

    def _inputs(self, c: EventCandidate, ctx: RoutingContext) -> RoutingInputs:
        multi = len(c.object_ids) >= 2 or len(c.camera_ids) >= 2
        return RoutingInputs(
            complexity=1.0 if multi else 0.0,  # binary: multi-object/multi-camera or not (no graded score is defined)
            trigger_confidence=c.trigger_confidence, local_available=ctx.local_available,
            cloud_available=ctx.cloud_available, local_queue_depth=ctx.local_queue_depth,
            cloud_calls_remaining=ctx.cloud_calls_remaining, budget_remaining_usd=ctx.budget_remaining_usd,
            candidate_age_s=max(0.0, ctx.now_scene_unix - c.timestamp_unix))

    def _decision(self, c, ctx, route, code, reason, fallback_from=None) -> RoutingDecision:  # type: ignore[no-untyped-def]
        self.counts[code] += 1
        return RoutingDecision(camera_id=c.camera_id, timestamp_unix=max(ctx.now_scene_unix, c.timestamp_unix),
                               source_agent=AgentName.ROUTER, event_id=c.message_id, route=route, reason_code=code,
                               reason=reason[:500], inputs=self._inputs(c, ctx), fallback_from=fallback_from)

    def _skip(self, c, ctx, code, reason, fallback_from=None) -> RoutingDecision:  # type: ignore[no-untyped-def]
        return self._decision(c, ctx, RouteChoice.SKIP, code, reason, fallback_from)

    def _call(self, c, ctx, route, code, reason, fallback_from=None, register=True) -> RoutingDecision:  # type: ignore[no-untyped-def]
        if register:
            for o in c.object_ids:
                self._last_call[o] = (c.timestamp_unix, c.priority, c.message_id)
        return self._decision(c, ctx, route, code, reason, fallback_from)
