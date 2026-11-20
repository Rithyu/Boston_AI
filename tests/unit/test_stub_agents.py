"""Phase 3 stubs are real implementations of the real interfaces, and the runner/tracer behave as documented."""

from __future__ import annotations

import asyncio
import time

import pytest

from agents.base import MemoryAgent, ReasonerAgent, RouterAgent, VerifierAgent
from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter, StubVerifier
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.orchestrator import AgentRunner, Tracer
from models.events import (
    AgentName,
    AgentState,
    EventStatus,
    EventType,
    EvidenceKind,
    RouteChoice,
    TrackState,
    UncertaintyLevel,
    VerificationVerdict,
)
from models.messages import (
    BoundingBox,
    EventCandidate,
    EventQuery,
    EvidenceRef,
    FrameObservation,
    ObjectTrack,
    RoutingContext,
    SceneState,
)

T0 = 1_767_225_600.0
CAM = "Camera_0003"


def candidate(t=10.0, priority=5):
    ev = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=CAM, uri="proc/x/c.mp4", frame_index=50,
                     t_start_unix=T0 + t, t_end_unix=T0 + t)
    return EventCandidate(camera_id=CAM, timestamp_unix=T0 + t + 2, source_agent=AgentName.TRIGGER,
                          event_type=EventType.ZONE_ENTRY, trigger_rule="zone.entry", reason="entered aisle_lane",
                          t_start_unix=T0 + t, t_end_unix=T0 + t + 2, camera_ids=[CAM], object_ids=[f"{CAM}:1"],
                          zone_id="aisle_lane", evidence=[ev], trigger_confidence=0.8, priority=priority)


def ctx(now=12.0):
    return RoutingContext(now_scene_unix=T0 + now, local_available=True, cloud_available=False,
                          local_queue_depth=0, reasoner_queue_free=8)


def state(i, cam=CAM):
    ts = T0 + i / 5
    ev = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri="proc/x/c.mp4", frame_index=i,
                     t_start_unix=ts, t_end_unix=ts)
    obs = FrameObservation(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, frame_index=i,
                           width=1280, height=720, ingest_wall_unix=time.time(), detections=[], evidence=ev)
    tr = ObjectTrack(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, track_id=f"{cam}:1",
                     label="person", bbox=BoundingBox(x1=10, y1=10, x2=50, y2=100), confidence=0.9,
                     state=TrackState.ACTIVE, first_seen_unix=T0, hits=1)
    return SceneState(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, frame=obs, tracks=[tr])


def test_stubs_implement_the_real_interfaces():
    assert isinstance(StubRouter(120.0), RouterAgent) and isinstance(StubReasoner(), ReasonerAgent)
    assert isinstance(StubVerifier(), VerifierAgent) and isinstance(InMemoryMemory(30, 5), MemoryAgent)


def test_router_always_local_with_a_reason_and_skips_when_saturated():
    r, c = StubRouter(request_deadline_s=120.0), candidate()
    d = r.decide(c, ctx())
    assert d.route is RouteChoice.LOCAL and d.reason_code == "stub_always_local" and d.event_id == c.message_id
    req = r.build_request(c, d, wall_now_unix=time.time())
    assert req is not None and req.routing_decision_id == d.message_id and req.evidence == list(c.evidence)
    skip = r.on_reasoner_saturated(c, d)
    assert skip.route is RouteChoice.SKIP and skip.reason_code == "reasoner_saturated" and skip.fallback_from is RouteChoice.LOCAL
    assert r.build_request(c, skip, time.time()) is None


def test_reasoner_returns_a_valid_low_confidence_result_and_a_valid_failure():
    async def go():
        r = StubRouter(120.0)
        c = candidate()
        req = r.build_request(c, r.decide(c, ctx()), time.time())
        ok = await StubReasoner().reason(req)
        assert ok.uncertainty is UncertaintyLevel.UNCERTAIN and ok.description and ok.error is None
        assert ok.latency_ms is not None and ok.latency_ms >= 0 and ok.model == "stub"
        bad = await StubReasoner(fail=True).reason(req)
        assert bad.error and bad.uncertainty is UncertaintyLevel.INSUFFICIENT_EVIDENCE and not bad.claims
        v = StubVerifier().verify(ok, (await InMemoryMemory(30, 5).track_facts([CAM], T0, T0 + 60)))
        assert v.verdict is VerificationVerdict.UNCERTAIN and v.reasoning_result_id == ok.message_id

    asyncio.run(go())


def test_memory_short_term_is_bounded_and_records_assemble_into_event_records():
    async def go():
        m = InMemoryMemory(short_term_s=2.0, fps=5.0)  # 10 states per camera
        await m.record_scene_states([state(i) for i in range(25)])
        assert len(m.short_term(CAM)) == 10 and m.short_term(CAM)[-1].frame.frame_index == 24
        assert m.stats().dropped == 15  # evictions counted
        facts = await m.track_facts([CAM], T0, T0 + 1.0)
        assert len(facts.tracks) == 6  # long-term store keeps everything for the run

        r, c = StubRouter(120.0), candidate()
        assert (await m.record_candidate(c)).status is EventStatus.RECORDED
        d = r.decide(c, ctx())
        await m.record_routing(d)
        assert (await m.get_event(c.message_id)).status is EventStatus.ROUTED
        res = await StubReasoner().reason(r.build_request(c, d, time.time()))
        await m.record_reasoning(res)
        with pytest.raises(ValueError):
            await m.record_reasoning(res)  # reasoning is insert-only
        await m.record_verification(StubVerifier().verify(res, facts))
        rec = await m.get_event(c.message_id)
        assert rec.status is EventStatus.VERIFIED and rec.reasoning.message_id == res.message_id
        got = await m.query_events(EventQuery(camera_ids=[CAM], event_types=[EventType.ZONE_ENTRY]))
        assert [e.event_id for e in got] == [c.message_id]
        assert "person" in await m.scene_summary(CAM, 5.0)

    asyncio.run(go())


def test_verification_is_not_attached_before_its_reasoning_arrives():
    async def go():
        m, r, c = InMemoryMemory(30, 5), StubRouter(120.0), candidate()
        await m.record_candidate(c)
        res = await StubReasoner().reason(r.build_request(c, r.decide(c, ctx()), time.time()))
        await m.record_verification(StubVerifier().verify(res, await m.track_facts([CAM], T0, T0 + 1)))
        assert (await m.get_event(c.message_id)).status is EventStatus.RECORDED  # out-of-order arrival tolerated
        await m.record_reasoning(res)
        assert (await m.get_event(c.message_id)).status is EventStatus.VERIFIED

    asyncio.run(go())


# ---------------------------------------------------------------- tracer and runner

def test_tracer_orders_hops_with_per_hop_latency_and_is_bounded():
    t = Tracer(capacity=4)
    t.hop("e1", AgentName.TRIGGER, "candidate", perf=1.000)
    t.hop("e1", AgentName.PERCEPTION, "scene_state", perf=0.990)
    t.hop("e1", AgentName.ROUTER, "route local", perf=1.0025)
    hops = t.trace("e1")
    assert [h.agent for h in hops] == ["perception", "trigger", "router"]
    assert hops[0].ms_since_prev is None and hops[1].ms_since_prev == pytest.approx(10.0)
    assert hops[2].ms_since_prev == pytest.approx(2.5)
    t.hop("e2", AgentName.TRIGGER, "candidate", perf=2.0)
    t.hop("e2", AgentName.ROUTER, "route local", perf=2.1)
    assert t.trace("e1") == [] and len(t.trace("e2")) == 2  # oldest event evicted to stay within capacity
    assert "2 hops" in t.format("e2")


class Exploding(StubVerifier):
    def verify(self, result, facts):
        raise RuntimeError("verifier exploded")


def test_runner_marks_degraded_on_exception_and_keeps_consuming():
    async def go():
        bus = EventBus(CHANNELS, log_capacity=100)
        runner = AgentRunner(StubRouter(120.0), bus, status_interval_s=0.01)
        seen = []

        def handler(c):
            seen.append(c.message_id)
            if len(seen) == 1:
                raise ValueError("first one fails")

        ch = bus.channel("candidates.router", AgentName.ROUTER)
        runner.add_worker(ch, handler, "candidates")
        runner.start()
        for i in range(3):
            bus.publish_nowait("candidates.router", candidate(t=float(i)))
        await asyncio.wait_for(ch.join(), 1.0)
        h = runner.health()
        assert len(seen) == 3 and h.state is AgentState.DEGRADED
        assert h.counters["errors"] == 1 and h.counters["handled"] == 2 and "first one fails" in h.detail
        await asyncio.sleep(0.03)
        statuses = bus.channel("agent_status", AgentName.DASHBOARD)
        assert statuses.qsize() >= 2  # heartbeat on the timer plus the immediate degraded status
        await runner.stop()
        assert runner.health().state is AgentState.STOPPED

    asyncio.run(go())
