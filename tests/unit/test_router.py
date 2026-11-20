"""Keyframe selection and the TriageRouter decision table (D-040). Pure: no backend, no bus."""

from __future__ import annotations

import time

import pytest

from agents.router_agent import RouterConfig, TriageRouter
from models.events import AgentName, BackendKind, EventType, EvidenceKind, RouteChoice, UncertaintyLevel
from models.messages import EventCandidate, EvidenceRef, ReasoningResult, RoutingContext
from services.frame_selection import select_keyframes

T0 = 1_767_225_600.0
CAM = "Camera_0003"
FPS = {CAM: 5.0}


def frame(t: float) -> EvidenceRef:
    return EvidenceRef(kind=EvidenceKind.FRAME, camera_id=CAM, uri="proc/wh026_60s_5fps/Camera_0003.mp4",
                       frame_index=round(t * 5), t_start_unix=T0 + t, t_end_unix=T0 + t)


def cand(t=10.0, dur=2.0, etype=EventType.ZONE_ENTRY, conf=0.8, priority=1, track=1, tracks=None, emit=None,
         evidence=None) -> EventCandidate:
    objs = tracks or [f"{CAM}:{track}"]
    return EventCandidate(
        camera_id=CAM, timestamp_unix=T0 + (emit if emit is not None else t + dur), source_agent=AgentName.TRIGGER,
        event_type=etype, trigger_rule="zone.entry", reason="test", t_start_unix=T0 + t, t_end_unix=T0 + t + dur,
        camera_ids=[CAM], object_ids=objs, zone_id="aisle_lane" if etype in (EventType.ZONE_ENTRY, EventType.ZONE_EXIT) else None,
        evidence=evidence or [frame(t), frame(t + 0.4)], trigger_confidence=conf, priority=priority)


def ctx(now=None, local=True, cloud=False, calls=None, budget=None, c=None) -> RoutingContext:
    return RoutingContext(now_scene_unix=now if now is not None else (c.timestamp_unix if c else T0 + 12),
                          local_available=local, cloud_available=cloud, local_queue_depth=0, reasoner_queue_free=8,
                          cloud_calls_remaining=calls, budget_remaining_usd=budget)


def router(**over) -> TriageRouter:
    d = dict(min_trigger_confidence=0.40, coalesce_window_s=10.0, max_age_s=30.0, local_timeout_s=120.0,
             cloud_timeout_s=60.0, max_frames=4, fps=FPS)
    d.update(over)
    return TriageRouter(RouterConfig(**d))


# ------------------------------------------------------------------ frame selection

def test_keyframes_at_most_n_frames_in_time_order_and_include_the_trigger_evidence():
    c = cand(t=20.0, dur=6.0, etype=EventType.STATIONARY_OBJECT, priority=3)
    for n in (1, 2, 4, 8):
        ks = select_keyframes(c, n=n, fps=FPS)
        assert 1 <= len(ks) <= n and all(k.kind is EvidenceKind.FRAME for k in ks)
        assert [k.frame_index for k in ks] == sorted({k.frame_index for k in ks})  # distinct, ordered
    ks = select_keyframes(c, n=4, fps=FPS)
    assert {e.frame_index for e in c.evidence} <= {k.frame_index for k in ks}
    assert [k.frame_index for k in ks] == [100, 102, 116, 130]  # evidence 100, 102; then farthest: 130, 116


def test_uniform_strategy_includes_both_endpoints_and_times_match_indices():
    ks = select_keyframes(cand(t=20.0, dur=6.0), n=4, fps=FPS, strategy="uniform")
    assert [k.frame_index for k in ks] == [100, 110, 120, 130]
    assert all(k.t_start_unix == pytest.approx(T0 + k.frame_index / 5) for k in ks)


def test_short_window_gives_fewer_distinct_frames_never_a_clip():
    c = cand(t=5.0, dur=0.2, evidence=[frame(5.0)])
    ks = select_keyframes(c, n=4, fps=FPS)
    assert [k.frame_index for k in ks] == [25, 26]
    with pytest.raises(ValueError):
        select_keyframes(cand(evidence=[EvidenceRef(kind=EvidenceKind.CLIP, camera_id=CAM, uri="v.mp4", frame_index=0,
                                                    frame_end_index=10, t_start_unix=T0, t_end_unix=T0 + 2)]),
                         n=4, fps=FPS)


# ------------------------------------------------------------------ decide: triage

def test_stale_candidates_are_skipped():
    c = cand()
    d = router().decide(c, ctx(now=c.timestamp_unix + 31))
    assert d.route is RouteChoice.SKIP and d.reason_code == "stale" and d.inputs.candidate_age_s == pytest.approx(31)


def test_quality_gate_is_on_trigger_confidence_and_class_agnostic():
    r = router()
    low, ok = cand(conf=0.399), cand(conf=0.40, track=2)
    assert r.decide(low, ctx(c=low)).reason_code == "low_track_quality"
    assert r.decide(ok, ctx(c=ok)).route is RouteChoice.LOCAL


def test_coalescing_is_priority_aware():
    r = router()
    appear = cand(t=8.0, etype=EventType.OBJECT_APPEARANCE, priority=5)
    assert r.decide(appear, ctx(c=appear)).route is RouteChoice.LOCAL
    entry = cand(t=9.0, priority=1)  # same track, more urgent: never coalesced by the appearance
    assert r.decide(entry, ctx(c=entry)).route is RouteChoice.LOCAL
    stat = cand(t=12.0, etype=EventType.STATIONARY_OBJECT, priority=3)  # less urgent than the entry
    d = r.decide(stat, ctx(c=stat))
    assert d.reason_code == "coalesced" and entry.message_id in d.reason
    later = cand(t=30.0, etype=EventType.STATIONARY_OBJECT, priority=3)  # window passed
    assert r.decide(later, ctx(c=later)).route is RouteChoice.LOCAL
    other = cand(t=12.0, etype=EventType.STATIONARY_OBJECT, priority=3, track=9)  # another track
    assert r.decide(other, ctx(c=other)).route is RouteChoice.LOCAL


def test_a_refused_or_evicted_call_does_not_coalesce_later_candidates():
    r = router()
    a = cand(t=8.0, etype=EventType.OBJECT_APPEARANCE, priority=5)
    d = r.decide(a, ctx(c=a))
    assert r.on_reasoner_saturated(a, d).reason_code == "reasoner_saturated"
    b = cand(t=9.0, etype=EventType.OBJECT_DISAPPEARANCE, priority=5)
    assert r.decide(b, ctx(c=b)).route is RouteChoice.LOCAL
    ev = r.on_evicted(b, None, ctx(c=b))
    assert ev.route is RouteChoice.SKIP and ev.reason_code == "evicted_lowest_priority" and ev.fallback_from is None


# ------------------------------------------------------------------ decide: backend

def test_backend_choice_table():
    c = cand()
    assert router().decide(c, ctx(c=c)).reason_code == "local_default"
    multi = cand(tracks=[f"{CAM}:1", f"{CAM}:2"])
    assert router().decide(multi, ctx(c=multi, cloud=True)).route is RouteChoice.CLOUD
    assert router().decide(multi, ctx(c=multi, cloud=False)).route is RouteChoice.LOCAL
    assert router().decide(c, ctx(c=c, local=False, cloud=True)).reason_code == "local_unavailable"
    assert router().decide(c, ctx(c=c, local=False, cloud=False)).reason_code == "no_backend"
    assert router().decide(c, ctx(c=c, local=False, cloud=True, calls=0)).reason_code == "no_backend"  # cap used up
    assert router().decide(c, ctx(c=c, local=False, cloud=True, budget=0.0)).reason_code == "no_backend"


def test_measured_local_latency_routes_to_cloud_only_when_local_would_be_stale():
    r = router()
    r.observe(result(BackendKind.LOCAL, latency_ms=25_000.0))
    c = cand(track=5)
    assert r.decide(c, ctx(c=c, now=c.timestamp_unix + 10, cloud=True)).reason_code == "local_too_slow"
    c2 = cand(track=6)
    assert r.decide(c2, ctx(c=c2, now=c2.timestamp_unix + 1, cloud=True)).reason_code == "local_default"
    r.observe(result(BackendKind.LOCAL, latency_ms=None))  # not measured: does not overwrite
    assert r.last_latency_ms[BackendKind.LOCAL] == 25_000.0


# ------------------------------------------------------------------ requests, fallback, escalation

def result(backend, error=None, latency_ms=100.0, uncertainty=UncertaintyLevel.UNCERTAIN, event_id="a" * 32):
    ev = frame(10.0)
    return ReasoningResult(camera_id=CAM, timestamp_unix=T0 + 12, source_agent=AgentName.REASONER,
                           request_id="b" * 32, event_id=event_id, backend=backend, model="m", raw_text="",
                           uncertainty=UncertaintyLevel.INSUFFICIENT_EVIDENCE if error else uncertainty,
                           evidence=[ev], error=error, latency_ms=latency_ms)


def test_build_request_sends_at_most_n_keyframes_with_a_deadline():
    r = router(max_frames=3)
    c = cand(t=20.0, dur=6.0, etype=EventType.STATIONARY_OBJECT, priority=3)
    d = r.decide(c, ctx(c=c))
    now = time.time()
    req = r.build_request(c, d, now)
    assert req.backend is BackendKind.LOCAL and len(req.evidence) == 3 and req.deadline_unix == pytest.approx(now + 120)
    assert all(e.kind is EvidenceKind.FRAME for e in req.evidence) and req.prompt_id == "event.describe.v1"
    assert any("stationary_object" in f for f in req.context_facts)
    skip = r.decide(cand(conf=0.1, track=7), ctx(c=c))
    assert r.build_request(c, skip, now) is None


def test_fallback_chain_cloud_then_local_then_reasoning_unavailable():
    r, c = router(), cand()
    d = r.on_backend_failure(result(BackendKind.CLOUD, error="unavailable: offline (after 2 attempts)"), c, ctx(c=c))
    assert d.route is RouteChoice.LOCAL and d.fallback_from is RouteChoice.CLOUD
    assert d.reason_code == "cloud_failed_fallback_local"
    d2 = r.on_backend_failure(result(BackendKind.LOCAL, error="timeout: slow"), c, ctx(c=c))
    assert d2.route is RouteChoice.SKIP and d2.reason_code == "reasoning_unavailable"
    d3 = r.on_backend_failure(result(BackendKind.CLOUD, error="unavailable: x"), c, ctx(c=c, local=False))
    assert d3.reason_code == "reasoning_unavailable"
    d4 = r.on_backend_failure(result(BackendKind.LOCAL, error="deadline: expired"), c, ctx(c=c))
    assert d4.route is RouteChoice.SKIP and d4.reason_code == "stale"


def test_escalation_is_off_unless_configured_and_happens_once():
    c = cand(priority=1)
    uncertain = result(BackendKind.LOCAL)
    assert router().on_result(uncertain, c, ctx(c=c, cloud=True)) is None  # no value set: off
    r = router(escalate_max_priority=1)
    d = r.on_result(uncertain, c, ctx(c=c, cloud=True))
    assert d.route is RouteChoice.CLOUD and d.reason_code == "local_low_confidence"
    assert r.on_result(uncertain, c, ctx(c=c, cloud=True)) is None  # once per event
    c5 = cand(priority=5, track=3)
    assert r.on_result(uncertain, c5, ctx(c=c5, cloud=True)) is None  # not urgent enough
    c2 = cand(priority=1, track=4)
    assert r.on_result(result(BackendKind.LOCAL, uncertainty=UncertaintyLevel.UNCERTAIN), c2, ctx(c=c2)) is None  # no cloud


def test_local_requests_are_capped_to_the_triggers_first_evidence_frame_cloud_is_not():
    r = router(local_max_frames=1)
    c = cand(t=20.0, dur=6.0, etype=EventType.STATIONARY_OBJECT, priority=3)
    local = r.build_request(c, r.decide(c, ctx(c=c)), time.time())
    assert [e.frame_index for e in local.evidence] == [c.evidence[0].frame_index]
    multi = cand(t=20.0, dur=6.0, tracks=[f"{CAM}:7", f"{CAM}:8"], etype=EventType.STATIONARY_OBJECT, priority=3)
    cloud = r.build_request(multi, r.decide(multi, ctx(c=multi, cloud=True)), time.time())
    assert cloud.backend is BackendKind.CLOUD and len(cloud.evidence) == 4
