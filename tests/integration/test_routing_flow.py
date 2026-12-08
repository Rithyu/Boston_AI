"""Phase 4 on the recorded wh026 run: TriageRouter + VLMReasoner with mock backends and the real video evidence.

The Trigger is the real one, the evidence store decodes the real 5 fps videos, and only the model is mocked,
so no test here makes a network call or costs money.
"""

from __future__ import annotations

import asyncio

import pytest

from agents.reasoner_agent import VLMReasoner
from agents.router_agent import RouterConfig, TriageRouter
from agents.stub_agents import InMemoryMemory, StubVerifier
from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
from config import Settings
from infrastructure.annotations import FileAnnotationSource
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.evidence_store import VideoEvidenceStore
from infrastructure.orchestrator import Pipeline, Tracer
from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
from models.events import BackendKind, EventStatus, EventType, RouteChoice
from services.tracker import ByteTrackTracker
from services.vlm_service import MockVLMBackend, VLMUnavailable

S = Settings()
# The run is set by VS_REFERENCE_RUN, else the newest stepped_* recording on this machine (D-046).
RUN = S.reference_run_dir or S.scenestates_dir / "<no stepped_* run recorded>"
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not RUN.exists(), reason=f"recorded SceneStates not at {RUN}")]

UNCERTAIN = ('{"description": "A person is near the shelves.", "observations": [{"text": "a person", '
             '"object_label": "person", "count": 1}], "inferences": [], "confidence": 0.3, "uncertainty": "uncertain"}')
FINAL = {EventStatus.SKIPPED, EventStatus.REASONED, EventStatus.VERIFIED, EventStatus.FAILED}


def build(local, cloud=None, escalate=None, local_timeout_s=None):
    runs = read_run(RUN)
    fps = float(read_meta(RUN)["fps"])
    scene = FileAnnotationSource(S.clip_set_path, S.data_root).load_scene()
    seen: list[tuple[str, object]] = []
    bus = EventBus(CHANNELS, log_capacity=S.bus_log_capacity, observer=lambda t, m: seen.append((t, m)))
    memory = InMemoryMemory(S.memory_short_term_s, fps)
    cfg = RouterConfig.from_settings(S, {c.camera_id: c.fps for c in scene.cameras})
    if escalate is not None:
        cfg = RouterConfig(**{**cfg.__dict__, "escalate_max_priority": escalate})
    if local_timeout_s is not None:
        cfg = RouterConfig(**{**cfg.__dict__, "local_timeout_s": local_timeout_s})
    backends = {BackendKind.LOCAL: local} | ({BackendKind.CLOUD: cloud} if cloud else {})
    evidence = VideoEvidenceStore(S.data_root)
    reasoner = VLMReasoner(backends, evidence, image_long_edge_px=S.vlm_image_long_edge_px,
                           timeouts_s={BackendKind.LOCAL: cfg.local_timeout_s, BackendKind.CLOUD: cfg.cloud_timeout_s},
                           cloud_retries=S.vlm_cloud_retries)
    pipe = Pipeline(
        perception=ReplayPerception(runs, lambda cam: ByteTrackTracker(
            cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height))),
        trigger=TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path), scene),
        router=TriageRouter(cfg), reasoner=reasoner, verifier=StubVerifier(), memory=memory, bus=bus,
        tracer=Tracer(S.bus_log_capacity), status_interval_s=S.status_interval_s,
        cloud_calls_remaining=S.router_max_cloud_calls_per_run, budget_remaining_usd=S.router_max_cost_usd_per_run)
    return pipe, memory, seen, runs, fps, evidence


def run(pipe, runs, evidence):
    try:
        asyncio.run(pipe.run(recorded_batches(runs)))
    finally:
        evidence.close()


def offline_candidates(runs):
    """The Trigger's output for `runs` with the current tracker, as `main.py trigger --retrack` computes it."""
    from agents.trigger_agent import run_trigger
    from infrastructure.scenestate_store import replay_tracking

    retracked = replay_tracking(runs, lambda cam: ByteTrackTracker(
        cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height)))
    scene = FileAnnotationSource(S.clip_set_path, S.data_root).load_scene()
    return run_trigger(TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path), scene), retracked)


def candidates(seen):
    return [m for t, m in seen if t == "candidates.memory"]


def final_statuses(memory, cands):
    return {c.message_id: asyncio.run(memory.get_event(c.message_id)).status for c in cands}


def test_total_cloud_unavailability_for_the_full_run_completes_with_events_recorded(capsys):
    local = MockVLMBackend(BackendKind.LOCAL, model_name="mock-local")
    cloud = MockVLMBackend(BackendKind.CLOUD, model_name="mock-cloud", fail=VLMUnavailable, available=False)
    pipe, memory, seen, runs, fps, ev = build(local, cloud, escalate=9)
    run(pipe, runs, ev)

    # the fast loop ran the whole 60 s and was never held up past one frame interval
    assert pipe.fast.ticks == 300 and pipe.fast.max_blocked_s < 1.0 / fps
    cands = candidates(seen)
    st = final_statuses(memory, cands)
    # every candidate recorded. The count belongs to the recording (91 on the Windows run, 90 on the Mac run,
    # D-046), so it is taken from the offline Trigger over the same run, an independent path.
    assert len(st) == len(cands) == len(offline_candidates(runs))
    assert set(st.values()) <= FINAL     # and none left half-done
    assert sum(s is EventStatus.VERIFIED for s in st.values()) > 0  # local reasoning carried on
    assert all(r.backend == "local" for r in pipe.routing_log)       # the cloud was never chosen while down
    assert cloud.calls == [] and len(local.calls) == sum(r.outcome == "ok" for r in pipe.routing_log)
    # the triage did its job: gate and coalescing fired, every zone entry above the gate got a call
    codes = [d.reason_code for t, d in seen if t == "routing_decisions"]
    assert "low_track_quality" in codes and "coalesced" in codes
    entries = [c for c in cands if c.event_type is EventType.ZONE_ENTRY and c.trigger_confidence >= 0.40]
    assert entries and all(st[c.message_id] is EventStatus.VERIFIED for c in entries)
    # the routing log has what PHASES step 6 asks for, measured
    decisions = [d for t, d in seen if t == "routing_decisions"]
    for r in pipe.routing_log:
        assert r.reason_code and r.request_wall_unix > 0 and 1 <= r.frames <= S.vlm_max_frames_per_event
        assert r.outcome in ("ok", "evicted", "refused")
        if r.outcome == "ok":
            assert r.latency_ms is not None and r.model == "mock-local"
        else:  # stepped replay outruns even a mock with real video decoding: each overflow is a recorded SKIP
            assert any(d.event_id == r.event_id and d.route is RouteChoice.SKIP
                       and d.reason_code in ("evicted_lowest_priority", "reasoner_saturated") for d in decisions)
    with capsys.disabled():
        from collections import Counter
        print(f"\n[cloud down] decisions: {dict(Counter(codes))}; "
              f"requests {dict(Counter(r.outcome for r in pipe.routing_log))}")


def test_cloud_failing_mid_call_is_retried_once_then_falls_back_to_local():
    local = MockVLMBackend(BackendKind.LOCAL, model_name="mock-local", text=UNCERTAIN)
    cloud = MockVLMBackend(BackendKind.CLOUD, model_name="mock-cloud", fail=VLMUnavailable, available=True)
    pipe, memory, seen, runs, fps, ev = build(local, cloud, escalate=9)
    pipe.reasoner.watch_health = None  # keep health "up" (a lying probe): every cloud call itself fails
    run(pipe, runs, ev)

    assert pipe.fast.ticks == 300 and pipe.fast.max_blocked_s < 1.0 / fps
    all_cloud = [r for r in pipe.routing_log if r.backend == "cloud"]
    assert all(r.outcome in ("failed", "evicted", "refused") for r in all_cloud)  # none ever succeeded
    cloud_rows = [r for r in all_cloud if r.outcome == "failed"]  # sent (others were outranked before sending)
    assert cloud_rows and all(r.error.startswith("unavailable:") for r in cloud_rows)
    assert len(cloud.calls) == 2 * len(cloud_rows)  # each sent request retried exactly once
    decisions = [d for t, d in seen if t == "routing_decisions"]
    for r in cloud_rows:
        assert any(d.event_id == r.event_id and d.route is RouteChoice.LOCAL and d.fallback_from is RouteChoice.CLOUD
                   for d in decisions)
    st = final_statuses(memory, candidates(seen))
    assert set(st.values()) <= FINAL
    assert all(st[r.event_id] in (EventStatus.REASONED, EventStatus.VERIFIED) for r in cloud_rows)
    assert len(cloud_rows) <= S.router_max_cloud_calls_per_run  # the per-run cap held


def test_a_local_model_that_never_answers_never_blocks_perception():
    local = MockVLMBackend(BackendKind.LOCAL, model_name="mock-stalled", latency_s=float("inf"))
    pipe, memory, seen, runs, fps, ev = build(local, local_timeout_s=0.2)
    run(pipe, runs, ev)

    assert pipe.fast.ticks == 300 and pipe.fast.max_blocked_s < 1.0 / fps
    st = final_statuses(memory, candidates(seen))
    assert set(st.values()) <= {EventStatus.SKIPPED, EventStatus.FAILED}
    failed = [eid for eid, s in st.items() if s is EventStatus.FAILED]
    assert failed
    ends = set()
    for eid in failed:
        last = memory.routing_history(eid)[-1]
        assert last.route is RouteChoice.SKIP and last.reason_code in ("reasoning_unavailable", "stale")
        ends.add(last.reason_code)
    # timed-out calls end reasoning_unavailable; requests queued behind them expire unsent and end stale
    assert ends == {"reasoning_unavailable", "stale"}
    assert all(e.startswith(("timeout:", "deadline:")) for e in
               (a.error for eid in failed for a in memory.reasoning_attempts(eid)))
