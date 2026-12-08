"""One run of the recorded wh026 SceneStates through all six agents on the bus (Phase 3).

Perception is the real YoloPerceptionAgent tracking the recorded detections (ReplayPerception), the
Trigger is the real TrackRuleTrigger with config/triggers.yaml, and Router, Reasoner, Verifier and
Memory are the Phase 3 stubs. No VLM, no database, no dashboard.
"""

from __future__ import annotations

import asyncio

import pytest

from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter, StubVerifier
from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
from config import Settings
from infrastructure.annotations import FileAnnotationSource
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.orchestrator import Pipeline, Tracer
from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
from models.events import AgentName, AgentState, EventStatus, EventType, RouteChoice
from services.tracker import ByteTrackTracker

S = Settings()
# The run is set by VS_REFERENCE_RUN, else the newest stepped_* recording on this machine (D-046).
RUN = S.reference_run_dir or S.scenestates_dir / "<no stepped_* run recorded>"
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not RUN.exists(), reason=f"recorded SceneStates not at {RUN}")]

SIX = {AgentName.PERCEPTION, AgentName.TRIGGER, AgentName.ROUTER, AgentName.REASONER, AgentName.VERIFIER,
       AgentName.MEMORY}


def build(reasoner=None, verifier=None):
    runs = read_run(RUN)
    fps = float(read_meta(RUN)["fps"])
    seen: list[tuple[str, object]] = []
    bus = EventBus(CHANNELS, log_capacity=S.bus_log_capacity, observer=lambda topic, msg: seen.append((topic, msg)))
    memory = InMemoryMemory(S.memory_short_term_s, fps)
    pipe = Pipeline(
        perception=ReplayPerception(runs, lambda cam: ByteTrackTracker(
            cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height))),
        trigger=TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path),
                                 FileAnnotationSource(S.clip_set_path, S.data_root).load_scene()),
        router=StubRouter(request_deadline_s=S.vlm_local_timeout_s), reasoner=reasoner or StubReasoner(),
        verifier=verifier or StubVerifier(), memory=memory, bus=bus, tracer=Tracer(S.bus_log_capacity),
        status_interval_s=S.status_interval_s)
    return pipe, memory, bus, seen, runs, fps


async def run_with_status_polls(pipe, runs):
    polls = []

    async def poll():
        while True:
            polls.append(pipe.status())
            await asyncio.sleep(0.05)

    poller = asyncio.create_task(poll())
    await pipe.run(recorded_batches(runs))
    poller.cancel()
    return polls


def candidates_of(seen):
    return [m for t, m in seen if t == "candidates.memory"]


def test_one_event_reaches_the_verifier_through_all_six_agents(capsys):
    pipe, memory, bus, seen, runs, fps = build()
    polls = asyncio.run(run_with_status_polls(pipe, runs))

    # every message on the bus validated against its Pydantic model
    assert seen
    for topic, msg in seen:
        assert type(msg).model_validate(msg.model_dump()) == msg, topic

    # one labelled event, end to end: person_B entering aisle_lane on Camera_0003 at about 9.4 s
    entry = next(c for c in candidates_of(seen) if c.event_type is EventType.ZONE_ENTRY
                 and 8.0 <= c.t_start_unix - S.t0_unix <= 11.0)
    record = asyncio.run(memory.get_event(entry.message_id))
    assert record.status is EventStatus.VERIFIED and record.verification is not None
    hops = pipe.tracer.trace(entry.message_id)
    order = [h.agent for h in hops]
    for earlier, later in [("perception", "trigger"), ("trigger", "router"), ("router", "reasoner"),
                           ("reasoner", "verifier")]:
        assert order.index(earlier) < order.index(later), order
    assert set(order) == {a.value for a in SIX}
    assert all(h.ms_since_prev is None or h.ms_since_prev >= 0 for h in hops)
    with capsys.disabled():
        print("\n" + pipe.tracer.format(entry.message_id))

    # the perception task was never held up longer than one frame interval
    assert pipe.fast.ticks == 300
    assert pipe.fast.max_blocked_s < 1.0 / fps, pipe.fast

    # agent status was queryable while it ran, for all six agents
    assert any(set(p) == SIX and all(s.state is AgentState.RUNNING for s in p.values()) for p in polls)

    # every candidate was recorded; no queue ever exceeded its capacity
    cands = candidates_of(seen)
    assert len(cands) == len({c.message_id for c in cands}) > 0
    for c in cands:
        assert asyncio.run(memory.get_event(c.message_id)) is not None
    for name, st in bus.stats().items():
        spec = bus.specs[name.split("->")[0]]
        assert st.high_water <= spec.capacity, name


def test_a_slow_reasoner_never_blocks_perception_and_overflow_is_recorded_not_lost():
    pipe, memory, bus, seen, runs, fps = build(reasoner=StubReasoner(latency_s=0.3))
    asyncio.run(pipe.run(recorded_batches(runs)))

    assert pipe.fast.max_blocked_s < 1.0 / fps, pipe.fast
    drops = bus.channel("reasoning_requests", AgentName.REASONER).stats().drop_reasons
    cand_drops = bus.channel("candidates.router", AgentName.ROUTER).stats().drop_reasons
    refused = drops.get("refused_lowest_priority", 0)
    evicted = drops.get("evicted_lowest_priority", 0) + cand_drops.get("evicted_lowest_priority", 0)
    assert refused + evicted > 0, "with a 0.3 s reasoner the 8-deep request queue must overflow"
    statuses = [asyncio.run(memory.get_event(c.message_id)).status for c in candidates_of(seen)]
    assert statuses.count(EventStatus.SKIPPED) == refused + evicted  # each refusal and eviction became a SKIP
    skips = [m for t, m in seen if t == "routing_decisions" and m.route is RouteChoice.SKIP]
    assert {s.reason_code for s in skips} <= {"reasoner_saturated", "evicted_lowest_priority"}
    assert set(statuses) <= {EventStatus.SKIPPED, EventStatus.VERIFIED}  # nothing lost, nothing left half-done


class ExplodingVerifier(StubVerifier):
    def verify(self, result, facts):
        raise RuntimeError("verifier exploded")


def test_a_failing_agent_degrades_alone_and_the_others_carry_on():
    pipe, memory, bus, seen, runs, fps = build(verifier=ExplodingVerifier())
    polls = asyncio.run(run_with_status_polls(pipe, runs))

    v = pipe.runners[AgentName.VERIFIER]
    assert v.errors > 0 and "verifier exploded" in v.last_error
    others = {n: r for n, r in pipe.runners.items() if n is not AgentName.VERIFIER}
    assert all(r.errors == 0 for r in others.values())
    assert any(p[AgentName.VERIFIER].state is AgentState.DEGRADED and
               all(p[n].state is AgentState.RUNNING for n in others) for p in polls)
    statuses = {asyncio.run(memory.get_event(c.message_id)).status for c in candidates_of(seen)}
    assert statuses == {EventStatus.REASONED}  # recorded and reasoned; verification never arrived


def test_on_states_hook_sees_every_batch():
    pipe, memory, bus, seen, runs, fps = build()
    calls = []
    pipe.on_states = lambda frames, states, handed, done: calls.append((len(frames), len(states), done >= handed))
    asyncio.run(pipe.run(recorded_batches(runs)))
    assert len(calls) == 300 and all(f == s == 4 and ok for f, s, ok in calls)


class ClaimingReasoner(StubReasoner):
    """Canned claims, so the real Verifier has something to check against the recorded tracks."""

    async def reason(self, request):
        from models.events import ClaimKind, UncertaintyLevel
        from models.messages import Claim

        r = await super().reason(request)
        cam = request.evidence[0].camera_id
        claims = [Claim(kind=ClaimKind.OBSERVATION, text="a worker", camera_id=cam, object_label="worker"),
                  Claim(kind=ClaimKind.OBSERVATION, text="a bicycle", camera_id=cam, object_label="bicycle"),
                  Claim(kind=ClaimKind.INFERENCE, text="restocking", camera_id=cam, object_label="person")]
        return r.model_copy(update={"claims": claims, "uncertainty": UncertaintyLevel.CONFIDENT})


def test_the_real_verifier_checks_claims_against_recorded_tracks():
    """Step 2: TrackFactVerifier in the six-agent pipeline. No bicycle is tracked in the wh026 recording (YOLO does
    track a 'truck' on Camera_0000, so 'truck' would not do), so every result is unsupported; the worker claim is
    checked against person tracks; the inference is never supported."""
    from agents.verifier_agent import TrackFactVerifier
    from models.events import VerificationVerdict as V
    from services.detector import coco_labels

    ver = TrackFactVerifier(coco_labels())
    pipe, memory, bus, seen, runs, fps = build(reasoner=ClaimingReasoner(), verifier=ver)
    asyncio.run(pipe.run(recorded_batches(runs)))
    results = [m for t, m in seen if t == "verification_results"]
    assert results and ver.verified == len(results)
    for v in results:
        assert v.verdict is V.UNSUPPORTED
        worker, bicycle, inference = v.checks
        assert worker.verdict in (V.SUPPORTED, V.UNSUPPORTED) and bicycle.verdict is V.UNSUPPORTED
        assert inference.verdict is not V.SUPPORTED
    assert sum(c.verdict is V.SUPPORTED for v in results for c in v.checks) > 0
