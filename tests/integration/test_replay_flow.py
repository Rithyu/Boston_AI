"""Step 6 replay (D-063) on the recorded wh026 run: record a run whose (mock) model answers depend on the exact prompt,
read the answers back from its database, and replay the same scene through the real agents with RecordedVLMBackend.
No event may get an answer recorded for another, and an unmatched prompt is a counted skip, never an answer."""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from agents.reasoner_agent import VLMReasoner
from agents.router_agent import RouterConfig, TriageRouter
from agents.stub_agents import StubVerifier
from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
from config import Settings
from database.sqlite_repository import open_read_only
from infrastructure.annotations import FileAnnotationSource
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.evidence_store import VideoEvidenceStore
from infrastructure.orchestrator import Pipeline, Tracer
from infrastructure.run_recorder import RunRecorder, open_memory
from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
from models.events import BackendKind
from services.recorded_answers import recorded_answers
from services.tracker import ByteTrackTracker
from services.vlm_service import MockVLMBackend, RecordedVLMBackend, VLMRequest

S = Settings(vlm_local_json=True)  # JSON prompts carry the event's facts, so each event has its own prompt
RUN = S.reference_run_dir or S.scenestates_dir / "<no stepped_* run recorded>"  # D-046
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not RUN.exists(), reason=f"recorded SceneStates not at {RUN}")]


def answer_for(request: VLMRequest) -> str:
    digest = hashlib.sha256(request.user_prompt.encode()).hexdigest()[:16]
    return json.dumps({"description": f"answer to {digest}", "observations": [], "inferences": [],
                       "uncertainty": "uncertain"})


def _run(db, run_id, backend):  # type: ignore[no-untyped-def]
    runs, fps = read_run(RUN), float(read_meta(RUN)["fps"])
    scene = FileAnnotationSource(S.clip_set_path, S.data_root).load_scene()
    memory = open_memory(S, db, run_id, fps, "stepped")
    recorder = RunRecorder(memory, S.status_interval_s)
    bus = EventBus(CHANNELS, log_capacity=S.bus_log_capacity, observer=recorder.observe)
    cfg = RouterConfig.from_settings(S, {c.camera_id: c.fps for c in scene.cameras})
    evidence = VideoEvidenceStore(S.data_root)
    reasoner = VLMReasoner({BackendKind.LOCAL: backend}, evidence, image_long_edge_px=S.vlm_image_long_edge_px,
                           timeouts_s={BackendKind.LOCAL: cfg.local_timeout_s, BackendKind.CLOUD: cfg.cloud_timeout_s})
    pipe = Pipeline(
        perception=ReplayPerception(runs, lambda cam: ByteTrackTracker(
            cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height))),
        trigger=TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path), scene),
        router=TriageRouter(cfg), reasoner=reasoner, verifier=StubVerifier(), memory=memory, bus=bus,
        tracer=Tracer(S.bus_log_capacity), status_interval_s=S.status_interval_s)

    async def go():
        recorder.attach(bus, pipe.tracer, pipe.status)
        recorder.start()
        try:
            await pipe.run(recorded_batches(runs))
        finally:
            await recorder.stop(pipe.routing_log)

    try:
        asyncio.run(go())
    finally:
        evidence.close()
    memory.close()


def answers_by_event(db, run_id) -> dict[tuple, str]:  # type: ignore[no-untyped-def]
    """Raw answer per event, keyed by what the event is (camera, type, time, trigger reason), not its random id."""
    ro = open_read_only(db)
    try:
        rows = ro.con.execute(
            "SELECT e.primary_camera_id, e.event_type, e.t_start_unix, e.trigger_reason, r.raw_text "
            "FROM reasoning_results r JOIN events e ON e.event_id = r.event_id "
            "WHERE e.run_id = ? AND r.error IS NULL", (run_id,)).fetchall()
    finally:
        ro.close()
    return {tuple(r[:4]): r[4] for r in rows}


def test_a_replay_gives_every_event_the_answer_recorded_for_it(tmp_path):
    recording, replay = tmp_path / "recording.db", tmp_path / "replay.db"
    model = MockVLMBackend(BackendKind.LOCAL, model_name="mock-local", text=answer_for)
    _run(recording, "recorded", model)
    recorded = answers_by_event(recording, "recorded")
    assert recorded, "the recording answered no event"

    answers = recorded_answers(recording)
    assert len(answers) == len(recorded) and {a.model for a in answers} == {"mock-local"}
    backend = RecordedVLMBackend(BackendKind.LOCAL, answers, source="recording.db")
    assert backend.ambiguous == 0
    _run(replay, "replayed", backend)

    # Routing reads the reasoner queue depth when each candidate arrives, and the queue drains concurrently, so two
    # stepped runs of one scene can refuse, evict or coalesce different events (D-063 (f), measured: 2 of 6 runs
    # differed). What must hold every time: no event ever gets another event's answer, and every request the
    # recording never answered is a counted `reasoning_unavailable` skip, never an invented answer.
    replayed = answers_by_event(replay, "replayed")
    assert backend.hits >= 1 and backend.hits == len(replayed)
    assert all(recorded.get(k) == text for k, text in replayed.items()), "an event got an answer recorded for another"
    ro = open_read_only(replay)
    try:
        unavailable = ro.con.execute(
            "SELECT COUNT(*) FROM routing_decisions d JOIN events e ON e.event_id = d.event_id "
            "WHERE e.run_id = 'replayed' AND d.reason_code = 'reasoning_unavailable'").fetchone()[0]
    finally:
        ro.close()
    assert unavailable == backend.misses
