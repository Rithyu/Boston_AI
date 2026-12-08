"""Phase 5 on the recorded wh026 run: the stub pipeline with SqliteMemory + RunRecorder against the same pipeline with
InMemoryMemory. Persistence must not change what the pipeline does (same channel counts, same records), and the
database must hold the whole run: every candidate, every bus entry, a trace per event."""

from __future__ import annotations

import asyncio

import pytest

from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter, StubVerifier
from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
from config import Settings
from database.sqlite_repository import open_read_only
from infrastructure.annotations import FileAnnotationSource
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.orchestrator import Pipeline, Tracer
from infrastructure.run_recorder import RunRecorder, open_memory
from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
from models.events import EventStatus
from services.tracker import ByteTrackTracker

S = Settings()
RUN = S.reference_run_dir or S.scenestates_dir / "<no stepped_* run recorded>"  # D-046
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not RUN.exists(), reason=f"recorded SceneStates not at {RUN}")]


def _run(memory, recorder=None):  # type: ignore[no-untyped-def]
    runs, scene = read_run(RUN), FileAnnotationSource(S.clip_set_path, S.data_root).load_scene()
    bus = EventBus(CHANNELS, log_capacity=S.bus_log_capacity, observer=recorder.observe if recorder else None)
    pipe = Pipeline(
        perception=ReplayPerception(runs, lambda cam: ByteTrackTracker(
            cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height))),
        trigger=TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path), scene),
        router=StubRouter(S.vlm_local_timeout_s), reasoner=StubReasoner(), verifier=StubVerifier(), memory=memory,
        bus=bus, tracer=Tracer(S.bus_log_capacity), status_interval_s=S.status_interval_s)

    async def go():
        if recorder is not None:
            recorder.attach(bus, pipe.tracer, pipe.status)
            recorder.start()
        try:
            await pipe.run(recorded_batches(runs))
        finally:
            if recorder is not None:
                await recorder.stop(pipe.routing_log)

    asyncio.run(go())
    return pipe, bus


def test_sqlite_memory_changes_nothing_and_stores_the_whole_run(tmp_path):
    fps = float(read_meta(RUN)["fps"])
    ref_mem = InMemoryMemory(S.memory_short_term_s, fps)
    _, ref_bus = _run(ref_mem)

    db = tmp_path / "memory.db"
    mem = open_memory(S, db, "it_run", fps, "stepped")
    rec = RunRecorder(mem, S.status_interval_s)
    pipe, bus = _run(mem, rec)
    ref_events = {eid: asyncio.run(ref_mem.get_event(eid)) for eid in ref_mem._candidates}
    assert mem.close() == {"waiting_for_parent": 0}

    def counts(b):  # type: ignore[no-untyped-def]
        # agent_status heartbeats fire every status_interval_s of WALL time, so their count follows run length
        return {k: (v.published, v.delivered, v.dropped) for k, v in b.stats().items()
                if not k.startswith("agent_status")}

    assert counts(bus) == counts(ref_bus)  # persistence did not change the pipeline's behaviour

    ro = open_read_only(db)
    n = ro.con.execute("SELECT count(*) FROM events WHERE run_id='it_run'").fetchone()[0]
    assert n == len(ref_events)
    statuses = dict(ro.con.execute("SELECT status, count(*) FROM events GROUP BY 1").fetchall())
    assert statuses == {EventStatus.VERIFIED.value: n}  # stub path: every event reasoned and verified
    published = sum(v.published for v in bus.stats().values())
    assert ro.con.execute("SELECT count(*) FROM bus_log").fetchone()[0] == published  # every publish, per queue
    assert ro.con.execute("SELECT count(DISTINCT event_id) FROM trace_hops").fetchone()[0] == n
    assert ro.artifact("it_run", "recorder")["bus_entries_dropped"] == 0
    assert ro.con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    ro.close()
