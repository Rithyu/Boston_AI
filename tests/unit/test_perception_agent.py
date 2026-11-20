"""Perception agent on synthetic sequences, plus the fast-loop isolation rules."""

from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agents.perception_agent import YoloPerceptionAgent
from infrastructure.clock import RealtimeClock, SteppedClock
from infrastructure.fast_loop import run_perception
from infrastructure.video_manager import VideoManager
from models.events import AgentState, EvidenceKind
from models.messages import SceneState
from services.tracker import ByteTrackTracker
from tests.synthetic import T0, FakeSource, SquareDetector

ROOT = Path(__file__).resolve().parents[2]
CAMS = ["Camera_0000", "Camera_0001"]


def agent():
    return YoloPerceptionAgent(SquareDetector(), lambda cam: ByteTrackTracker(cam, image_size=(160, 120)))


async def run_frames(perc, n=10, cams=CAMS):
    vm = VideoManager([FakeSource(c, n) for c in cams], SteppedClock(T0))
    out = []
    try:
        async for b in vm.batches():
            out.append((b, perc.process_batch(b.frames)))
    finally:
        await vm.aclose()
    return out


def test_scene_states_carry_required_fields():
    perc = agent()
    results = asyncio.run(run_frames(perc))
    assert len(results) == 10
    for batch, states in results:
        assert [s.camera_id for s in states] == CAMS
        for f, s in zip(batch.frames, states):
            assert isinstance(s, SceneState)
            assert s.timestamp_unix == pytest.approx(T0 + f.frame_index / 10)
            assert s.frame.frame_index == f.frame_index
            ev = s.frame.evidence
            assert ev.kind is EvidenceKind.FRAME and ev.uri == f.source_uri and ev.frame_index == f.frame_index
            assert len(s.frame.detections) == 1
            d = s.frame.detections[0]
            assert d.label == "person" and 0 <= d.confidence <= 1 and d.bbox.x2 > d.bbox.x1
            for t in s.tracks:
                assert t.track_id.startswith(f"{s.camera_id}:")


def test_track_ids_stable_and_unique_within_camera_not_across():
    perc = agent()
    results = asyncio.run(run_frames(perc, n=12))
    per_cam: dict[str, set[str]] = {c: set() for c in CAMS}
    first_seen: dict[str, float] = {}
    for _, states in results:
        for s in states:
            ids = [t.track_id for t in s.tracks]
            assert len(ids) == len(set(ids))
            per_cam[s.camera_id].update(ids)
            for t in s.tracks:
                assert first_seen.setdefault(t.track_id, t.first_seen_unix) == t.first_seen_unix
    # one moving square per camera -> exactly one track each, numbered independently
    assert per_cam == {"Camera_0000": {"Camera_0000:1"}, "Camera_0001": {"Camera_0001:1"}}


def test_empty_batch_and_status():
    perc = agent()
    assert perc.process_batch([]) == []
    assert perc.status().state is AgentState.STARTING
    asyncio.run(run_frames(perc, n=3))
    st = perc.status()
    assert st.state is AgentState.RUNNING and st.counters["frames"] == 6 and st.metrics["last_detect_ms"] is not None


def test_reset_one_camera():
    perc = agent()
    asyncio.run(run_frames(perc, n=3))
    perc.reset("Camera_0000")
    assert not any(k.startswith("Camera_0000:") for k in perc._first_seen)


# ---------------------------------------------------------------- fast loop


def run_loop(n=12, mode="stepped", warmup=3):
    clock = SteppedClock(T0) if mode == "stepped" else RealtimeClock(T0, speed=20)
    vm = VideoManager([FakeSource(c, n) for c in CAMS], clock)
    ex = ThreadPoolExecutor(max_workers=1)

    async def go():
        try:
            return await run_perception(vm, agent(), detector_executor=ex, warmup_batches=warmup)
        finally:
            await vm.aclose()
            ex.shutdown()

    return asyncio.run(go())


def test_fast_loop_report_is_measured():
    r = run_loop(n=12)
    assert r.batches_total == 12 and r.mode == "stepped"
    for c in r.cameras:
        assert c.frames_measured == 9 and c.dropped == 0
        # Strictly positive: durations come from perf_counter (sub-microsecond resolution). This assertion
        # once failed with 0.0 because latencies were taken from time.time(), which ticks every ~15.6 ms on
        # Windows; the instrumentation was fixed, not the assertion (D-031).
        for v in (c.decode_fps, c.inference_fps, c.end_to_end_fps, c.latency_ms.p50, c.latency_ms.p99,
                  c.proc_latency_ms.p50):
            assert v is not None and v > 0
        assert c.latency_ms.n == 9
    assert "not measured" not in r.table()


def test_fast_loop_with_too_few_frames_reports_not_measured():
    r = run_loop(n=3, warmup=3)
    c = r.cameras[0]
    assert c.frames_measured == 0 and c.end_to_end_fps is None and c.latency_ms.p50 is None
    assert "not measured" in r.table()


def test_fast_loop_realtime_mode():
    r = run_loop(n=20, mode="realtime", warmup=1)
    assert r.mode == "realtime"
    for c in r.cameras:
        assert c.decoded == c.frames_measured + 1 + c.dropped


FORBIDDEN = ("services.vlm_service", "services.chatbot_service", "agents.reasoner", "httpx", "ollama",
             "anthropic", "openai", "requests")


@pytest.mark.parametrize("rel", ["agents/perception_agent.py", "infrastructure/fast_loop.py",
                                 "infrastructure/video_manager.py", "services/detector.py", "services/tracker.py"])
def test_fast_loop_modules_import_no_vlm_or_network_code(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    bad = {n for n in names if any(n == f or n.startswith(f + ".") for f in FORBIDDEN)}
    assert not bad, f"{rel} imports {bad}"
