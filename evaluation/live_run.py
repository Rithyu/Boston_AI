"""Live run: real video at 1x, real YOLO perception, real Trigger, and the slow loop, all on one machine at once.

This is the condition a demo runs in: YOLO and the local VLM (Ollama) compete for the same CPU. Recorded
replay never measured that, because it feeds recorded detections and YOLO never runs (D-041). Two variants:

  --slow vlm   TriageRouter + VLMReasoner on the configured backends (Ollama; Gemini if configured)
  --slow stub  the same live perception with an instant stub slow loop: the no-VLM baseline

Reported, all perf_counter: perception (detector batch ms, e2e latency, frames dropped per camera by the
realtime clock, held-up time), the routing log (local and cloud call latency under contention, outcomes
by priority) and the models that actually answered (Gemini returns `modelVersion`; D-043).
The machine condition and the suspend check are recorded (TESTING.md 4a, 4b).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict

from infrastructure.metrics import Summary


def _summ(xs: list[float]) -> dict:
    s = Summary.of(xs)
    return {"n": s.n, "p50": s.p50, "p99": s.p99}


def detector_profile(detector) -> dict:  # type: ignore[no-untyped-def]
    """What produced the detector timings, read from the detector object itself (not the config default, which a
    --device flag overrides). A field the detector does not expose is None."""
    try:
        import torch
        threads = torch.get_num_threads()
    except Exception:  # noqa: BLE001 - never invent a thread count
        threads = None
    return {"device": getattr(detector, "device", None), "imgsz": getattr(detector, "imgsz", None),
            "conf": getattr(detector, "conf", None), "weights": getattr(detector, "weights_name", None),
            "torch_threads": threads}


def models_used(routing_log) -> dict[str, int]:  # type: ignore[no-untyped-def]
    """Which backend/model actually answered, as the provider reported it (Gemini: modelVersion)."""
    return dict(Counter(f"{r.backend}:{r.model}" for r in routing_log if r.outcome == "ok" and r.model))


def by_priority(routing_log) -> dict[str, int]:  # type: ignore[no-untyped-def]
    return dict(sorted(Counter(f"p{r.priority} {r.outcome}" for r in routing_log).items()))


def latency_by_backend(routing_log) -> dict[str, dict]:  # type: ignore[no-untyped-def]
    out = {}
    for b in ("local", "cloud"):
        xs = [r.latency_ms for r in routing_log if r.backend == b and r.outcome == "ok" and r.latency_ms is not None]
        out[b] = _summ(xs) if xs else {"n": 0, "p50": None, "p99": None}  # None = not measured, never 0
    return out


async def run_live(settings, video, detector, perception, slow: str, db=None) -> int:  # type: ignore[no-untyped-def]
    """db: optional SQLite path (Phase 5). Memory then persists there, with the run recorder alongside."""
    from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter
    from agents.verifier_agent import TrackFactVerifier
    from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
    from infrastructure.annotations import FileAnnotationSource
    from infrastructure.event_bus import CHANNELS, EventBus
    from infrastructure.machine_condition import SuspendWatch, sample_before_run, machine_profile
    from infrastructure.orchestrator import Pipeline, Tracer

    scene = FileAnnotationSource(settings.clip_set_path, settings.data_root).load_scene()
    fps = video.fps
    evidence = backends = None
    if slow == "vlm":
        from agents.reasoner_agent import VLMReasoner
        from agents.router_agent import RouterConfig, TriageRouter
        from infrastructure.evidence_store import VideoEvidenceStore
        from models.events import BackendKind
        from services.vlm_service import make_backends

        cfg = RouterConfig.from_settings(settings, {c.camera_id: c.fps for c in scene.cameras})
        evidence = VideoEvidenceStore(settings.data_root)
        backends = make_backends(settings)
        router = TriageRouter(cfg)
        reasoner = VLMReasoner(backends, evidence, image_long_edge_px=settings.vlm_image_long_edge_px,
                               timeouts_s={BackendKind.LOCAL: cfg.local_timeout_s, BackendKind.CLOUD: cfg.cloud_timeout_s},
                               cloud_retries=settings.vlm_cloud_retries)
        await reasoner.probe()
        print("backends: " + "; ".join(f"{k.value}: {reasoner.health_detail[k]}" for k in BackendKind))
    else:
        router, reasoner = StubRouter(settings.vlm_local_timeout_s), StubReasoner()

    e2e: list[float] = []
    detect: list[float] = []

    def on_states(frames, states, handed, done):  # type: ignore[no-untyped-def]
        tm = getattr(perception, "last_timing", None)
        if tm is not None:
            detect.append(tm.detect_s * 1000)
        for f, s in zip(frames, states):
            e2e.append((s.emitted_at_perf - f.available_perf) * 1000)

    recorder = None
    if db is not None:
        from pathlib import Path

        from infrastructure.run_recorder import RunRecorder, new_run_id
        from infrastructure.run_recorder import open_memory

        memory = open_memory(settings, Path(db), new_run_id(f"live_{slow}_realtime"), fps, "realtime")
        recorder = RunRecorder(memory, settings.status_interval_s)
        bus = EventBus(CHANNELS, log_capacity=settings.bus_log_capacity, observer=recorder.observe)
    else:
        memory = InMemoryMemory(settings.memory_short_term_s, fps)
        bus = EventBus(CHANNELS, log_capacity=settings.bus_log_capacity)
    pipe = Pipeline(perception=perception, trigger=TrackRuleTrigger(TriggerConfig.from_file(settings.triggers_path), scene),
                    router=router, reasoner=reasoner, verifier=TrackFactVerifier(detector.labels),
                    memory=memory, bus=bus,
                    tracer=Tracer(settings.bus_log_capacity), status_interval_s=settings.status_interval_s,
                    cloud_calls_remaining=settings.router_max_cloud_calls_per_run,
                    budget_remaining_usd=settings.router_max_cost_usd_per_run, on_states=on_states)

    async def frames():
        async for batch in video.batches():
            yield batch.frames

    mode = f"live realtime 1x, YOLO + slow loop '{slow}'"
    condition = sample_before_run(mode)
    print(condition.line())
    suspend = SuspendWatch().start()
    t = time.perf_counter()
    if recorder is not None:  # stated from the start; the full report replaces it at the end
        memory.put_artifact("run", {"mode": mode, "condition": condition.to_dict(), "machine": machine_profile(),
                                    "in_progress": True})
        recorder.attach(bus, pipe.tracer, pipe.status)
        recorder.start()
    try:
        await pipe.run(frames())
    finally:
        if recorder is not None:
            await recorder.stop(pipe.routing_log)
        suspend.stop()
        await video.aclose()
        if evidence is not None:
            evidence.close()
        for b in (backends or {}).values():
            await b.aclose()
    wall = time.perf_counter() - t

    st = video.stats()
    log = pipe.routing_log
    report = {
        "mode": mode, "condition": condition.to_dict(), "machine": machine_profile(), "suspend": suspend.to_dict(), "wall_s": wall,
        "detector": detector_profile(detector),
        "perception": {"batches": pipe.fast.ticks, "detect_batch_ms": _summ(detect[3:]), "e2e_ms": _summ(e2e[12:]),
                       "max_held_up_ms": pipe.fast.max_blocked_s * 1000,
                       "dropped_per_camera": {c: st[c].dropped for c in video.camera_ids},
                       "decoded_per_camera": {c: st[c].decoded for c in video.camera_ids}},
        "routing": {"latency_ms": latency_by_backend(log), "by_priority": by_priority(log),
                    "models_used": models_used(log), "requests": dict(Counter(r.outcome for r in log))},
        "routing_log": [asdict(r) for r in log], "config": settings.safe_dump(),
    }
    from infrastructure.metrics import fmt

    p = report["perception"]
    print(f"{p['batches']} batches in {wall:.1f} s wall; detector batch ms p50 {fmt(p['detect_batch_ms']['p50'])} "
          f"p99 {fmt(p['detect_batch_ms']['p99'])}; e2e ms p50 {fmt(p['e2e_ms']['p50'])} p99 {fmt(p['e2e_ms']['p99'])}; "
          f"held up max {p['max_held_up_ms']:.2f} ms")
    print("frames dropped by the realtime clock: " + ", ".join(
        f"{c} {p['dropped_per_camera'][c]}/{p['decoded_per_camera'][c]}" for c in p["dropped_per_camera"]))
    r = report["routing"]
    print(f"requests {r['requests']}; by priority {r['by_priority']}")
    print("call latency under contention: " + "; ".join(
        f"{b} n={v['n']} p50 {fmt(v['p50'])} ms p99 {fmt(v['p99'])} ms" for b, v in r["latency_ms"].items())
        + f"; models that answered {r['models_used']}")
    if suspend.run_invalid:
        print(f"INVALID RUN: system suspended for {suspend.suspended_s:.1f} s")
    out = settings.reports_dir / f"live_{slow}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"report: {out}")
    if recorder is not None:
        memory.put_artifact("run", {k: v for k, v in report.items() if k not in ("routing_log", "config")})
        left = memory.close()
        print(f"memory: run {memory.run_id} written to {db}"
              + (f"; {left['waiting_for_parent']} messages never matched a stored parent" if left["waiting_for_parent"] else ""))
    return 0

