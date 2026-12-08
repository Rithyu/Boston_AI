"""One-off benchmark of the local VLM on real keyframes (PHASES Phase 4: benchmark once, record in DECISIONS.md;
never in a test assertion).

Candidates come from replaying a recorded run through the real Trigger; those passing the quality gate are
spread evenly over the run and sent one at a time through the real path: TriageRouter.build_request (keyframe
selection) -> VideoEvidenceStore -> VLMReasoner -> the configured local backend. The first call is the cold
start (model load) and is reported separately, not pooled. Ollama's resident memory is sampled every 0.25 s.
Every figure is measured with perf_counter; the machine condition is recorded (TESTING.md 4a).
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

import psutil


def _ollama_rss_mb() -> float:
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info["name"] or "").lower()
            if name.startswith("ollama") or name.startswith("llama-server"):  # the model runs in llama-server.exe
                total += p.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total / 2**20


async def run_bench(settings, run_dir: Path, n: int) -> int:  # type: ignore[no-untyped-def]
    from agents.reasoner_agent import VLMReasoner
    from agents.router_agent import RouterConfig, TriageRouter
    from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
    from infrastructure.annotations import FileAnnotationSource
    from infrastructure.evidence_store import VideoEvidenceStore
    from infrastructure.machine_condition import SuspendWatch, sample_before_run, machine_profile
    from infrastructure.scenestate_store import read_run, replay_tracking
    from models.events import BackendKind, RouteChoice
    from models.messages import RoutingContext
    from services.tracker import ByteTrackTracker
    from services.vlm_service import make_backends

    scene = FileAnnotationSource(settings.clip_set_path, settings.data_root).load_scene()
    runs = replay_tracking(read_run(run_dir), lambda cam: ByteTrackTracker(
        cam, config=settings.tracker_config_resolved, image_size=(settings.working_width, settings.working_height)))
    trig = TrackRuleTrigger(TriggerConfig.from_file(settings.triggers_path), scene)
    states = sorted((s for ss in runs.values() for s in ss), key=lambda s: (s.timestamp_unix, s.camera_id))
    cands = [c for s in states for c in trig.on_scene_state(s)]
    cands += trig.on_end_of_stream(states[-1].timestamp_unix)
    gated = sorted((c for c in cands if c.trigger_confidence >= settings.router_min_trigger_confidence),
                   key=lambda c: c.timestamp_unix)
    step = max(1, len(gated) // n)
    picked = gated[::step][:n]

    cfg = RouterConfig.from_settings(settings, {c.camera_id: c.fps for c in scene.cameras})
    router = TriageRouter(cfg)
    backends = make_backends(settings)
    local = {BackendKind.LOCAL: backends[BackendKind.LOCAL]}
    evidence = VideoEvidenceStore(settings.data_root)
    reasoner = VLMReasoner(local, evidence, image_long_edge_px=settings.vlm_image_long_edge_px,
                           timeouts_s={BackendKind.LOCAL: cfg.local_timeout_s}, cloud_retries=0)
    await reasoner.probe()
    print(f"local backend: {reasoner.health_detail[BackendKind.LOCAL]}")
    if not reasoner.available[BackendKind.LOCAL]:
        print("local backend not available; nothing measured")
        return 1

    condition = sample_before_run("vlm-bench (sequential local calls, no perception running)")
    print(condition.line())
    rss: list[float] = []
    ram_free: list[float] = []

    async def sampler():
        while True:
            rss.append(_ollama_rss_mb())
            ram_free.append(psutil.virtual_memory().available / 2**30)
            await asyncio.sleep(0.25)

    task = asyncio.create_task(sampler())
    suspend = SuspendWatch().start()
    rows = []
    try:
        for c in picked:
            ctx = RoutingContext(now_scene_unix=c.timestamp_unix, local_available=True, cloud_available=False,
                                 local_queue_depth=0, reasoner_queue_free=8)
            # the benchmark measures calls, not triage: every pick is sent to the local backend
            d = router._call(c, ctx, RouteChoice.LOCAL, "bench", "benchmark call", register=False)
            req = router.build_request(c, d, time.time())
            t = time.perf_counter()
            res = await reasoner.reason(req)
            rows.append({"event_type": c.event_type.value, "frames": len(req.evidence),
                         "frame_refs": [f"{e.camera_id}#{e.frame_index}" for e in req.evidence],
                         "wall_ms": (time.perf_counter() - t) * 1000, "backend_ms": res.latency_ms,
                         "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "error": res.error,
                         "structured": bool(res.claims) or (res.error is None and res.confidence is not None),
                         "claims": len(res.claims), "uncertainty": res.uncertainty.value,
                         "confidence": res.confidence, "description": res.description, "raw_text": res.raw_text[:600]})
            r = rows[-1]
            print(f"  {len(rows):>2} {r['event_type']:<21} {r['frame_refs']}  backend {r['backend_ms']:.0f} ms  "
                  f"wall {r['wall_ms']:.0f} ms  tokens {r['input_tokens']}/{r['output_tokens']}  "
                  f"{'JSON' if r['structured'] else 'unstructured'}  {r['error'] or (r['description'] or '')[:70]!r}")
    finally:
        suspend.stop()
        task.cancel()
        evidence.close()
        for b in backends.values():
            await b.aclose()

    ok = [r for r in rows if r["error"] is None]  # empty answers are errors (bad_response), not results
    cold, warm = (ok[0], ok[1:]) if ok else (None, [])
    lat = sorted(r["backend_ms"] for r in warm)
    summary = {
        "n_calls": len(rows), "n_ok": len(ok), "n_structured": sum(r["structured"] for r in ok),
        "cold_start_backend_ms": cold["backend_ms"] if cold else None,
        "warm_backend_ms_p50": statistics.median(lat) if lat else None,
        "warm_backend_ms_min": lat[0] if lat else None, "warm_backend_ms_max": lat[-1] if lat else None,
        "warm_calls_per_s": (1000 / statistics.median(lat)) if lat else None,
        "ollama_rss_mb_peak": max(rss) if rss else None, "ram_free_gb_min": min(ram_free) if ram_free else None,
        "suspended_s": suspend.suspended_s, "run_invalid": suspend.run_invalid,
    }
    print("summary:", json.dumps(summary, indent=None, default=str))
    out = settings.reports_dir / f"vlm_bench_{settings.vlm_local_model.replace(':', '_')}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": settings.vlm_local_model, "condition": condition.to_dict(), "machine": machine_profile(),
                               "summary": summary, "rows": rows, "config": settings.safe_dump()},
                              indent=2, default=str), encoding="utf-8")
    print(f"report: {out}")
    return 0
