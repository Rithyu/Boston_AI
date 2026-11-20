"""Entry point. Phase 1 provides one command:

    .venv\\Scripts\\python main.py perceive [--mode stepped|realtime] [--annotate] [--max-frames N]
                                            [--device cpu] [--imgsz 640] [--threads N]

It runs the fast loop over the working set and prints measured per-camera
performance. The report is also written as JSON under <proc>/reports/ with
its configuration, so every figure has provenance (rule 8).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import Settings


def _build(settings: Settings, args: argparse.Namespace):
    from agents.perception_agent import YoloPerceptionAgent
    from infrastructure.camera_manager import CameraRegistry
    from infrastructure.clock import RealtimeClock, SteppedClock
    from infrastructure.video_manager import OpenCVVideoSource, VideoManager
    from services.detector import YoloDetector
    from services.tracker import ByteTrackTracker

    registry = CameraRegistry.from_file(settings.calibration_path)
    size = (settings.working_width, settings.working_height)
    sources = []
    for cam in registry:
        path = settings.video_path(cam.camera_id)
        sources.append(OpenCVVideoSource(cam.camera_id, path, uri=settings.data_rel(path), expected_size=size))
    clock = (RealtimeClock(settings.t0_unix, args.speed) if args.mode == "realtime"
             else SteppedClock(settings.t0_unix))
    video = VideoManager(sources, clock, max_frames=args.max_frames)
    detector = YoloDetector(settings.weights_path, imgsz=args.imgsz, conf=settings.detector_conf,
                            device=args.device, torch_threads=args.threads)
    labels = dict(enumerate(detector.labels))
    perception = YoloPerceptionAgent(
        detector, lambda cam: ByteTrackTracker(cam, config=settings.tracker_config_resolved, image_size=size, labels=labels))
    return registry, video, detector, perception


async def _perceive(settings: Settings, args: argparse.Namespace) -> int:
    import torch

    from infrastructure.fast_loop import run_perception
    from services.annotator import AnnotatedVideoSink

    registry, video, detector, perception = _build(settings, args)
    print("cameras (from calibration.json):")
    for row in registry.summary():
        print("  ", row)
    print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}  "
          f"threads: {torch.get_num_threads()}")
    detector.warmup(n_images=len(video.camera_ids), size=(settings.working_height, settings.working_width))

    annotator = AnnotatedVideoSink(settings.annotated_dir, video.fps) if args.annotate else None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    recorder = None
    if args.record:
        from infrastructure.scenestate_store import SceneStateRecorder

        tracker_cfg = settings.tracker_config_resolved
        recorder = SceneStateRecorder(
            settings.scenestates_dir / f"{args.mode}_{stamp}", video.camera_ids,
            meta={"args": vars(args), "config": settings.safe_dump(), "fps": video.fps,
                  "tracker_config_path": tracker_cfg,
                  "tracker_config_text": Path(tracker_cfg).read_text(encoding="utf-8") if Path(tracker_cfg).is_file() else None,
                  "videos": {c: settings.data_rel(settings.video_path(c)) for c in video.camera_ids}})
    from infrastructure.machine_condition import SuspendWatch, sample_before_run

    condition = sample_before_run(args.mode)
    print(condition.line())
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")
    suspend = SuspendWatch().start()
    try:
        report = await run_perception(
            video, perception, detector_executor=executor, warmup_batches=args.warmup, annotator=annotator,
            sinks=(recorder,) if recorder else (),
            device=args.device, torch_threads=torch.get_num_threads(), imgsz=args.imgsz,
            weights=settings.weights_path.name)
    finally:
        suspend.stop()
        await video.aclose()
        executor.shutdown(wait=True)
        if recorder:
            recorder.close()
    written = annotator.close() if annotator else {}

    print()
    print(report.table())
    print(condition.line())
    if suspend.run_invalid:
        print(f"INVALID RUN: the system was suspended for {suspend.suspended_s:.1f} s during it; "
              "perf_counter counts through suspend, so its latencies and throughput are not measurements.")
    elif suspend.suspended_s is None:
        print("suspend check: not measured on this platform")
    if report.truncated_cameras:
        print(f"WARNING: cameras still had frames when another ended: {report.truncated_cameras}")
    if annotator:
        print(f"annotated videos ({annotator.frames_written}, dropped {annotator.dropped}):")
        for c, p in written.items():
            print("  ", c, p)
        print("NOTE: this run included annotation; its timings include drawing/encoding load.")

    if recorder:
        print(f"recorded {recorder.written} SceneStates: {recorder.run_dir}")
    out_dir = settings.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"perception_{args.mode}_{args.device}_{stamp}.json"
    path.write_text(json.dumps({"report": report.to_dict(), "args": vars(args), "annotated": bool(annotator),
                                "condition": condition.to_dict(), "suspend": suspend.to_dict(),
                                "config": settings.safe_dump()}, indent=2, default=str), encoding="utf-8")
    print(f"report: {path}")
    return 0


def _churn(settings: Settings, args: argparse.Namespace) -> int:
    from evaluation.track_churn import WH026_PEOPLE_VISIBLE, churn_report, table
    from infrastructure.scenestate_store import read_meta, read_run, replay_tracking
    from services.tracker import ByteTrackTracker

    run_dir = Path(args.run)
    meta = read_meta(run_dir)
    runs = read_run(run_dir)
    fps = float(meta["fps"])
    tracker_cfg = meta.get("tracker_config_path")
    if args.tracker_config:
        tracker_cfg = args.tracker_config
        runs = replay_tracking(runs, lambda cam: ByteTrackTracker(cam, config=tracker_cfg, image_size=(
            settings.working_width, settings.working_height)))
    rows = churn_report(runs, fps=fps, short_s=args.short_s, people_visible=WH026_PEOPLE_VISIBLE)
    print(f"run {run_dir.name}, tracker config {tracker_cfg} ({'replayed' if args.tracker_config else 'as recorded'})")
    print(table(rows))
    out = settings.reports_dir / f"churn_{run_dir.name}_{Path(str(tracker_cfg)).stem}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"rows": [r.to_dict() for r in rows], "run": str(run_dir), "fps": fps,
                               "tracker_config": tracker_cfg, "replayed": bool(args.tracker_config),
                               "tracker_config_text": Path(str(tracker_cfg)).read_text(encoding="utf-8")
                               if Path(str(tracker_cfg)).is_file() else None,
                               "people_visible_source": "annotator count from 1 Hz frames"}, indent=2),
                   encoding="utf-8")
    print(f"report: {out}")
    return 0


def _trigger(settings: Settings, args: argparse.Namespace) -> int:
    from agents.trigger_agent import TrackRuleTrigger, TriggerConfig, run_trigger
    from evaluation.scoring import CANDIDATES_FILE
    from infrastructure.annotations import FileAnnotationSource
    from infrastructure.scenestate_store import read_meta, read_run, replay_tracking
    from services.tracker import ByteTrackTracker

    run_dir = Path(args.run)
    runs = read_run(run_dir)
    tracker_cfg = read_meta(run_dir).get("tracker_config_path")
    if args.retrack:
        tracker_cfg = settings.tracker_config_resolved
        runs = replay_tracking(runs, lambda cam: ByteTrackTracker(cam, config=tracker_cfg, image_size=(
            settings.working_width, settings.working_height)))
    scene = FileAnnotationSource(settings.clip_set_path, settings.data_root).load_scene()  # cameras and zones only
    cfg_path = settings.triggers_path
    cands = run_trigger(TrackRuleTrigger(TriggerConfig.from_file(cfg_path), scene), runs)
    out = settings.candidates_dir / f"{run_dir.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    (out / CANDIDATES_FILE).write_text("".join(c.model_dump_json() + "\n" for c in cands), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "run": str(run_dir), "retracked": bool(args.retrack), "tracker_config": str(tracker_cfg),
        "tracker_config_text": Path(str(tracker_cfg)).read_text(encoding="utf-8") if Path(str(tracker_cfg)).is_file() else None,
        "triggers_config": str(cfg_path), "triggers_config_text": cfg_path.read_text(encoding="utf-8"),
        "candidates": len(cands)}, indent=2), encoding="utf-8")
    from collections import Counter
    print(f"{len(cands)} candidates: {dict(Counter(c.event_type.value for c in cands))}")
    print(f"written: {out}")
    return 0


def _correlate(settings: Settings, args: argparse.Namespace) -> int:
    from evaluation.scoring import INCIDENTS_FILE, load_predictions
    from infrastructure.camera_manager import CameraRegistry
    from infrastructure.scenestate_store import read_run, replay_tracking
    from services.correlation import HomographyGroundProjector, TrackFacts, TransitionCorrelator, records_from_candidates
    from services.tracker import ByteTrackTracker

    pred_dir = Path(args.pred)
    meta = json.loads((pred_dir / "meta.json").read_text(encoding="utf-8"))
    runs = read_run(Path(meta["run"]))
    if meta["retracked"]:  # rebuild exactly the tracks the Trigger saw, so track ids line up
        cfg = meta["tracker_config"]
        runs = replay_tracking(runs, lambda cam: ByteTrackTracker(cam, config=cfg, image_size=(
            settings.working_width, settings.working_height)))
    cands, _ = load_predictions(pred_dir)
    corr = TransitionCorrelator(TrackFacts.from_scene_states(runs), HomographyGroundProjector(
        CameraRegistry.from_file(settings.calibration_path), (settings.working_width, settings.working_height)))
    records = records_from_candidates(cands)
    links = corr.links(records)
    incidents = corr.group(records)
    (pred_dir / INCIDENTS_FILE).write_text("".join(i.model_dump_json() + "\n" for i in incidents), encoding="utf-8")
    by_id = {c.message_id: c for c in cands}
    t0 = settings.t0_unix
    print(f"{len(links)} links, {len(incidents)} incidents")
    for inc in incidents:
        print(f"  incident {inc.incident_id[:8]}: " + ", ".join(
            f"{by_id[e].camera_id} {by_id[e].event_type.value} {by_id[e].t_start_unix - t0:.1f}s {by_id[e].object_ids[0]}"
            for e in inc.event_ids))
        print(f"      {inc.rationale}")
    print(f"written: {pred_dir / INCIDENTS_FILE}")
    return 0


def _pipeline(settings: Settings, args: argparse.Namespace) -> int:
    """Phase 3: replay a recorded run through all six agents (stubs for Router/Reasoner/Verifier/Memory)."""
    from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter, StubVerifier
    from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
    from infrastructure.annotations import FileAnnotationSource
    from infrastructure.event_bus import CHANNELS, EventBus
    from infrastructure.orchestrator import Pipeline, Tracer
    from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
    from services.tracker import ByteTrackTracker

    run_dir = Path(args.run)
    runs, fps = read_run(run_dir), float(read_meta(run_dir)["fps"])
    bus = EventBus(CHANNELS, log_capacity=settings.bus_log_capacity)
    memory = InMemoryMemory(settings.memory_short_term_s, fps)
    scene = FileAnnotationSource(settings.clip_set_path, settings.data_root).load_scene()
    evidence = None
    if args.vlm:  # Phase 4: real Router and Reasoner on the configured backends (Ollama; Gemini if configured)
        from agents.reasoner_agent import VLMReasoner
        from agents.router_agent import RouterConfig, TriageRouter
        from infrastructure.evidence_store import VideoEvidenceStore
        from models.events import BackendKind
        from services.vlm_service import make_backends

        cfg = RouterConfig.from_settings(settings, {c.camera_id: c.fps for c in scene.cameras})
        evidence = VideoEvidenceStore(settings.data_root)
        router = TriageRouter(cfg)
        reasoner = VLMReasoner(make_backends(settings), evidence, image_long_edge_px=settings.vlm_image_long_edge_px,
                               timeouts_s={BackendKind.LOCAL: cfg.local_timeout_s, BackendKind.CLOUD: cfg.cloud_timeout_s},
                               cloud_retries=settings.vlm_cloud_retries)
        asyncio.run(reasoner.probe())
        print("backends: " + "; ".join(f"{k.value}: {reasoner.health_detail[k]}" for k in BackendKind))
    else:
        router, reasoner = StubRouter(settings.vlm_local_timeout_s), StubReasoner(args.reasoner_latency_s)
    pipe = Pipeline(
        perception=ReplayPerception(runs, lambda cam: ByteTrackTracker(
            cam, config=settings.tracker_config_resolved, image_size=(settings.working_width, settings.working_height))),
        trigger=TrackRuleTrigger(TriggerConfig.from_file(settings.triggers_path), scene),
        router=router, reasoner=reasoner,
        verifier=StubVerifier(), memory=memory, bus=bus, tracer=Tracer(settings.bus_log_capacity),
        status_interval_s=settings.status_interval_s,
        cloud_calls_remaining=settings.router_max_cloud_calls_per_run,
        budget_remaining_usd=settings.router_max_cost_usd_per_run)
    from infrastructure.machine_condition import SuspendWatch, sample_before_run
    from infrastructure.orchestrator import paced

    mode = "realtime replay (1x)" if args.realtime else "stepped replay"
    condition = sample_before_run(mode)
    suspend = SuspendWatch().start()
    t = time.perf_counter()
    batches = paced(recorded_batches(runs), 1.0) if args.realtime else recorded_batches(runs)
    try:
        asyncio.run(pipe.run(batches))
    finally:
        if evidence is not None:
            evidence.close()
    wall = time.perf_counter() - t
    suspend.stop()
    print(condition.line())
    if suspend.run_invalid:
        print(f"INVALID RUN: system suspended for {suspend.suspended_s:.1f} s during it")
    f = pipe.fast
    slow = "VLM backends" if args.vlm else f"stub reasoner latency {args.reasoner_latency_s:g} s"
    print(f"{f.ticks} frame batches in {wall:.2f} s wall ({mode}; {slow})")
    print(f"perception task held up after its own work: max {f.max_blocked_s * 1000:.3f} ms, "
          f"mean {f.total_blocked_s / max(f.ticks, 1) * 1000:.3f} ms (frame interval {1000 / fps:.0f} ms)")
    print("channels (published / delivered / dropped / high water / capacity):")
    for name, st in bus.stats().items():
        cap = bus.specs[name.split("->")[0]].capacity
        reasons = f" {st.drop_reasons}" if st.drop_reasons else ""
        print(f"  {name:<40} {st.published:>6} {st.delivered:>6} {st.dropped:>5} {st.high_water:>5} {cap:>5}{reasons}")
    print("final agent status:")
    for name, st in pipe.status().items():
        print(f"  {name.value:<10} {st.state.value:<9} {st.counters}")
    ids = pipe.tracer.event_ids()
    for eid in ids[: args.traces]:
        print(pipe.tracer.format(eid))
    if args.vlm:
        _print_routing(pipe, memory)
        out = settings.reports_dir / f"pipeline_vlm_{'realtime' if args.realtime else 'stepped'}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict
        from evaluation.live_run import models_used

        print("models that answered:", models_used(pipe.routing_log))
        out.write_text(json.dumps({"condition": condition.to_dict(), "suspend": suspend.to_dict(), "mode": mode,
                                   "wall_s": wall, "models_used": models_used(pipe.routing_log),
                                   "routing_log": [asdict(r) for r in pipe.routing_log],
                                   "config": settings.safe_dump()}, indent=2, default=str), encoding="utf-8")
        print(f"report: {out}")
    return 0


async def _live(settings: Settings, args: argparse.Namespace) -> int:
    from evaluation.live_run import run_live

    args.mode, args.speed = "realtime", 1.0
    _registry, video, detector, perception = _build(settings, args)
    detector.warmup(n_images=len(video.camera_ids), size=(settings.working_height, settings.working_width))
    return await run_live(settings, video, detector, perception, args.slow)


def _print_routing(pipe, memory) -> None:  # type: ignore[no-untyped-def]
    from collections import Counter
    import statistics

    codes = Counter()
    for eid in pipe.tracer.event_ids():
        for d in memory.routing_history(eid):
            codes[d.reason_code] += 1
    print("routing decisions by reason:", dict(codes.most_common()))
    log = pipe.routing_log
    print("requests by outcome:", dict(Counter(r.outcome for r in log)))
    for backend in ("local", "cloud"):
        ok = sorted(r.latency_ms for r in log if r.backend == backend and r.outcome == "ok" and r.latency_ms is not None)
        if ok:
            print(f"  {backend}: {len(ok)} answered, latency ms p50 {statistics.median(ok):.0f}, max {ok[-1]:.0f}")
        else:
            print(f"  {backend}: latency not measured (no answered call)")
    for r in [r for r in log if r.outcome == "ok"][:3]:
        rec = None
        for a in memory.reasoning_attempts(r.event_id):
            if a.error is None:
                rec = a
        if rec is not None:
            print(f"  e.g. [{r.reason_code}, p{r.priority}] {rec.model}: {rec.description!r} "
                  f"({rec.uncertainty.value}, confidence {rec.confidence})")


def _score(settings: Settings, args: argparse.Namespace) -> int:
    from evaluation.scoring import load_predictions, score, write_report
    from infrastructure.annotations import FileAnnotationSource
    from models.schemas import ClipSet

    pred_dir = Path(args.pred)
    src = FileAnnotationSource(settings.clip_set_path, settings.data_root)
    src.load_labels()  # evaluation only; also runs the fps/video assertion
    clip: ClipSet = src._load()
    cands, incs = load_predictions(pred_dir)
    report = score(clip, cands, incs)
    print(report.text())
    out = settings.reports_dir / f"score_{pred_dir.name}.json"
    write_report(report, out, {"predictions": str(pred_dir), "labels": str(settings.clip_set_path),
                               "n_candidates": len(cands), "n_incidents": len(incs)})
    print(f"report: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    settings = Settings()
    ap = argparse.ArgumentParser(prog="main.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("perceive", help="run the fast loop (perception) over the working set and measure it")
    p.add_argument("--mode", choices=["stepped", "realtime"], default=settings.playback_mode)
    p.add_argument("--speed", type=float, default=settings.playback_speed)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--annotate", action="store_true", help="write annotated mp4s (affects timing)")
    p.add_argument("--device", default=settings.detector_device)
    p.add_argument("--imgsz", type=int, default=settings.detector_imgsz)
    p.add_argument("--threads", type=int, default=settings.detector_torch_threads)
    p.add_argument("--warmup", type=int, default=3, help="batches excluded from statistics")
    p.add_argument("--record", action="store_true", help="write every SceneState to <scenestates>/<mode>_<stamp>/")
    c = sub.add_parser("churn", help="count track ids per camera in a recorded run (optionally re-tracked)")
    c.add_argument("--run", required=True, help="recorded SceneState run directory")
    c.add_argument("--tracker-config", default=None, help="re-track the recorded detections with this config")
    c.add_argument("--short-s", type=float, default=1.0, help="person tracks shorter than this count as short")
    t = sub.add_parser("trigger", help="run the Trigger offline over a recorded SceneState run")
    t.add_argument("--run", required=True, help="recorded SceneState run directory")
    t.add_argument("--retrack", action="store_true", help="re-track the recorded detections with the current tracker config")
    pl = sub.add_parser("pipeline", help="replay a recorded run through all six agents on the bus (Phase 3 stubs)")
    pl.add_argument("--run", required=True, help="recorded SceneState run directory")
    pl.add_argument("--reasoner-latency-s", type=float, default=0.0, help="stub reasoner await per call")
    pl.add_argument("--traces", type=int, default=2, help="print this many execution traces")
    pl.add_argument("--vlm", action="store_true", help="Phase 4: real Router + Reasoner on the configured VLM backends")
    pl.add_argument("--realtime", action="store_true", help="release batches at scene time (1x) instead of stepped")
    db = sub.add_parser("dashboard", help="open the read-only results view (every figure read from report files)")
    db.add_argument("--port", type=int, default=8501)
    lv = sub.add_parser("live", help="real video at 1x + YOLO + Trigger + slow loop together (the demo condition)")
    lv.add_argument("--slow", choices=["vlm", "stub"], required=True, help="vlm = real backends; stub = no-VLM baseline")
    lv.add_argument("--max-frames", type=int, default=None)
    lv.add_argument("--device", default=settings.detector_device)
    lv.add_argument("--imgsz", type=int, default=settings.detector_imgsz)
    lv.add_argument("--threads", type=int, default=settings.detector_torch_threads)
    vb = sub.add_parser("vlm-bench", help="benchmark the local VLM once on real keyframes (results go to DECISIONS.md)")
    vb.add_argument("--run", required=True, help="recorded SceneState run directory (for real candidates)")
    vb.add_argument("--n", type=int, default=10, help="number of calls")
    k = sub.add_parser("correlate", help="link saved Trigger output across cameras into incidents.jsonl")
    k.add_argument("--pred", required=True, help="Trigger output directory (candidates.jsonl + meta.json)")
    s_ = sub.add_parser("score", help="score saved Trigger output against data/annotations/wh026.json")
    s_.add_argument("--pred", required=True, help="directory holding candidates.jsonl (and optional incidents.jsonl)")
    args = ap.parse_args(argv)
    if args.cmd == "trigger":
        return _trigger(settings, args)
    if args.cmd == "score":
        return _score(settings, args)
    if args.cmd == "correlate":
        return _correlate(settings, args)
    if args.cmd == "pipeline":
        return _pipeline(settings, args)
    if args.cmd == "dashboard":
        import subprocess

        page = Path(__file__).resolve().parent / "dashboard" / "results_view.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(page), "--server.port", str(args.port),
                                "--server.address", "127.0.0.1"])
    if args.cmd == "live":
        return asyncio.run(_live(settings, args))
    if args.cmd == "vlm-bench":
        from evaluation.vlm_bench import run_bench
        return asyncio.run(run_bench(settings, Path(args.run), args.n))
    if args.cmd == "perceive":
        return asyncio.run(_perceive(settings, args))
    if args.cmd == "churn":
        return _churn(settings, args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
