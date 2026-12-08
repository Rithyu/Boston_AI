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

from config import PROJECT_ROOT, Settings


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
            settings.scenestates_dir / f"{args.mode}_{args.device}_{stamp}", video.camera_ids,
            meta={"args": vars(args), "config": settings.safe_dump(), "fps": video.fps,
                  "tracker_config_path": tracker_cfg,
                  "tracker_config_text": Path(tracker_cfg).read_text(encoding="utf-8") if Path(tracker_cfg).is_file() else None,
                  "videos": {c: settings.data_rel(settings.video_path(c)) for c in video.camera_ids}})
    from infrastructure.machine_condition import SuspendWatch, sample_before_run, machine_profile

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
                                "condition": condition.to_dict(), "machine": machine_profile(), "suspend": suspend.to_dict(),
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
    from services.correlation import (HomographyGroundProjector, OneToOneCorrelator, TrackFacts, TransitionCorrelator,
                                      records_from_candidates)
    from services.tracker import ByteTrackTracker

    pred_dir = Path(args.pred)
    meta = json.loads((pred_dir / "meta.json").read_text(encoding="utf-8"))
    runs = read_run(Path(meta["run"]))
    if meta["retracked"]:  # rebuild exactly the tracks the Trigger saw, so track ids line up
        cfg = meta["tracker_config"]
        runs = replay_tracking(runs, lambda cam: ByteTrackTracker(cam, config=cfg, image_size=(
            settings.working_width, settings.working_height)))
    cands, _ = load_predictions(pred_dir)
    registry = CameraRegistry.from_file(settings.calibration_path)
    facts = TrackFacts.from_scene_states(runs)
    projector = HomographyGroundProjector(registry, (settings.working_width, settings.working_height))
    records = records_from_candidates(cands)
    if args.method == "ground":  # D-066: hand-offs read off floor-plane tracks
        from services.ground_tracker import GroundTrackCorrelator, track_scene

        gt = track_scene(runs, projector, (settings.working_width, settings.working_height))
        incidents = GroundTrackCorrelator(gt).group(records)
        s = gt.summary()
        (pred_dir / "ground_tracks.json").write_text(json.dumps(
            {"summary": s, "config": gt.cfg.model_dump(), "identity_status": "tentative",
             "global_tracks": [g.to_dict(settings.t0_unix) for g in gt.global_tracks()]}, indent=1), encoding="utf-8")
        summary = (f"floor-plane tracks: {s['global_tracks']} global from {s['local_tracks']} local person tracks, "
                   f"{s['multi_camera']} seen by 2+ cameras, {s['joined_fragments']} same-camera fragments joined, "
                   f"{s["splits"]} same-camera collisions split, {s["merges"]} global tracks merged; {len(incidents)} incidents (ground, D-066)")
    elif args.method == "components":  # D-037 baseline
        corr = TransitionCorrelator(facts, projector)
        incidents = corr.group(records)
        summary = f"{len(corr.links(records))} links, {len(incidents)} incidents (connected components, D-037)"
    else:
        overlap = registry.ground_overlap()
        corr1 = OneToOneCorrelator(facts, projector, overlap)
        trs = corr1.transitions(records)
        incidents = corr1.group(records)
        summary = (f"overlapping camera pairs from calibration: {len(overlap.pairs)} of 6; "
                   f"{sum(t.kind == 'departure' for t in trs)} departures, {sum(t.kind == 'arrival' for t in trs)} "
                   f"arrivals ({sum(len(t.records) > 1 for t in trs)} grouped from 2+ views); "
                   f"{len(incidents)} incidents (one-to-one, D-045/D-050)")
    (pred_dir / INCIDENTS_FILE).write_text("".join(i.model_dump_json() + "\n" for i in incidents), encoding="utf-8")
    meta["correlation_method"] = args.method
    (pred_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    by_id = {c.message_id: c for c in cands}
    t0 = settings.t0_unix
    print(summary)
    for inc in incidents:
        print(f"  incident {inc.incident_id[:8]}: " + ", ".join(
            f"{by_id[e].camera_id} {by_id[e].event_type.value} {by_id[e].t_start_unix - t0:.1f}s {by_id[e].object_ids[0]}"
            for e in inc.event_ids))
        print(f"      {inc.rationale}")
    print(f"written: {pred_dir / INCIDENTS_FILE}")
    return 0


def _recorded_weights(settings: Settings, run: str | Path) -> Path:
    """The weights a recorded SceneState run was made with, from its meta.json; runs recorded before the setting
    existed in meta came from yolo11n.pt (D-065)."""
    from infrastructure.scenestate_store import read_meta

    sub = ((read_meta(Path(run)).get("config") or {}).get("weights_subpath")) or "weights/yolo11n.pt"
    return settings.data_path(sub)


def _pipeline(settings: Settings, args: argparse.Namespace) -> int:
    """Phase 3: replay a recorded run through all six agents (stub Router/Reasoner unless --vlm; TrackFactVerifier)."""
    from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter
    from agents.verifier_agent import TrackFactVerifier
    from agents.trigger_agent import TrackRuleTrigger, TriggerConfig
    from infrastructure.annotations import FileAnnotationSource
    from infrastructure.event_bus import CHANNELS, EventBus
    from infrastructure.orchestrator import Pipeline, Tracer
    from infrastructure.scenestate_store import ReplayPerception, read_meta, read_run, recorded_batches
    from services.detector import weights_labels
    from services.tracker import ByteTrackTracker

    run_dir = Path(args.run)
    runs, fps = read_run(run_dir), float(read_meta(run_dir)["fps"])
    recorder = None
    if args.db:  # Phase 5: persistent memory + run recorder (bus log, traces, statuses) in one SQLite file
        from infrastructure.run_recorder import RunRecorder, new_run_id, open_memory

        replayed = getattr(args, "recorded_from", None)  # D-063: answers replayed from a recording, no model called
        run_id = new_run_id(f"{'replay_recorded' if replayed else 'pipeline_' + ('vlm' if args.vlm else 'stub')}_"
                            f"{'realtime' if args.realtime else 'stepped'}")
        memory = open_memory(settings, Path(args.db), run_id, fps, "realtime" if args.realtime else "stepped")
        recorder = RunRecorder(memory, settings.status_interval_s)
        bus = EventBus(CHANNELS, log_capacity=settings.bus_log_capacity, observer=recorder.observe)
    else:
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
        if getattr(args, "recorded_from", None):
            from services.recorded_answers import recorded_answers
            from services.vlm_service import RecordedVLMBackend

            answers = recorded_answers(args.recorded_from)
            backends = {k: RecordedVLMBackend(k, [a for a in answers if a.backend is k], speed=args.speed,
                                              source=Path(args.recorded_from).name)
                        for k in BackendKind if any(a.backend is k for a in answers)}
            if not backends:
                print(f"no answered model call is recorded in {args.recorded_from}")
                return 2
        else:
            backends = make_backends(settings)
        reasoner = VLMReasoner(backends, evidence, image_long_edge_px=settings.vlm_image_long_edge_px,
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
        # the vocabulary of the detector that recorded these SceneStates, not today's default (D-065)
        verifier=TrackFactVerifier(weights_labels(_recorded_weights(settings, args.run))), memory=memory, bus=bus, tracer=Tracer(settings.bus_log_capacity),
        status_interval_s=settings.status_interval_s,
        cloud_calls_remaining=settings.router_max_cloud_calls_per_run,
        budget_remaining_usd=settings.router_max_cost_usd_per_run)
    from infrastructure.machine_condition import SuspendWatch, sample_before_run, machine_profile
    from infrastructure.orchestrator import paced

    speed = float(getattr(args, "speed", 1.0) or 1.0)
    mode = (f"realtime replay ({speed:g}x)" if args.realtime else "stepped replay") + (
        ", recorded model answers" if getattr(args, "recorded_from", None) else "")
    condition = sample_before_run(mode)
    suspend = SuspendWatch().start()
    t = time.perf_counter()
    batches = paced(recorded_batches(runs), speed) if args.realtime else recorded_batches(runs)
    if recorder is not None:
        from infrastructure.run_recorder import portable_path

        # Stated from the start, so a page showing the run while it is written names its machine and condition; the
        # complete artifact (wall time, suspend) replaces this one at the end.
        memory.put_artifact("run", {"condition": condition.to_dict(), "machine": machine_profile(), "mode": mode,
                                    "source_run": portable_path(run_dir), "in_progress": True,
                                    "detector": _recorded_weights(settings, args.run).name})
        recorder.attach(bus, pipe.tracer, pipe.status)
    try:
        asyncio.run(run_recorded(pipe, batches, recorder))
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
        # A replay of recorded answers is not a model measurement: its report has its own name, so the Scoreboard's
        # pipeline_vlm_* readers never take it for one (D-063).
        kind = "replay_recorded" if getattr(args, "recorded_from", None) else "pipeline_vlm"
        out = settings.reports_dir / f"{kind}_{'realtime' if args.realtime else 'stepped'}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict
        from evaluation.live_run import models_used

        print("models that answered:", models_used(pipe.routing_log))
        replay = _replay_stats(reasoner, args)
        if replay:
            print(f"recorded answers: {replay['replayed']} replayed of {replay['recorded']} recorded; "
                  f"{replay['not_recorded']} prompt(s) had no recorded answer")
        out.write_text(json.dumps({"condition": condition.to_dict(), "machine": machine_profile(), "suspend": suspend.to_dict(), "mode": mode,
                                   "wall_s": wall, "models_used": models_used(pipe.routing_log), "replay": replay,
                                   "routing_log": [asdict(r) for r in pipe.routing_log],
                                   "config": settings.safe_dump()}, indent=2, default=str), encoding="utf-8")
        print(f"report: {out}")
    if recorder is not None:
        from infrastructure.run_recorder import portable_path

        memory.put_artifact("run", {"condition": condition.to_dict(), "machine": machine_profile(),
                                    "suspend": suspend.to_dict(), "mode": mode, "wall_s": wall,
                                    "source_run": portable_path(run_dir),
                                    "detector": _recorded_weights(settings, args.run).name,
                                    "replay": _replay_stats(reasoner, args) if args.vlm else None})
        left = memory.close()
        print(f"memory: run {memory.run_id} written to {args.db}"
              + (f"; {left['waiting_for_parent']} messages never matched a stored parent" if left["waiting_for_parent"] else ""))
    return 0


def _replay_stats(reasoner, args: argparse.Namespace) -> dict | None:  # type: ignore[no-untyped-def]
    """How many recorded answers a replay used (None for a run that called real models)."""
    src = getattr(args, "recorded_from", None)
    if not src:
        return None
    from infrastructure.run_recorder import portable_path

    bs = list(reasoner.backends.values())
    return {"source_db": portable_path(src), "recorded": sum(b.n_recorded for b in bs), "ambiguous": sum(b.ambiguous for b in bs),
            "replayed": sum(b.hits for b in bs),
            "not_recorded": sum(b.misses for b in bs), "speed": float(args.speed)}


def _replay(settings: Settings, args: argparse.Namespace) -> int:
    """Step 6 (D-063): the recorded SceneStates through the real Perception replay, Trigger, Router, Reasoner, Verifier
    and Memory at scene speed, with the model answers replayed from the demo recording (RecordedVLMBackend). Depends on
    neither the network nor a model; writes a new run into --db (default: the demo's replay.db)."""
    from server.data.db import manifest

    m = manifest() or {}
    src_db = Path(args.recorded_from) if args.recorded_from else (PROJECT_ROOT / m["db"] if m.get("db") else None)
    run = Path(args.run) if args.run else (PROJECT_ROOT / m["source_run"] if m.get("source_run") else None)
    if src_db is None or not src_db.is_file() or run is None or not run.is_dir():
        print("nothing to replay: build the demo bundle first with `python main.py precompute` "
              "(or pass --recorded-from and --run)")
        return 2
    out = Path(args.db)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"replay: {run.name} at {args.speed:g}x, answers recorded in {src_db.name}, into {out}")
    rc = _pipeline(settings, argparse.Namespace(run=str(run), reasoner_latency_s=0.0, traces=0, vlm=True,
                                                realtime=not args.stepped, db=str(out), recorded_from=str(src_db),
                                                speed=args.speed))
    if rc:
        return rc
    run_id, _, incidents = _store_incidents(settings, out, run)  # as precompute does for the demo run
    print(f"incidents: {len(incidents)} (one-to-one, identity tentative) stored with {run_id}")
    return 0


def _doctor(settings: Settings, args: argparse.Namespace) -> int:
    """Step 6 (D-064): one PASS / WARN / FAIL line per check; non-zero exit on any FAIL."""
    from infrastructure.doctor import FAIL, WARN, run_checks

    checks = run_checks(settings, live=args.mode == "live", port=args.port)
    print(f"doctor ({args.mode} demo)")
    for c in checks:
        print("  " + c.line())
    fails, warns = sum(c.status == FAIL for c in checks), sum(c.status == WARN for c in checks)
    print(f"{len(checks)} checks: {fails} FAIL, {warns} WARN")
    return 1 if fails else 0


def _demo(settings: Settings, args: argparse.Namespace) -> int:
    """Step 6 (D-064): doctor, then a fresh copy of the demo database for this session, then the app with PLAY.
    The copy is what PLAY writes into; demo.db itself is never written by the app."""
    import sqlite3

    rc = _doctor(settings, argparse.Namespace(mode="replay", port=args.port))
    if rc:
        print("demo not started: fix the FAIL lines above (python main.py doctor)")
        return rc
    from server.data.db import manifest

    src = PROJECT_ROOT / manifest()["db"]  # doctor checked the manifest and the database
    dst = Path(args.db)
    for suffix in ("", "-wal", "-shm"):  # the previous session's copy: generated by this command only
        Path(str(dst) + suffix).unlink(missing_ok=True)
    s_con, d_con = sqlite3.connect(f"file:{src}?mode=ro", uri=True), sqlite3.connect(dst)
    try:
        s_con.backup(d_con)  # consistent copy, WAL included
        d_con.execute("PRAGMA journal_mode=WAL")
    finally:
        s_con.close()
        d_con.close()
    print(f"session database: {dst} (a copy of {src.name}; PLAY writes new runs here)")

    import uvicorn

    from server.app import create_app
    from server.launcher import RunLauncher

    app = create_app(dst.resolve(), launcher=RunLauncher(dst.resolve()))
    print(f"Vision system demo: http://127.0.0.1:{args.port}  (PLAY = replay at 1x, recorded answers, offline)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _build_fixture(settings: Settings, args: argparse.Namespace) -> int:
    """tests/fixtures/wh026.db: the stub pipeline (stepped) over a recorded run, then VACUUM. Replaces the file."""
    import sqlite3

    run = Path(args.run) if args.run else settings.reference_run_dir
    if run is None:
        print("no recorded stepped run: record one with `main.py perceive --record`, or pass --run")
        return 2
    out = Path(args.out)
    for suffix in ("", "-wal", "-shm"):
        Path(str(out) + suffix).unlink(missing_ok=True)
    rc = _pipeline(settings, argparse.Namespace(run=str(run), reasoner_latency_s=0.0, traces=0, vlm=False,
                                                realtime=False, db=str(out)))
    if rc:
        return rc
    con = sqlite3.connect(out)
    con.execute("VACUUM")
    con.close()
    print(f"fixture: {out} ({out.stat().st_size / 1e6:.1f} MB) from {run}")
    return 0


def _store_incidents(settings: Settings, db: Path, run: Path):  # type: ignore[no-untyped-def]
    """One-to-one correlation (D-045/D-050, identity tentative) of the newest run's own events in `db`, stored with
    that run. The tracks come from re-tracking the recorded SceneStates, as the pipeline's Perception did."""
    from database.sqlite_repository import SqliteRepository
    from infrastructure.camera_manager import CameraRegistry
    from infrastructure.scenestate_store import read_run, replay_tracking
    from services.correlation import HomographyGroundProjector, OneToOneCorrelator, TrackFacts
    from services.tracker import ByteTrackTracker

    repo = SqliteRepository(db)
    try:
        run_id = repo.latest_run()
        records = [repo.get_event(eid) for (eid,) in repo.con.execute(
            "SELECT event_id FROM events WHERE run_id=? ORDER BY t_start_unix, event_id", (run_id,))]
        runs = replay_tracking(read_run(run), lambda cam: ByteTrackTracker(  # the tracks the pipeline's Perception made
            cam, config=settings.tracker_config_resolved, image_size=(settings.working_width, settings.working_height)))
        registry = CameraRegistry.from_file(settings.calibration_path)
        corr = OneToOneCorrelator(TrackFacts.from_scene_states(runs),
                                  HomographyGroundProjector(registry, (settings.working_width, settings.working_height)),
                                  registry.ground_overlap())
        incidents = corr.group(records)
        for inc in incidents:
            repo.insert_incident(run_id, inc)
        # floor-plane tracks of the same tracks (D-066), stored as a run artifact for the map, player and incidents
        from services.ground_tracker import track_scene

        size = (settings.working_width, settings.working_height)
        gt = track_scene(runs, HomographyGroundProjector(registry, size), size)
        repo.put_artifact(run_id, "ground_tracks", {
            "summary": gt.summary(), "config": gt.cfg.model_dump(), "identity_status": "tentative",
            "global_tracks": [g.to_dict(settings.t0_unix) for g in gt.global_tracks()]})
    finally:
        repo.close()
    return run_id, records, incidents


def _precompute(settings: Settings, args: argparse.Namespace) -> int:
    """Demo data for the front end (Step 4 part; Step 6 adds the rest). Writes <out>/demo.db from a stepped
    `pipeline --vlm` run with the configured local model, stores the one-to-one incidents of that run's own events
    (identity tentative), extracts the 5 fps working set as JPEGs for the player, and writes <out>/manifest.json."""
    import cv2

    from infrastructure.run_recorder import code_version, portable_path

    run = Path(args.run) if args.run else settings.reference_run_dir
    if run is None:
        print("no recorded stepped run: record one with `main.py perceive --record`, or pass --run")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = out / "demo.db"
    for suffix in ("", "-wal", "-shm"):  # generated output of this command only
        Path(str(db) + suffix).unlink(missing_ok=True)
    rc = _pipeline(settings, argparse.Namespace(run=str(run), reasoner_latency_s=0.0, traces=0, vlm=not args.stub,
                                                realtime=False, db=str(db)))
    if rc:
        return rc
    run_id, records, incidents = _store_incidents(settings, db, run)
    frames_dir = Path(args.frames)
    frame_counts: dict[str, int] = {}
    for video in sorted(settings.proc_dir.glob("*.mp4")):  # the 5 fps working set the run was recorded from
        cam_dir = frames_dir / video.stem
        cam_dir.mkdir(parents=True, exist_ok=True)
        cap, n = cv2.VideoCapture(str(video)), 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            cv2.imwrite(str(cam_dir / f"{n:03d}.jpg"), cv2.resize(img, (args.frame_width, args.frame_width * 9 // 16),
                                                                  interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            n += 1
        cap.release()
        frame_counts[video.stem] = n
    manifest = {"run_id": run_id, "db": portable_path(db), "source_run": portable_path(run),
                "playback_mode": "stepped", "slow_loop": "stub" if args.stub else f"local:{settings.vlm_local_model}",
                "incidents": len(incidents), "correlation": "one_to_one (D-045/D-050)",
                "frames_dir": portable_path(frames_dir), "frame_width": args.frame_width,
                "frame_height": args.frame_width * 9 // 16, "frames_per_camera": frame_counts,
                "fps": settings.working_fps, "code_version": code_version(),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"demo data: {db} (run {run_id}, {len(records)} events, {len(incidents)} incidents); "
          f"frames {frame_counts} in {frames_dir}")
    return 0


async def run_recorded(pipe, batches, recorder) -> None:  # type: ignore[no-untyped-def]
    """pipe.run with the run recorder polling alongside it (if any), then its final flush."""
    if recorder is not None:
        recorder.start()
    try:
        await pipe.run(batches)
    finally:
        if recorder is not None:
            await recorder.stop(pipe.routing_log)


async def _live(settings: Settings, args: argparse.Namespace) -> int:
    from evaluation.live_run import run_live

    args.mode, args.speed = "realtime", 1.0
    _registry, video, detector, perception = _build(settings, args)
    detector.warmup(n_images=len(video.camera_ids), size=(settings.working_height, settings.working_width))
    return await run_live(settings, video, detector, perception, args.slow, db=args.db)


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
    meta_path = pred_dir / "meta.json"
    method = json.loads(meta_path.read_text(encoding="utf-8")).get("correlation_method") if meta_path.is_file() else None
    # one report per correlation method, so the D-037 baseline and the one-to-one result sit side by side
    out = settings.reports_dir / (f"score_{pred_dir.name}" + (f"_{method}" if method else "") + ".json")
    write_report(report, out, {"predictions": str(pred_dir), "labels": str(settings.clip_set_path),
                               "n_candidates": len(cands), "n_incidents": len(incs), "correlation_method": method})
    print(f"report: {out}")
    return 0


def _identity(settings: Settings, args: argparse.Namespace) -> int:
    """Step 7 (D-066): k of n per labelled subject on floor-plane tracks. Reads the saved predictions, the global
    tracks `correlate --method ground` wrote next to them, and the newest score report of those predictions.
    Evaluation only: the answer key is read and nothing is set from it."""
    from evaluation.identity import identity_consistency, text

    pred_dir = Path(args.pred)
    gt_path = pred_dir / "ground_tracks.json"
    scores = sorted(settings.reports_dir.glob(f"score_{pred_dir.name}*.json"), key=lambda p: p.stat().st_mtime)
    if not gt_path.is_file() or not scores:
        print(f"needs {gt_path.name} (main.py correlate --pred {pred_dir} --method ground) and a score report "
              f"(main.py score --pred {pred_dir})")
        return 2
    gdoc = json.loads(gt_path.read_text(encoding="utf-8"))
    gid_of = {m["track_id"]: g["gid"] for g in gdoc["global_tracks"] for m in g["members"]}
    cands = {}
    with (pred_dir / "candidates.jsonl").open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            cands[c["message_id"]] = c
    rep = json.loads(scores[-1].read_text(encoding="utf-8"))
    matches = [(m["label_id"], (cands.get(m["pred_id"], {}).get("object_ids") or [None])[0])
               for t in rep["score"]["per_type"] for m in t.get("matches", [])]
    key = json.loads(Path(settings.clip_set_path).read_text(encoding="utf-8"))
    subjects = {e["event_id"]: list(e.get("object_ids") or []) for e in key.get("events", [])}
    result = identity_consistency(matches, subjects, gid_of)
    print(text(result))
    meta = json.loads((pred_dir / "meta.json").read_text(encoding="utf-8")) if (pred_dir / "meta.json").is_file() else {}
    rec = meta.get("run")
    weights = None
    if rec and (PROJECT_ROOT / rec / "meta.json").is_file():
        cfg = json.loads((PROJECT_ROOT / rec / "meta.json").read_text(encoding="utf-8")).get("config") or {}
        weights = Path(cfg.get("weights_subpath") or "weights/yolo11n.pt").name
    out = settings.reports_dir / f"identity_{pred_dir.name}.json"
    out.write_text(json.dumps({"identity": result, "provenance": {
        "predictions": str(pred_dir), "score_report": scores[-1].name, "ground_tracks": str(gt_path),
        "ground_config": gdoc.get("config"), "ground_summary": gdoc.get("summary"), "recording": rec,
        "detector": weights, "labels": str(settings.clip_set_path), "mode": "stepped" if "stepped" in pred_dir.name else None}},
        indent=2), encoding="utf-8")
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
    p.add_argument("--device", default=settings.detector_device, choices=("cpu", "mps", "cuda"))
    p.add_argument("--imgsz", type=int, default=settings.detector_imgsz)
    p.add_argument("--threads", type=int, default=settings.detector_torch_threads)
    p.add_argument("--warmup", type=int, default=3, help="batches excluded from statistics")
    p.add_argument("--record", action="store_true", help="write every SceneState to <scenestates>/<mode>_<device>_<stamp>/")
    c = sub.add_parser("churn", help="count track ids per camera in a recorded run (optionally re-tracked)")
    c.add_argument("--run", required=True, help="recorded SceneState run directory")
    c.add_argument("--tracker-config", default=None, help="re-track the recorded detections with this config")
    c.add_argument("--short-s", type=float, default=1.0, help="person tracks shorter than this count as short")
    t = sub.add_parser("trigger", help="run the Trigger offline over a recorded SceneState run")
    t.add_argument("--run", required=True, help="recorded SceneState run directory")
    t.add_argument("--retrack", action="store_true", help="re-track the recorded detections with the current tracker config")
    pl = sub.add_parser("pipeline", help="replay a recorded run through all six agents on the bus (stub slow loop unless --vlm)")
    pl.add_argument("--run", required=True, help="recorded SceneState run directory")
    pl.add_argument("--reasoner-latency-s", type=float, default=0.0, help="stub reasoner await per call")
    pl.add_argument("--traces", type=int, default=2, help="print this many execution traces")
    pl.add_argument("--vlm", action="store_true", help="Phase 4: real Router + Reasoner on the configured VLM backends")
    pl.add_argument("--realtime", action="store_true", help="release batches at scene time (1x) instead of stepped")
    pl.add_argument("--db", default=None, help="Phase 5: persist memory and the run log to this SQLite file "
                    "(e.g. the configured db path); default keeps memory in process only")
    bf = sub.add_parser("build-fixture", help="Phase 5: build the test fixture DB from a recorded stepped run "
                        "(stub slow loop, so it needs no model and is reproducible)")
    bf.add_argument("--run", default=None, help="recorded SceneState run directory (default: the reference run)")
    bf.add_argument("--out", default=str(Path(__file__).resolve().parent / "tests" / "fixtures" / "wh026.db"))
    pc = sub.add_parser("precompute", help="Step 4: demo data for the front end (demo.db, incidents, player frames)")
    pc.add_argument("--run", default=None, help="recorded SceneState run directory (default: the reference run)")
    pc.add_argument("--out", default=str(settings.data_path("proc/demo")))
    pc.add_argument("--frames", default=str(settings.data_path("proc/demo/frames")),
                    help="player frames (JPEG), served by `main.py app` at /frames")
    pc.add_argument("--frame-width", type=int, default=960)
    pc.add_argument("--stub", action="store_true", help="stub slow loop instead of the configured local model")
    ap_ = sub.add_parser("app", help="Review Phase 2 front end: the React app and its JSON API over the demo database (read-only)")
    ap_.add_argument("--db", default=None, help="database to show (default: the demo bundle's, from main.py precompute)")
    ap_.add_argument("--port", type=int, default=8501)
    dr = sub.add_parser("doctor", help="Step 6: preflight checks before a demo (PASS / WARN / FAIL per line)")
    dr.add_argument("--mode", choices=("replay", "live"), default="replay", help="which demo the checks are for")
    dr.add_argument("--port", type=int, default=8501)
    dm = sub.add_parser("demo", help="Step 6: doctor, a fresh session copy of the demo database, and the app with PLAY")
    dm.add_argument("--port", type=int, default=8501)
    dm.add_argument("--db", default=str(settings.data_path("proc/demo/replay.db")),
                    help="session database (replaced on every start; PLAY writes runs here)")
    rp = sub.add_parser("replay", help="Step 6: the recorded run through the real agents at 1x, model answers replayed "
                                       "from the demo recording (no model, no network)")
    rp.add_argument("--db", default=str(settings.data_path("proc/demo/replay.db")), help="run database to write into")
    rp.add_argument("--recorded-from", default=None, help="database holding the recorded answers (default: demo.db)")
    rp.add_argument("--run", default=None, help="recorded SceneState run (default: the demo's source run)")
    rp.add_argument("--speed", type=float, default=1.0, help="scene seconds per wall second (1 = realtime)")
    rp.add_argument("--stepped", action="store_true", help="no pacing: every batch as fast as the agents take it")
    lv = sub.add_parser("live", help="real video at 1x + YOLO + Trigger + slow loop together (the demo condition)")
    lv.add_argument("--slow", choices=["vlm", "stub"], required=True, help="vlm = real backends; stub = no-VLM baseline")
    lv.add_argument("--max-frames", type=int, default=None)
    lv.add_argument("--device", default=settings.detector_device, choices=("cpu", "mps", "cuda"))
    lv.add_argument("--imgsz", type=int, default=settings.detector_imgsz)
    lv.add_argument("--threads", type=int, default=settings.detector_torch_threads)
    lv.add_argument("--db", default=None, help="Phase 5: persist memory and the run log to this SQLite file")
    vb = sub.add_parser("vlm-bench", help="benchmark the local VLM once on real keyframes (results go to DECISIONS.md)")
    vb.add_argument("--run", required=True, help="recorded SceneState run directory (for real candidates)")
    vb.add_argument("--n", type=int, default=10, help="number of calls")
    k = sub.add_parser("correlate", help="link saved Trigger output across cameras into incidents.jsonl")
    k.add_argument("--pred", required=True, help="Trigger output directory (candidates.jsonl + meta.json)")
    k.add_argument("--method", choices=("one_to_one", "components", "ground"), default="one_to_one",
                   help="one_to_one (D-045, reported) or components (D-037 baseline)")
    idn = sub.add_parser("identity", help="k of n per labelled subject on floor-plane tracks (evaluation, D-066)")
    idn.add_argument("--pred", required=True, help="predictions directory after `correlate --method ground` and `score`")
    s_ = sub.add_parser("score", help="score saved Trigger output against data/annotations/wh026.json")
    s_.add_argument("--pred", required=True, help="directory holding candidates.jsonl (and optional incidents.jsonl)")
    args = ap.parse_args(argv)
    if args.cmd == "trigger":
        return _trigger(settings, args)
    if args.cmd == "score":
        return _score(settings, args)
    if args.cmd == "identity":
        return _identity(settings, args)
    if args.cmd == "correlate":
        return _correlate(settings, args)
    if args.cmd == "pipeline":
        return _pipeline(settings, args)
    if args.cmd == "precompute":
        return _precompute(settings, args)
    if args.cmd == "doctor":
        return _doctor(settings, args)
    if args.cmd == "demo":
        return _demo(settings, args)
    if args.cmd == "replay":
        return _replay(settings, args)
    if args.cmd == "build-fixture":
        return _build_fixture(settings, args)
    if args.cmd == "app":
        import uvicorn

        from server.app import create_app

        app = create_app(Path(args.db).resolve() if args.db else None)
        print(f"Vision system app: http://127.0.0.1:{args.port}  (database: {app.state.api.db_path})")
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
        return 0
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
