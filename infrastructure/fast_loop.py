"""The fast loop: VideoManager batches -> Perception -> sinks, with measurement.

The only awaits in a tick are:
  * the next FrameBatch from VideoManager (our own decode tasks)
  * perception.process_batch on the dedicated single-thread detector executor
  * stepped-mode annotation only: waiting for space in the annotator queue,
    via the I/O executor
None of these is a VLM, LLM or network call. This module imports nothing
from the reasoning, VLM or chat code (enforced by a test).

Measurement definitions (also in docs/TESTING.md section 4):
  decode FPS     frames decoded / time spent inside cv2 read, per camera
  inference FPS  measured batches / summed detector time. Each batch holds
                 exactly one frame of every camera, so this is the
                 per-camera detector rate; the aggregate is images/s.
  end-to-end FPS SceneStates emitted per camera / wall time of the measured window
  e2e latency    SceneState.emitted_at_perf - frame.available_perf
                 (queueing for the batch/detector + detect + track + build).
                 Origin: stepped = decode finished; realtime = clock released the frame.
  proc latency   SceneState.emitted_at_perf - perf_counter() when the batch was handed to Perception
                 (detect + track + build only)
All durations use time.perf_counter() (CLAUDE.md, Measurement; D-031 lists earlier figures taken from
time.time()). The first `warmup_batches` batches are excluded from every statistic
except decode FPS.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from agents.perception_agent import YoloPerceptionAgent
from infrastructure.metrics import Summary, fmt, rate
from infrastructure.video_manager import FrameBatch, VideoManager
from models.messages import SceneState
from services.annotator import AnnotatedVideoSink

StateSink = Callable[[FrameBatch, list[SceneState]], None]


@dataclass
class CameraPerf:
    camera_id: str
    frames_measured: int
    decoded: int
    dropped: int
    decode_fps: float | None
    inference_fps: float | None
    end_to_end_fps: float | None
    latency_ms: Summary       # end-to-end
    proc_latency_ms: Summary  # processing only
    track_ms: Summary


@dataclass
class PerceptionReport:
    mode: str
    device: str
    torch_threads: int | None
    imgsz: int | None
    weights: str | None
    batches_total: int
    warmup_batches: int
    wall_s_measured: float | None
    detect_batch_ms: Summary
    aggregate_inference_images_per_s: float | None
    aggregate_end_to_end_images_per_s: float | None
    cameras: list[CameraPerf] = field(default_factory=list)
    annotation_dropped: int = 0
    truncated_cameras: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def table(self) -> str:
        head = (f"{'camera':<12}{'frames':>7}{'decode FPS':>11}{'infer FPS':>10}{'e2e FPS':>9}"
                f"{'e2e p50':>9}{'e2e p99':>9}{'proc p50':>10}{'proc p99':>10}{'track p50':>11}{'dropped':>9}")
        rows = [head, "-" * len(head)]
        for c in self.cameras:
            rows.append(f"{c.camera_id:<12}{c.frames_measured:>7}{fmt(c.decode_fps):>11}{fmt(c.inference_fps):>10}"
                        f"{fmt(c.end_to_end_fps):>9}{fmt(c.latency_ms.p50):>9}{fmt(c.latency_ms.p99):>9}"
                        f"{fmt(c.proc_latency_ms.p50):>10}{fmt(c.proc_latency_ms.p99):>10}"
                        f"{fmt(c.track_ms.p50, 2):>11}{c.dropped:>9}")
        rows.append("-" * len(head))
        rows.append("latencies in ms. e2e = frame available -> SceneState; proc = handed to Perception -> SceneState")
        rows.append(f"detector batch of {len(self.cameras)}: p50 {fmt(self.detect_batch_ms.p50)} ms, "
                    f"p99 {fmt(self.detect_batch_ms.p99)} ms (n={self.detect_batch_ms.n}); "
                    f"aggregate inference {fmt(self.aggregate_inference_images_per_s)} img/s, "
                    f"aggregate end-to-end {fmt(self.aggregate_end_to_end_images_per_s)} img/s")
        rows.append(f"mode={self.mode} device={self.device} torch_threads={self.torch_threads} imgsz={self.imgsz} "
                    f"weights={self.weights} batches={self.batches_total} (first {self.warmup_batches} excluded) "
                    f"window={fmt(self.wall_s_measured, 2)} s")
        return "\n".join(rows)


async def run_perception(video: VideoManager, perception: YoloPerceptionAgent, *,
                         detector_executor: ThreadPoolExecutor, warmup_batches: int = 3,
                         sinks: tuple[StateSink, ...] = (), annotator: AnnotatedVideoSink | None = None,
                         device: str = "cpu", torch_threads: int | None = None, imgsz: int | None = None,
                         weights: str | None = None) -> PerceptionReport:
    loop = asyncio.get_running_loop()
    cams = video.camera_ids
    latency: dict[str, list[float]] = {c: [] for c in cams}
    proc: dict[str, list[float]] = {c: [] for c in cams}
    track: dict[str, list[float]] = {c: [] for c in cams}
    measured: dict[str, int] = {c: 0 for c in cams}
    detect_ms: list[float] = []
    n_batches = 0
    window_start: float | None = None
    window_end: float | None = None

    async for batch in video.batches():
        handed = time.perf_counter()
        states = await loop.run_in_executor(detector_executor, perception.process_batch, batch.frames)
        done = time.perf_counter()
        n_batches += 1
        if n_batches == warmup_batches:
            window_start = done
        elif n_batches > warmup_batches:
            window_end = done
            tm = perception.last_timing
            detect_ms.append(tm.detect_s * 1000)
            for f, s in zip(batch.frames, states):
                latency[f.camera_id].append((s.emitted_at_perf - f.available_perf) * 1000)
                proc[f.camera_id].append((s.emitted_at_perf - handed) * 1000)
                track[f.camera_id].append(tm.track_s[f.camera_id] * 1000)
                measured[f.camera_id] += 1
        for sink in sinks:
            sink(batch, states)
        if annotator is not None:
            images = [f.image for f in batch.frames]
            if video.clock.is_realtime:
                annotator.offer(images, states)
            else:
                await loop.run_in_executor(None, annotator.put, images, states)

    window = (window_end - window_start) if window_start is not None and window_end is not None else None
    st = video.stats()
    detect_total_s = sum(detect_ms) / 1000
    cameras = [
        CameraPerf(
            camera_id=c, frames_measured=measured[c], decoded=st[c].decoded, dropped=st[c].dropped,
            decode_fps=st[c].decode_fps, inference_fps=rate(len(detect_ms), detect_total_s),
            end_to_end_fps=rate(measured[c], window or 0.0), latency_ms=Summary.of(latency[c]),
            proc_latency_ms=Summary.of(proc[c]),
            track_ms=Summary.of(track[c]),
        )
        for c in cams
    ]
    total_measured = sum(measured.values())
    return PerceptionReport(
        mode="realtime" if video.clock.is_realtime else "stepped", device=device, torch_threads=torch_threads,
        imgsz=imgsz, weights=weights, batches_total=n_batches, warmup_batches=warmup_batches,
        wall_s_measured=window, detect_batch_ms=Summary.of(detect_ms),
        aggregate_inference_images_per_s=rate(total_measured, detect_total_s),
        aggregate_end_to_end_images_per_s=rate(total_measured, window or 0.0),
        cameras=cameras, annotation_dropped=annotator.dropped if annotator else 0,
        truncated_cameras=list(video.truncated),
    )
