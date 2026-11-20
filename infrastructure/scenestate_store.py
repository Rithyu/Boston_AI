"""Record SceneStates to disk and read them back, so later stages run offline.

One run is a directory:

    <scenestates_dir>/<run_id>/
        meta.json              config, tracker config, per-camera video uri and fps
        Camera_0000.jsonl      one SceneState per line, in frame order
        ...

`SceneStateRecorder` is a `fast_loop.StateSink`: pass it to `run_perception(sinks=...)`.
`read_run` validates every line back into a SceneState, so a recording is
checked by the same models the live pipeline uses.

`replay_tracking` re-runs only the tracker over recorded detections. Each
SceneState's FrameObservation keeps the detector output, so tracker settings
(`track_buffer`, `match_thresh`, ...) can be compared without re-running YOLO.
It reuses `YoloPerceptionAgent`, so replayed tracks are built by exactly the
code the live pipeline uses.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import IO

import numpy as np

from agents.base import PerceptionAgent
from infrastructure.video_manager import DecodedFrame, FrameBatch
from models.messages import SceneState
from services.detector import Detector, RawDetection
from services.tracker import Tracker

META = "meta.json"


class SceneStateRecorder:
    """Append each SceneState as one JSON line in its camera's file."""

    def __init__(self, run_dir: Path, camera_ids: Sequence[str], meta: dict[str, object]):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        self._files: dict[str, IO[str]] = {
            c: (self.run_dir / f"{c}.jsonl").open("w", encoding="utf-8", newline="\n") for c in camera_ids
        }
        self.written = 0

    def __call__(self, batch: FrameBatch, states: list[SceneState]) -> None:
        for s in states:
            self._files[s.camera_id].write(s.model_dump_json() + "\n")
            self.written += 1

    def close(self) -> None:
        for f in self._files.values():
            f.close()


def read_meta(run_dir: Path) -> dict[str, object]:
    return json.loads((Path(run_dir) / META).read_text(encoding="utf-8"))


def read_run(run_dir: Path) -> dict[str, list[SceneState]]:
    """Per camera, the SceneStates in frame order. Raises on any invalid line."""
    out: dict[str, list[SceneState]] = {}
    for path in sorted(Path(run_dir).glob("*.jsonl")):
        states = [SceneState.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        idx = [s.frame.frame_index for s in states]
        if idx != sorted(idx) or len(set(idx)) != len(idx):
            raise ValueError(f"{path.name}: frame indices are not strictly increasing")
        out[path.stem] = states
    if not out:
        raise FileNotFoundError(f"no *.jsonl SceneState files in {run_dir}")
    return out


class _ReplayDetector(Detector):
    """Returns pre-recorded detections instead of running a model."""

    def __init__(self) -> None:
        self._next: list[list[RawDetection]] = []

    @property
    def labels(self) -> Sequence[str]:
        return ()

    def load(self, dets: list[list[RawDetection]]) -> None:
        self._next = dets

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[list[RawDetection]]:
        out, self._next = self._next, []
        if len(out) != len(images):
            raise RuntimeError("replay detector was not loaded for this batch")
        return out

    def warmup(self) -> None:
        return None


class ReplayPerception(PerceptionAgent):
    """A PerceptionAgent fed from a recording: the real YoloPerceptionAgent, with the detector replaced by
    the recorded detections of each (camera, frame). Tracking and SceneState building are the live code.

    Use with `recorded_batches(runs)`, which yields DecodedFrame batches (one frame per camera per index).
    """

    def __init__(self, runs: dict[str, Sequence[SceneState]], tracker_factory: Callable[[str], Tracker]):
        from agents.perception_agent import YoloPerceptionAgent

        self._dets = {(cam, s.frame.frame_index): [RawDetection(bbox=d.bbox, label=d.label, class_id=d.class_id,
                                                                confidence=d.confidence) for d in s.frame.detections]
                      for cam, states in runs.items() for s in states}
        self._detector = _ReplayDetector()
        self.inner = YoloPerceptionAgent(self._detector, tracker_factory)

    def process_batch(self, frames: Sequence[DecodedFrame]) -> list[SceneState]:
        self._detector.load([self._dets[(f.camera_id, f.frame_index)] for f in frames])
        return self.inner.process_batch(frames)

    def reset(self, camera_id: str | None = None) -> None:
        self.inner.reset(camera_id)

    def status(self):
        return self.inner.status()


def recorded_batches(runs: dict[str, Sequence[SceneState]]):
    """DecodedFrame batches in frame order, one frame per camera, as VideoManager would deliver them."""
    by_index: dict[int, list[SceneState]] = {}
    for cam in sorted(runs):
        for s in runs[cam]:
            by_index.setdefault(s.frame.frame_index, []).append(s)
    blank: dict[tuple[int, int], np.ndarray] = {}
    for idx in sorted(by_index):
        batch = []
        for s in by_index[idx]:
            f = s.frame
            img = blank.setdefault((f.width, f.height), np.zeros((f.height, f.width, 3), np.uint8))
            now, now_perf = time.time(), time.perf_counter()
            batch.append(DecodedFrame(camera_id=s.camera_id, frame_index=f.frame_index, timestamp_unix=f.timestamp_unix,
                                      decode_start_wall_unix=now, ingest_wall_unix=now, available_wall_unix=now,
                                      decode_start_perf=now_perf, ingest_perf=now_perf, available_perf=now_perf,
                                      source_uri=f.evidence.uri, image=img))
        yield batch


def replay_tracking(
    runs: dict[str, Iterable[SceneState]], tracker_factory: Callable[[str], Tracker],
) -> dict[str, list[SceneState]]:
    """Re-track recorded detections with a fresh tracker per camera."""
    from agents.perception_agent import YoloPerceptionAgent

    detector = _ReplayDetector()
    agent = YoloPerceptionAgent(detector, tracker_factory)
    blank: dict[tuple[int, int], np.ndarray] = {}
    out: dict[str, list[SceneState]] = {}
    for cam, states in runs.items():
        out[cam] = []
        for s in states:
            f = s.frame
            img = blank.setdefault((f.width, f.height), np.zeros((f.height, f.width, 3), np.uint8))
            now, now_perf = time.time(), time.perf_counter()
            frame = DecodedFrame(camera_id=cam, frame_index=f.frame_index, timestamp_unix=f.timestamp_unix,
                                 decode_start_wall_unix=now, ingest_wall_unix=now, available_wall_unix=now,
                                 decode_start_perf=now_perf, ingest_perf=now_perf, available_perf=now_perf,
                                 source_uri=f.evidence.uri, image=img)
            detector.load([[RawDetection(bbox=d.bbox, label=d.label, class_id=d.class_id, confidence=d.confidence)
                            for d in f.detections]])
            out[cam].extend(agent.process_batch([frame]))
    return out
