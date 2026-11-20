"""Perception agent: batched detection + per-camera ByteTrack -> SceneState.

Fast loop. Synchronous only (FastLoopAgent rejects async methods), and
this module imports nothing from the VLM, reasoning or chat code (checked
by tests/unit/test_perception_agent.py). It runs on the fast loop's
dedicated detector thread.

Track ids are '<camera_id>:<n>' where n comes from that camera's own
tracker. They are unique within a camera and carry no cross-camera meaning.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from agents.base import PerceptionAgent
from infrastructure.video_manager import DecodedFrame
from models.events import AgentName, AgentState, EvidenceKind, LoopSide
from models.messages import (
    GLOBAL_CAMERA_ID,
    AgentStatus,
    EvidenceRef,
    FrameObservation,
    ObjectDetection,
    ObjectTrack,
    SceneState,
)
from services.detector import Detector
from services.tracker import Tracker


@dataclass
class BatchTiming:
    """Wall-clock durations of the latest process_batch call, measured with perf_counter."""

    detect_s: float = 0.0
    track_s: dict[str, float] = field(default_factory=dict)
    build_s: float = 0.0
    n_images: int = 0


class YoloPerceptionAgent(PerceptionAgent):
    def __init__(self, detector: Detector, tracker_factory: Callable[[str], Tracker]):
        self._detector = detector
        self._factory = tracker_factory
        self._trackers: dict[str, Tracker] = {}
        self._first_seen: dict[str, float] = {}
        self.last_timing: BatchTiming | None = None
        self._frames = 0
        self._detections = 0
        self._batches = 0

    def _tracker(self, camera_id: str) -> Tracker:
        t = self._trackers.get(camera_id)
        if t is None:
            t = self._trackers[camera_id] = self._factory(camera_id)
        return t

    def process_batch(self, frames: Sequence[DecodedFrame]) -> list[SceneState]:
        if not frames:
            return []
        timing = BatchTiming(n_images=len(frames))
        t = time.perf_counter()
        raw = self._detector.detect_batch([f.image for f in frames])
        timing.detect_s = time.perf_counter() - t
        if len(raw) != len(frames):
            raise RuntimeError(f"detector returned {len(raw)} results for {len(frames)} frames")

        out: list[SceneState] = []
        for frame, dets in zip(frames, raw):
            cam, ts = frame.camera_id, frame.timestamp_unix
            t = time.perf_counter()
            tracks = self._tracker(cam).update(dets, frame.frame_index)
            timing.track_s[cam] = time.perf_counter() - t

            t = time.perf_counter()
            evidence = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri=frame.source_uri,
                                   frame_index=frame.frame_index, t_start_unix=ts, t_end_unix=ts)
            detections = [
                ObjectDetection(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                frame_index=frame.frame_index, bbox=d.bbox, label=d.label, class_id=d.class_id,
                                confidence=d.confidence)
                for d in dets
            ]
            obs = FrameObservation(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                   frame_index=frame.frame_index, width=frame.width, height=frame.height,
                                   ingest_wall_unix=frame.ingest_wall_unix, detections=detections, evidence=evidence)
            track_msgs = []
            for r in tracks:
                tid = f"{cam}:{r.local_id}"
                first = self._first_seen.setdefault(tid, ts)
                track_msgs.append(ObjectTrack(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                              track_id=tid, label=r.label, bbox=r.bbox, confidence=r.confidence,
                                              state=r.state, first_seen_unix=first, hits=r.hits))
            out.append(SceneState(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                  frame=obs, tracks=track_msgs))
            timing.build_s += time.perf_counter() - t
            self._detections += len(dets)

        self._frames += len(frames)
        self._batches += 1
        self.last_timing = timing
        return out

    def reset(self, camera_id: str | None = None) -> None:
        cams = [camera_id] if camera_id is not None else list(self._trackers)
        for c in cams:
            if c in self._trackers:
                self._trackers[c].reset()
            self._first_seen = {k: v for k, v in self._first_seen.items() if not k.startswith(f"{c}:")}

    def status(self) -> AgentStatus:
        lt = self.last_timing
        return AgentStatus(
            camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.PERCEPTION,
            agent=AgentName.PERCEPTION, loop=LoopSide.FAST,
            state=AgentState.RUNNING if self._batches else AgentState.STARTING,
            counters={"batches": self._batches, "frames": self._frames, "detections": self._detections},
            metrics={"last_detect_ms": lt.detect_s * 1000 if lt else None},
        )
