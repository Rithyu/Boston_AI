"""Per-camera multi-object tracking: a thin adapter over Ultralytics' own
ByteTrack (`ultralytics.trackers.byte_tracker.BYTETracker`), configured by
its `bytetrack.yaml`.

Why an adapter is needed at all (verified in ultralytics 8.4.215,
trackers/track.py lines 51 and 123): `model.track()` on in-memory frames
uses ONE tracker for every image in the batch. A 4-camera batch would mix
all cameras into one set of tracks. Ultralytics gives each stream its own
tracker only when it reads the streams itself, which would bypass our
shared playback clock. So we run batched detection and keep one
BYTETracker per camera. This module does not reimplement ByteTrack.

Track ids are unique within a camera only: each adapter numbers its own
tracks from 1, and Perception prefixes them with the camera id.

Class-aware association (`class_aware: True` in the tracker YAML, D-035).
Ultralytics' ByteTrack associates detections to tracks regardless of class,
so a person's lost track can be revived by a box detected where she stood.
With class_aware the adapter keeps one BYTETracker per class id, and a track
can only ever match detections of its own class.

Id safety. Ultralytics draws track ids from a class-level counter
(`BaseTrack._count`) that every BYTETracker construction resets to 0. With
several trackers alive (cameras, classes), a reset would let a tracker reissue
an id that is still in use. The adapter restores the counter after creating a
tracker, so it never goes backwards, and maps every (class tracker, id) pair to
its own per-camera id.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from models.events import TrackState
from models.messages import BoundingBox
from services.detector import RawDetection


class RawTrack(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    local_id: int = Field(ge=0)
    bbox: BoundingBox
    label: str
    class_id: int = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    state: TrackState
    hits: int = Field(ge=1)


class Tracker(ABC):
    camera_id: str

    @abstractmethod
    def update(self, detections: Sequence[RawDetection], frame_index: int) -> list[RawTrack]:
        """Advance to frame_index (strictly increasing; gaps allowed) and
        return the tracks matched in this frame. Synchronous."""

    @abstractmethod
    def reset(self) -> None: ...


class _Dets:
    """Minimal numpy-backed stand-in for ultralytics Boxes, which is what BYTETracker.update expects."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> _Dets:
        return _Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def _load_config(config: str):
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(config)))
    if cfg.tracker_type != "bytetrack":
        raise ValueError(f"{config} is a {cfg.tracker_type} config; this adapter wraps ByteTrack only")
    return cfg


class ByteTrackTracker(Tracker):
    def __init__(self, camera_id: str, *, config: str = "bytetrack.yaml", image_size: tuple[int, int] = (1280, 720),
                 labels: dict[int, str] | None = None):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.camera_id = camera_id
        self.config = config
        self._args = _load_config(config)
        self.class_aware = bool(getattr(self._args, "class_aware", False))
        self._cls = BYTETracker
        self._w, self._h = image_size
        self._labels = labels or {}
        self.reset()

    def _new_tracker(self):
        from ultralytics.trackers.basetrack import BaseTrack

        saved = BaseTrack._count
        tracker = self._cls(self._args)  # its constructor resets the shared counter to 0
        BaseTrack._count = max(BaseTrack._count, saved)  # never let ids go backwards for live trackers
        return tracker

    def reset(self) -> None:
        self._trackers: dict[int | None, object] = {}  # class id -> BYTETracker (None = one class-agnostic tracker)
        self._ids: dict[tuple[int | None, int], int] = {}
        self._next_id = 0
        self._last_frame: int | None = None

    def _tracker_for(self, key: int | None):
        t = self._trackers.get(key)
        if t is None:
            t = self._trackers[key] = self._new_tracker()
        return t

    def _id(self, key: int | None, tid: int) -> int:
        k = (key, tid)
        if k not in self._ids:
            self._next_id += 1
            self._ids[k] = self._next_id
        return self._ids[k]

    def update(self, detections: Sequence[RawDetection], frame_index: int) -> list[RawTrack]:
        if self._last_frame is not None:
            if frame_index <= self._last_frame:
                raise ValueError(f"{self.camera_id}: frame_index must increase ({frame_index} after {self._last_frame})")
            # Dropped frames: advance the Kalman filter once per missing frame,
            # so motion prediction spans the real gap.
            for _ in range(frame_index - self._last_frame - 1):
                for t in self._trackers.values():
                    t.update(_empty())
        self._last_frame = frame_index

        labels = {d.class_id: d.label for d in detections}
        groups: dict[int | None, list[RawDetection]] = {}
        if self.class_aware:
            for d in detections:
                groups.setdefault(d.class_id, []).append(d)
            for key in self._trackers:  # classes absent this frame still age their lost tracks
                groups.setdefault(key, [])
        else:
            groups[None] = list(detections)

        rows: list[tuple[int | None, list[float]]] = []
        hits: dict[tuple[int | None, int], int] = {}
        for key in sorted(groups, key=lambda k: -1 if k is None else k):
            tracker = self._tracker_for(key)
            res = tracker.update(_as_dets(groups[key]))
            rows += [(key, r) for r in np.asarray(res).reshape(-1, 8).tolist()]
            hits.update({(key, t.track_id): t.tracklet_len + 1 for t in tracker.tracked_stracks})

        out: list[RawTrack] = []
        for key, (x1, y1, x2, y2, tid, score, k, _idx) in rows:
            # ByteTrack returns Kalman-filtered boxes that can leave the image; clip them.
            x1, x2 = max(0.0, min(x1, self._w)), max(0.0, min(x2, self._w))
            y1, y2 = max(0.0, min(y1, self._h)), max(0.0, min(y2, self._h))
            if x2 <= x1 or y2 <= y1:
                continue
            k = int(k)
            out.append(RawTrack(local_id=self._id(key, int(tid)), bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                                label=labels.get(k) or self._labels.get(k, str(k)), class_id=k,
                                confidence=float(min(1.0, max(0.0, score))), state=TrackState.ACTIVE,
                                hits=max(1, int(hits.get((key, int(tid)), 1)))))
        return out


def _empty() -> _Dets:
    return _Dets(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))


def _as_dets(detections: Sequence[RawDetection]) -> _Dets:
    if not detections:
        return _empty()
    xyxy = np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections], np.float32)
    conf = np.array([d.confidence for d in detections], np.float32)
    cls = np.array([d.class_id for d in detections], np.float32)
    return _Dets(xyxy, conf, cls)
