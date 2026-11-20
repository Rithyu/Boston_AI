"""Synthetic frame sequences and fakes, so tests run without the real videos."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from infrastructure.video_manager import VideoSource
from models.messages import BoundingBox
from services.detector import Detector, RawDetection

T0 = 1_767_225_600.0


def square_frame(index: int, size: tuple[int, int] = (160, 120), squares: Sequence[tuple[int, int]] | None = None,
                 side: int = 16, step: int = 3) -> np.ndarray:
    """Black frame with white squares. By default one square moves right by `step` px per frame."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    for x, y in squares if squares is not None else [(10 + step * index, h // 2 - side // 2)]:
        img[max(0, y):max(0, y + side), max(0, x):max(0, x + side)] = 255
    return img


class FakeSource(VideoSource):
    """In-memory camera. Frame i has a moving square, and pixel (0,0) channel 0 encodes i % 256."""

    def __init__(self, camera_id: str, n: int, *, fps: float = 10.0, size: tuple[int, int] = (160, 120),
                 delay_s: float = 0.0, fail_at: int | None = None):
        self.camera_id, self.uri = camera_id, f"synthetic://{camera_id}"
        self._n, self._fps, self._size, self._delay, self._fail_at = n, fps, size, delay_s, fail_at
        self._i = 0
        self.closed = False

    def _frame(self, i: int) -> np.ndarray:
        img = square_frame(i, self._size)
        img[0, 0, 0] = i % 256
        return img

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._n

    def read_next(self):
        if self._i >= self._n:
            return None
        if self._fail_at is not None and self._i == self._fail_at:
            raise OSError(f"{self.camera_id}: synthetic decode failure")
        if self._delay:
            time.sleep(self._delay)
        i = self._i
        self._i += 1
        return i, self._frame(i)

    def read_at(self, frame_index: int) -> np.ndarray:
        return self._frame(frame_index)

    def close(self) -> None:
        self.closed = True


class SquareDetector(Detector):
    """Finds white blobs by thresholding; label 'person', class 0. Deterministic."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def labels(self):
        return ["person"]

    def detect_batch(self, images):
        self.calls += 1
        out = []
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray[0, 0] = 0  # ignore the index-encoding pixel
            n, _, stats, _ = cv2.connectedComponentsWithStats((gray > 127).astype(np.uint8))
            dets = []
            for x, y, w, h, area in stats[1:n]:
                if area >= 4:
                    dets.append(RawDetection(bbox=BoundingBox(x1=x, y1=y, x2=x + w, y2=y + h), label="person",
                                             class_id=0, confidence=0.9))
            out.append(dets)
        return out

    def warmup(self) -> None:
        pass


def write_mp4(path: Path, frames: Sequence[np.ndarray], fps: float) -> Path:
    """Write frames with OpenCV's mp4v encoder (no ffmpeg needed)."""
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), "OpenCV cannot write mp4v"
    for f in frames:
        vw.write(f)
    vw.release()
    return path


def flat_frames(values: Sequence[int], size: tuple[int, int] = (160, 120)) -> list[np.ndarray]:
    """Uniform-grey frames; mean intensity survives lossy encoding, so it identifies the frame."""
    w, h = size
    return [np.full((h, w, 3), v, np.uint8) for v in values]
