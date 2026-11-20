"""Annotated-video output: boxes, labels and track ids burned into one mp4 per
camera, for checking perception by eye.

Drawing and encoding run on the annotator's own thread. Encoding is H.264
through an ffmpeg pipe, so the files play in ordinary players. The fast
loop only offers frames to a bounded queue:
  * realtime mode: offer() never blocks; when the queue is full the frame
    is dropped and counted
  * stepped mode: put() runs in an executor and waits for space, so every
    frame is written

Performance runs are measured with annotation OFF; drawing and encoding
compete for CPU.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from models.messages import SceneState

_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
            (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
            (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203)]


def color_for(track_id: str) -> tuple[int, int, int]:
    n = int(track_id.rsplit(":", 1)[1])
    return _PALETTE[n % len(_PALETTE)]


def draw_scene_state(image: np.ndarray, state: SceneState) -> np.ndarray:
    """Return a copy of `image` with tracks (solid boxes, '#id label conf'),
    untracked detections (thin grey boxes) and a header line."""
    out = image.copy()
    for t in state.tracks:
        b = t.bbox
        p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
        c = color_for(t.track_id)
        cv2.rectangle(out, p1, p2, c, 2)
        text = f"#{t.track_id.rsplit(':', 1)[1]} {t.label} {t.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(th + 4, p1[1])
        cv2.rectangle(out, (p1[0], y - th - 4), (p1[0] + tw + 4, y), c, -1)
        cv2.putText(out, text, (p1[0] + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for d in state.frame.detections:
        b = d.bbox
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (160, 160, 160), 1)
    header = (f"{state.camera_id}  frame {state.frame.frame_index}  t={state.timestamp_unix:.1f}"
              f"  dets {len(state.frame.detections)}  tracks {len(state.tracks)}")
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 9 * len(header) + 12), 24), (0, 0, 0), -1)
    cv2.putText(out, header, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class FfmpegVideoWriter:
    """BGR frames -> H.264 mp4 via an ffmpeg subprocess."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float):
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found on PATH (required for annotated output)")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.frames = 0
        w, h = size
        self._proc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def write(self, image: np.ndarray) -> None:
        if (image.shape[1], image.shape[0]) != self.size:
            raise ValueError(f"frame {image.shape[1]}x{image.shape[0]} != writer size {self.size}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(image).tobytes())
        self.frames += 1

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")


_STOP = object()


class AnnotatedVideoSink:
    """Per-camera annotated mp4 files, written on a background thread."""

    def __init__(self, out_dir: Path, fps: float, *, capacity: int = 32, suffix: str = "_annotated"):
        self.out_dir = Path(out_dir)
        self.fps = fps
        self.suffix = suffix
        self._q: queue.Queue = queue.Queue(maxsize=capacity)
        self._writers: dict[str, FfmpegVideoWriter] = {}
        self.dropped = 0
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="annotator", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (item := self._q.get()) is not _STOP:
            if self._error is not None:
                continue
            try:
                for img, st in item:
                    w = self._writers.get(st.camera_id)
                    if w is None:
                        w = self._writers[st.camera_id] = FfmpegVideoWriter(
                            self.out_dir / f"{st.camera_id}{self.suffix}.mp4", (img.shape[1], img.shape[0]), self.fps)
                    w.write(draw_scene_state(img, st))
            except BaseException as e:  # reported on close(), never swallowed
                self._error = e

    def offer(self, images: Sequence[np.ndarray], states: Sequence[SceneState]) -> bool:
        """Non-blocking. False (and counted) if the queue is full."""
        try:
            self._q.put_nowait(list(zip(images, states)))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def put(self, images: Sequence[np.ndarray], states: Sequence[SceneState]) -> None:
        """Blocking. Call from an executor thread, never from the event loop."""
        self._q.put(list(zip(images, states)))

    def close(self) -> dict[str, Path]:
        self._q.put(_STOP)
        self._thread.join()
        for w in self._writers.values():
            w.close()
        if self._error is not None:
            raise RuntimeError(f"annotation failed: {self._error}") from self._error
        return {c: w.path for c, w in self._writers.items()}

    @property
    def frames_written(self) -> dict[str, int]:
        return {c: w.frames for c, w in self._writers.items()}
