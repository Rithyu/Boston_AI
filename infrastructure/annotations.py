"""Annotation loading behind an interface.

The split matters. The running system receives only `load_scene()`
(cameras and zones). Labelled events and incidents come from
`load_labels()`, which only evaluation code calls. A test in Phase 1 checks
that no module under agents/ or services/ calls load_labels.

`FileAnnotationSource` is the file-backed implementation. When it loads a
clip set it opens every `cameras[].video` and asserts that `cameras[].fps`
equals the file's real frame rate. Event times are seconds, so they survive a
re-transcode untouched; `cameras[].video` and `cameras[].fps` do not. Without
this check a forgotten update would silently turn the same seconds into wrong
frame indices.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import cv2

from models.schemas import ClipSet, LabelledEvent, LabelledIncident, SceneConfig


class AnnotationSource(ABC):
    @abstractmethod
    def load_scene(self) -> SceneConfig:
        """Cameras, video paths, fps, poses and zones. Safe for agents."""

    @abstractmethod
    def load_labels(self) -> tuple[list[LabelledEvent], list[LabelledIncident]]:
        """Ground truth. Evaluation only."""


class AnnotationVideoMismatch(ValueError):
    """A clip set's cameras[].video / cameras[].fps disagrees with the video file on disk."""


FPS_ABS_TOL = 1e-3  # frames per second; container fps is a rational, e.g. 10/1


def resolve_video_path(video: str, data_root: Path) -> Path:
    """Absolute path of a `cameras[].video` entry.

    Entries are written `data/proc/...`; the leading `data/` segment stands for
    `data_root` (the dataset may live outside the repo, D-017). Any other relative
    path is taken relative to `data_root`. Absolute paths and `..` are rejected.
    """
    raw = video.replace("\\", "/")
    p = PurePosixPath(raw)
    if p.is_absolute() or (len(raw) > 1 and raw[1] == ":") or ".." in p.parts:
        raise AnnotationVideoMismatch(f"video path must be relative to the data root and stay inside it: {video!r}")
    parts = p.parts[1:] if p.parts and p.parts[0] == "data" else p.parts
    return data_root.joinpath(*parts)


def probe_video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise AnnotationVideoMismatch(f"cannot open video {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if fps <= 0:
        raise AnnotationVideoMismatch(f"cannot read fps from {path}")
    return fps


def check_video_fps(
    clip_set: SceneConfig, data_root: Path, probe: Callable[[Path], float] = probe_video_fps,
) -> None:
    """Assert every camera's declared fps equals the real fps of the video it points at."""
    for cam in clip_set.cameras:
        path = resolve_video_path(cam.video, data_root)
        if not path.is_file():
            raise AnnotationVideoMismatch(f"{cam.camera_id}: video {cam.video!r} not found at {path}")
        actual = probe(path)
        if not math.isclose(cam.fps, actual, rel_tol=0.0, abs_tol=FPS_ABS_TOL):
            raise AnnotationVideoMismatch(
                f"{cam.camera_id}: cameras[].fps is {cam.fps:g} but {cam.video!r} is {actual:g} fps. "
                f"After a re-transcode update cameras[].video and cameras[].fps; event times (seconds) need no change."
            )


class FileAnnotationSource(AnnotationSource):
    """Reads a labelled clip-set JSON (data/annotations/schema.json).

    `verify_videos=True` (the default) runs `check_video_fps` once, on first load.
    Turn it off only in tests that have no media.
    """

    def __init__(
        self, clip_set_path: Path, data_root: Path, *, verify_videos: bool = True,
        fps_probe: Callable[[Path], float] = probe_video_fps,
    ):
        self.clip_set_path = Path(clip_set_path)
        self.data_root = Path(data_root)
        self.verify_videos = verify_videos
        self._fps_probe = fps_probe
        self._clip_set: ClipSet | None = None

    def _load(self) -> ClipSet:
        if self._clip_set is None:
            doc = json.loads(self.clip_set_path.read_text(encoding="utf-8"))
            clip_set = ClipSet.model_validate(doc)
            if self.verify_videos:
                check_video_fps(clip_set, self.data_root, self._fps_probe)
            self._clip_set = clip_set
        return self._clip_set

    def load_scene(self) -> SceneConfig:
        return self._load().scene()

    def load_labels(self) -> tuple[list[LabelledEvent], list[LabelledIncident]]:
        cs = self._load()
        return list(cs.events), list(cs.incidents)
