"""FileAnnotationSource refuses a clip set whose cameras[].fps / video disagree with the real file."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from config import Settings
from infrastructure.annotations import (
    AnnotationVideoMismatch,
    FileAnnotationSource,
    probe_video_fps,
    resolve_video_path,
)
from tests.synthetic import square_frame, write_mp4

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "tests/fixtures/example_clip_set.json").read_text(encoding="utf-8"))
CAMS = ["Camera_0000", "Camera_0001"]


def _clip_set(tmp_path: Path, *, declared_fps: float, video_dir: str = "proc/set10") -> Path:
    doc = copy.deepcopy(FIXTURE)
    for cam in doc["cameras"]:
        cam["fps"] = declared_fps
        cam["video"] = f"data/{video_dir}/{cam['camera_id']}.mp4"
    path = tmp_path / "clip_set.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _videos(data_root: Path, *, fps: float, subdir: str = "proc/set10") -> None:
    for c in CAMS:
        write_mp4(data_root / subdir / f"{c}.mp4", [square_frame(i) for i in range(12)], fps=fps)


def test_matching_fps_loads_scene_and_labels(tmp_path):
    data_root = tmp_path / "data"
    _videos(data_root, fps=10)
    src = FileAnnotationSource(_clip_set(tmp_path, declared_fps=10.0), data_root)
    assert [c.camera_id for c in src.load_scene().cameras] == CAMS
    events, incidents = src.load_labels()
    assert len(events) == 3 and len(incidents) == 1


def test_forgotten_update_after_retranscode_is_refused(tmp_path):
    """Labels still say 10 fps; the video was re-transcoded to 5 fps."""
    data_root = tmp_path / "data"
    _videos(data_root, fps=5, subdir="proc/set10")
    src = FileAnnotationSource(_clip_set(tmp_path, declared_fps=10.0), data_root)
    with pytest.raises(AnnotationVideoMismatch, match=r"Camera_0000.*fps is 10 .*5 fps.*event times"):
        src.load_scene()
    with pytest.raises(AnnotationVideoMismatch):
        src.load_labels()  # labels are checked too, not only the scene


def test_updating_video_and_fps_together_is_accepted(tmp_path):
    data_root = tmp_path / "data"
    _videos(data_root, fps=5, subdir="proc/set5")
    src = FileAnnotationSource(_clip_set(tmp_path, declared_fps=5.0, video_dir="proc/set5"), data_root)
    assert src.load_scene().cameras[0].fps == 5.0


def test_missing_video_is_refused(tmp_path):
    data_root = tmp_path / "data"
    write_mp4(data_root / "proc/set10/Camera_0000.mp4", [square_frame(i) for i in range(5)], fps=10)  # 0001 absent
    with pytest.raises(AnnotationVideoMismatch, match="Camera_0001.*not found"):
        FileAnnotationSource(_clip_set(tmp_path, declared_fps=10.0), data_root).load_scene()


def test_verification_can_be_switched_off_for_media_free_tests(tmp_path):
    src = FileAnnotationSource(_clip_set(tmp_path, declared_fps=10.0), tmp_path / "data", verify_videos=False)
    assert len(src.load_scene().cameras) == 2


def test_fps_probe_is_injectable_and_checked_once(tmp_path):
    data_root = tmp_path / "data"
    _videos(data_root, fps=10)
    calls: list[Path] = []
    src = FileAnnotationSource(
        _clip_set(tmp_path, declared_fps=10.0), data_root, fps_probe=lambda p: (calls.append(p), 10.0)[1]
    )
    src.load_scene(); src.load_labels()
    assert len(calls) == 2  # one per camera, not repeated on the second load


@pytest.mark.parametrize("bad", ["../secret.mp4", "/abs/x.mp4", "C:/x.mp4", "data/../../x.mp4"])
def test_video_paths_cannot_escape_the_data_root(bad, tmp_path):
    with pytest.raises(AnnotationVideoMismatch, match="relative to the data root"):
        resolve_video_path(bad, tmp_path)


def test_leading_data_segment_maps_to_data_root(tmp_path):
    assert resolve_video_path("data/proc/a/b.mp4", tmp_path) == tmp_path / "proc" / "a" / "b.mp4"
    assert resolve_video_path("proc/a/b.mp4", tmp_path) == tmp_path / "proc" / "a" / "b.mp4"


_real = Settings()


@pytest.mark.needs_data
@pytest.mark.skipif(not _real.clip_set_path.exists() or not _real.data_path("proc/wh026_60s_5fps").exists(),
                    reason="real wh026.json or working set not present")
def test_real_wh026_matches_real_working_set():
    src = FileAnnotationSource(_real.clip_set_path, _real.data_root)
    scene = src.load_scene()  # raises if any camera's fps/video disagrees with the file
    assert {probe_video_fps(resolve_video_path(c.video, _real.data_root)) for c in scene.cameras} == {5.0}
