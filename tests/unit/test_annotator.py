from __future__ import annotations

import json
import queue
import shutil
import subprocess

import numpy as np
import pytest

from models.events import AgentName, EvidenceKind, TrackState
from models.messages import BoundingBox, EvidenceRef, FrameObservation, ObjectTrack, SceneState
from services.annotator import AnnotatedVideoSink, FfmpegVideoWriter, draw_scene_state
from tests.synthetic import T0

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def state(cam="Camera_0000", idx=0):
    ts = T0 + idx / 10
    ev = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri="x.mp4", frame_index=idx, t_start_unix=ts, t_end_unix=ts)
    obs = FrameObservation(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, frame_index=idx,
                           width=160, height=120, ingest_wall_unix=T0 + 100, evidence=ev)
    tr = ObjectTrack(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, track_id=f"{cam}:7",
                     label="person", bbox=BoundingBox(x1=40, y1=40, x2=90, y2=100), confidence=0.8,
                     state=TrackState.ACTIVE, first_seen_unix=T0, hits=1)
    return SceneState(camera_id=cam, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, frame=obs, tracks=[tr])


def frames_in(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_frames,codec_name", "-of", "json", str(path)], capture_output=True, text=True,
                         check=True)
    s = json.loads(out.stdout)["streams"][0]
    return int(s["nb_read_frames"]), s["codec_name"]


def test_draw_marks_the_box_and_leaves_input_untouched():
    img = np.zeros((120, 160, 3), np.uint8)
    out = draw_scene_state(img, state())
    assert img.sum() == 0
    assert out[40:100, 40].any() and out[70, 65].sum() == 0  # box edge drawn, interior left alone


@needs_ffmpeg
def test_writer_produces_h264_with_all_frames(tmp_path):
    w = FfmpegVideoWriter(tmp_path / "a.mp4", (160, 120), 10)
    for i in range(12):
        w.write(np.full((120, 160, 3), i * 10, np.uint8))
    w.close()
    assert frames_in(tmp_path / "a.mp4") == (12, "h264")
    with pytest.raises(ValueError):
        FfmpegVideoWriter(tmp_path / "b.mp4", (160, 120), 10).write(np.zeros((10, 10, 3), np.uint8))


@needs_ffmpeg
def test_sink_writes_one_file_per_camera(tmp_path):
    sink = AnnotatedVideoSink(tmp_path, fps=10)
    img = np.zeros((120, 160, 3), np.uint8)
    for i in range(5):
        sink.put([img, img], [state("Camera_0000", i), state("Camera_0001", i)])
    paths = sink.close()
    assert set(paths) == {"Camera_0000", "Camera_0001"}
    for p in paths.values():
        assert p.name.endswith("_annotated.mp4") and frames_in(p)[0] == 5


def test_offer_never_blocks_and_counts_drops(tmp_path):
    sink = AnnotatedVideoSink(tmp_path, fps=10, capacity=1)
    sink._q = queue.Queue(maxsize=1)
    sink._q.put_nowait("occupied")
    assert sink.offer([np.zeros((4, 4, 3), np.uint8)], [state()]) is False
    assert sink.dropped == 1
