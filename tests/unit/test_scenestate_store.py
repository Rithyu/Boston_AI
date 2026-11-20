"""Recording SceneStates round-trips, and tracker replay reproduces the live tracks exactly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agents.perception_agent import YoloPerceptionAgent
from infrastructure.scenestate_store import SceneStateRecorder, read_meta, read_run, replay_tracking
from infrastructure.video_manager import DecodedFrame
from models.messages import BoundingBox
from services.detector import Detector, RawDetection
from services.tracker import ByteTrackTracker

T0 = 1_767_225_600.0
FPS = 5.0
CAMS = ["Camera_0000", "Camera_0001"]


class ScriptedDetector(Detector):
    """Two people walking in opposite directions; one vanishes for frames 8-11."""

    labels = ("person",)

    def __init__(self) -> None:
        self.n = 0

    def detect_batch(self, images):
        out = []
        for cam_i, _ in enumerate(images):
            i = self.n
            dets = [RawDetection(bbox=BoundingBox(x1=100 + 10 * i, y1=300, x2=160 + 10 * i, y2=460),
                                 label="person", class_id=0, confidence=0.9)]
            if not 8 <= i <= 11:
                x = 900 - 12 * i - 40 * cam_i
                dets.append(RawDetection(bbox=BoundingBox(x1=x, y1=280, x2=x + 60, y2=450),
                                         label="person", class_id=0, confidence=0.8))
            out.append(dets)
        self.n += 1
        return out

    def warmup(self):
        return None


def _tracker(cam: str) -> ByteTrackTracker:
    return ByteTrackTracker(cam, config="bytetrack.yaml", image_size=(1280, 720), labels={0: "person"})


def _live_run(tmp_path: Path, n: int = 20) -> Path:
    agent = YoloPerceptionAgent(ScriptedDetector(), _tracker)
    rec = SceneStateRecorder(tmp_path / "run", CAMS, meta={"fps": FPS})
    img = np.zeros((720, 1280, 3), np.uint8)
    for i in range(n):
        ts = T0 + i / FPS
        frames = [DecodedFrame(camera_id=c, frame_index=i, timestamp_unix=ts, decode_start_wall_unix=ts,
                               ingest_wall_unix=ts, available_wall_unix=ts, decode_start_perf=0.0, ingest_perf=0.0,
                               available_perf=0.0, source_uri=f"proc/x/{c}.mp4", image=img)
                  for c in CAMS]
        rec(None, agent.process_batch(frames))  # type: ignore[arg-type]
    rec.close()
    return rec.run_dir


def _tracks(states):
    return [[(t.track_id, t.bbox, t.first_seen_unix, t.hits) for t in s.tracks] for s in states]


def test_round_trip_preserves_every_state(tmp_path):
    run = _live_run(tmp_path)
    assert read_meta(run) == {"fps": FPS}
    states = read_run(run)
    assert sorted(states) == CAMS and all(len(v) == 20 for v in states.values())
    assert [s.frame.frame_index for s in states["Camera_0000"]] == list(range(20))
    assert all(len(s.frame.detections) in (1, 2) for s in states["Camera_0001"])


def test_replay_with_the_same_tracker_reproduces_live_tracks(tmp_path):
    recorded = read_run(_live_run(tmp_path))
    replayed = replay_tracking(recorded, _tracker)
    for c in CAMS:
        assert _tracks(replayed[c]) == _tracks(recorded[c])


def test_replay_with_a_different_buffer_changes_only_tracking(tmp_path):
    recorded = read_run(_live_run(tmp_path))
    cfg = tmp_path / "short_buffer.yaml"
    cfg.write_text("tracker_type: bytetrack\ntrack_high_thresh: 0.25\ntrack_low_thresh: 0.1\nnew_track_thresh: 0.25\n"
                   "track_buffer: 1\nmatch_thresh: 0.8\nfuse_score: True\n", encoding="utf-8")
    replayed = replay_tracking(recorded, lambda c: ByteTrackTracker(c, config=str(cfg), labels={0: "person"}))
    ids = lambda run: {t.track_id for s in run["Camera_0000"] for t in s.tracks}  # noqa: E731
    assert len(ids(replayed)) > len(ids(recorded)), "a 1-frame buffer should split the occluded walker"
    content = lambda s: [(d.bbox, d.label, d.class_id, d.confidence) for d in s.frame.detections]  # noqa: E731
    for a, b in zip(replayed["Camera_0000"], recorded["Camera_0000"]):
        assert content(a) == content(b)  # same detector output; only message ids and emit times are new


def test_recorder_refuses_to_overwrite_a_run(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        SceneStateRecorder(tmp_path / "run", CAMS, meta={})


def test_reader_rejects_out_of_order_frames(tmp_path):
    run = _live_run(tmp_path, n=3)
    p = run / "Camera_0000.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join([lines[1], lines[0], lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_run(run)
    json.loads(lines[0])  # lines are plain JSON
