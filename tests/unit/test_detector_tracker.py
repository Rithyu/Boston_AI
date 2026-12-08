"""Detector conversion, YOLO wrapper and the per-camera ByteTrack adapter."""

from __future__ import annotations

import numpy as np
import pytest

from config import Settings
from models.messages import BoundingBox
from services.detector import RawDetection, YoloDetector, boxes_to_detections
from services.tracker import ByteTrackTracker


def det(x, y=40, w=16, h=30, conf=0.9, cls=0, label="person"):
    return RawDetection(bbox=BoundingBox(x1=x, y1=y, x2=x + w, y2=y + h), label=label, class_id=cls, confidence=conf)


# ---------------------------------------------------------------- detector


def test_boxes_are_clipped_and_degenerate_dropped():
    xyxy = np.array([[-5, -5, 20, 20], [150, 10, 400, 50], [200, 10, 300, 50], [5, 5, 5, 9]], np.float32)
    out = boxes_to_detections(xyxy, np.array([0.9, 0.8, 0.7, 0.6]), np.array([0, 2, 0, 0]),
                              {0: "person", 2: "car"}, width=160, height=120)
    assert len(out) == 2
    assert (out[0].bbox.x1, out[0].bbox.y1) == (0, 0)
    assert out[1].bbox.x2 == 160 and out[1].label == "car"


def test_missing_weights_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights not found"):
        YoloDetector(tmp_path / "nope.pt")


_weights = Settings().weights_path


@pytest.mark.skipif(not _weights.exists(), reason=f"YOLO weights not at {_weights}")
def test_real_yolo_on_synthetic_frames():
    d = YoloDetector(_weights, imgsz=320)
    out = d.detect_batch([np.zeros((120, 160, 3), np.uint8)] * 4)
    assert len(out) == 4 and all(o == [] for o in out)
    assert d.last_batch_s is not None and d.last_batch_s > 0
    assert "person" in d.labels


# ---------------------------------------------------------------- tracker


def test_moving_object_keeps_its_id():
    t = ByteTrackTracker("Camera_0000", image_size=(160, 120))
    ids = []
    for f in range(8):
        tracks = t.update([det(10 + 3 * f)], f)
        assert len(tracks) == 1
        ids.append(tracks[0].local_id)
    assert len(set(ids)) == 1
    assert tracks[0].hits == 8


def test_two_objects_get_distinct_ids():
    t = ByteTrackTracker("Camera_0000", image_size=(160, 120))
    for f in range(4):
        tracks = t.update([det(10 + 2 * f), det(110 - 2 * f, y=70)], f)
    assert len({tr.local_id for tr in tracks}) == 2


def test_cameras_have_independent_id_spaces():
    a, b = ByteTrackTracker("Camera_0000"), ByteTrackTracker("Camera_0001")
    for f in range(3):
        ta = a.update([det(10 + f)], f)
        tb = b.update([det(10 + f), det(80 + f)], f)
    assert {x.local_id for x in ta} == {1}
    assert {x.local_id for x in tb} == {1, 2}


def test_frame_gap_keeps_identity():
    t = ByteTrackTracker("Camera_0000", image_size=(160, 120))
    for f in range(5):
        first = t.update([det(10 + 3 * f)], f)[0].local_id
    after = t.update([det(10 + 3 * 8)], 8)  # frames 5-7 dropped; object kept moving
    assert after and after[0].local_id == first


def test_frame_index_must_increase():
    t = ByteTrackTracker("Camera_0000")
    t.update([], 3)
    with pytest.raises(ValueError, match="must increase"):
        t.update([], 3)


def test_empty_frames_and_reset():
    t = ByteTrackTracker("Camera_0000")
    assert t.update([], 0) == []
    t.update([det(10)], 1)
    t.reset()
    assert t.update([], 0) == []


def test_non_bytetrack_config_rejected():
    with pytest.raises(ValueError, match="ByteTrack only"):
        ByteTrackTracker("Camera_0000", config="botsort.yaml")


def test_track_boxes_clipped_to_image():
    t = ByteTrackTracker("Camera_0000", image_size=(160, 120))
    for f in range(6):  # moving right, out of frame
        tracks = t.update([det(min(140, 120 + 5 * f), w=20)], f)
    for tr in tracks:
        assert tr.bbox.x2 <= 160


# ---------------------------------------------------------------- class-aware association and id safety (D-035)

def _cfg(tmp_path, class_aware):
    p = tmp_path / f"bt_{class_aware}.yaml"
    p.write_text("tracker_type: bytetrack\ntrack_high_thresh: 0.25\ntrack_low_thresh: 0.1\nnew_track_thresh: 0.25\n"
                 f"track_buffer: 30\nmatch_thresh: 0.9\nfuse_score: True\nclass_aware: {class_aware}\n",
                 encoding="utf-8")
    return str(p)


def _person_then_box_in_her_place(t):
    """A person stands still, leaves, and a box is detected where she stood (wh026 Camera_0001 at ~39-42 s)."""
    for f in range(6):
        person = t.update([det(50)], f)
    for f in range(6, 9):
        t.update([], f)
    box = t.update([det(50, cls=28, label="suitcase")], 9)
    return person[0].local_id, box[0].local_id


def test_without_class_awareness_a_box_revives_the_person_track(tmp_path):
    """Documents the failure mode the class_aware option exists for."""
    pid, bid = _person_then_box_in_her_place(ByteTrackTracker("Camera_0001", config=_cfg(tmp_path, False),
                                                              image_size=(160, 120)))
    assert pid == bid


def test_class_aware_keeps_classes_in_separate_tracks(tmp_path):
    t = ByteTrackTracker("Camera_0001", config=_cfg(tmp_path, True), image_size=(160, 120))
    pid, bid = _person_then_box_in_her_place(t)
    assert pid != bid
    assert t.class_aware


def test_ids_are_never_reissued_while_another_tracker_is_constructed(tmp_path):
    """Ultralytics resets a shared id counter on every BYTETracker construction."""
    a = ByteTrackTracker("Camera_0000", config=_cfg(tmp_path, True), image_size=(160, 120))
    for f in range(3):
        a.update([det(10 + f), det(100 - f, y=70)], f)
    ByteTrackTracker("Camera_0001", config=_cfg(tmp_path, True))  # would reset the shared counter
    seen = []
    for f in range(3, 8):
        tracks = a.update([det(10 + f), det(100 - f, y=70), det(60, y=5, cls=28, label="suitcase")], f)
        ids = [x.local_id for x in tracks]
        assert len(ids) == len(set(ids)), f"duplicate ids in one frame: {ids}"
        seen = ids
    assert len(set(seen)) == 3


def test_unavailable_device_fails_loudly_never_falls_back(monkeypatch):
    import torch

    from services.detector import DeviceUnavailable, check_device

    check_device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailable):
        check_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailable):
        check_device("mps")
    with pytest.raises(DeviceUnavailable):
        check_device("gpu")
