"""VideoEvidenceStore on the real 5 fps working set: the frames it returns are the frames asked for."""

from __future__ import annotations

import asyncio

import cv2
import numpy as np
import pytest

from config import Settings
from infrastructure.evidence_store import VideoEvidenceStore
from models.events import EvidenceKind
from models.messages import EvidenceRef

S = Settings()
URI = "proc/wh026_60s_5fps/Camera_0003.mp4"
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not (S.data_root / URI).exists(), reason="5 fps working set not present")]


def ref(i: int) -> EvidenceRef:
    t = S.t0_unix + i / 5
    return EvidenceRef(kind=EvidenceKind.FRAME, camera_id="Camera_0003", uri=URI, frame_index=i,
                       t_start_unix=t, t_end_unix=t)


def seek_one(i: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(S.data_root / URI))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    cap.release()
    assert ok
    return img


def test_batched_reads_return_the_same_frames_as_individual_seeks():
    store = VideoEvidenceStore(S.data_root)
    idx = [47, 3, 49, 120, 121, 299, 60]  # unsorted, close and far apart, last frame
    try:
        jpegs = asyncio.run(store.load_jpegs([ref(i) for i in idx], max_side_px=4096))
    finally:
        store.close()
    for i, data in zip(idx, jpegs, strict=True):
        got = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        want = seek_one(i)
        assert got.shape == want.shape
        assert float(np.abs(got.astype(int) - want.astype(int)).mean()) < 3.0, i  # JPEG noise only
        if i > 0:  # and it is not the neighbouring frame
            prev = seek_one(i - 1)
            assert np.abs(got.astype(int) - want.astype(int)).mean() < np.abs(got.astype(int) - prev.astype(int)).mean() \
                or np.array_equal(want, prev), i


def test_downscale_and_range_checks():
    store = VideoEvidenceStore(S.data_root)
    try:
        data = asyncio.run(store.load_jpegs([ref(10)], max_side_px=512))[0]
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert max(img.shape[:2]) == 512
        assert store.exists(ref(299)) and not store.exists(ref(300))
    finally:
        store.close()
