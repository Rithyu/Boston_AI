"""VideoManager: per-camera tasks, shared clock, cameras advance together."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from infrastructure.clock import RealtimeClock, SteppedClock
from infrastructure.video_manager import (
    DecodedFrame,
    FrameBatch,
    OpenCVVideoSource,
    SyncError,
    VideoManager,
    VideoSourceError,
)
from tests.synthetic import T0, FakeSource, square_frame, write_mp4

CAMS = ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"]


async def collect(vm: VideoManager, consumer_delay: float = 0.0) -> list[FrameBatch]:
    out = []
    try:
        async for b in vm.batches():
            out.append(b)
            if consumer_delay:
                await asyncio.sleep(consumer_delay)
    finally:
        await vm.aclose()
    return out


def test_stepped_cameras_advance_together_with_shared_timestamps():
    # Different decode speeds per camera must not desynchronise them.
    sources = [FakeSource(c, 12, delay_s=d) for c, d in zip(CAMS, (0.0, 0.002, 0.005, 0.0))]
    clock = SteppedClock(T0)
    vm = VideoManager(list(reversed(sources)), clock)
    batches = asyncio.run(collect(vm))
    assert [b.frame_index for b in batches] == list(range(12))
    for b in batches:
        assert [f.camera_id for f in b.frames] == CAMS
        assert b.timestamp_unix == pytest.approx(T0 + b.frame_index / 10.0)
        for f in b.frames:
            assert f.frame_index == b.frame_index and f.timestamp_unix == b.timestamp_unix
            assert int(f.image[0, 0, 0]) == b.frame_index  # pixels really are frame n
    assert clock.now_scene_unix() == pytest.approx(T0 + 11 / 10.0)
    st = vm.stats()
    assert all(st[c].decoded == 12 and st[c].emitted == 12 and st[c].dropped == 0 for c in CAMS)
    assert all(st[c].decode_fps is not None for c in CAMS)
    assert all(s.closed for s in sources)


def test_stepped_max_frames():
    vm = VideoManager([FakeSource(c, 50) for c in CAMS], SteppedClock(T0), max_frames=5)
    assert len(asyncio.run(collect(vm))) == 5


def test_unequal_lengths_stop_at_shortest_and_report():
    vm = VideoManager([FakeSource("Camera_0000", 5), FakeSource("Camera_0001", 8)], SteppedClock(T0))
    batches = asyncio.run(collect(vm))
    assert len(batches) == 5 and vm.truncated == ["Camera_0001"]


def test_mismatched_fps_rejected():
    with pytest.raises(SyncError):
        VideoManager([FakeSource("Camera_0000", 5, fps=10), FakeSource("Camera_0001", 5, fps=30)], SteppedClock(T0))


def test_reader_failure_propagates():
    vm = VideoManager([FakeSource("Camera_0000", 5), FakeSource("Camera_0001", 5, fail_at=2)], SteppedClock(T0))
    with pytest.raises(OSError, match="synthetic decode failure"):
        asyncio.run(collect(vm))


def test_realtime_slow_consumer_drops_but_stays_synchronised():
    # 40 frames at 10 fps played at 20x speed = 0.2 s; the consumer takes 30 ms per batch, so it cannot keep up.
    sources = [FakeSource(c, 40) for c in CAMS]
    vm = VideoManager(sources, RealtimeClock(T0, speed=20.0), realtime_ring=2)
    batches = asyncio.run(collect(vm, consumer_delay=0.03))
    idx = [b.frame_index for b in batches]
    assert idx == sorted(set(idx)), "frame indices strictly increase"
    assert 0 < len(batches) < 40
    for b in batches:
        assert {f.frame_index for f in b.frames} == {b.frame_index}
        assert all(f.available_wall_unix >= f.ingest_wall_unix for f in b.frames)
    st = vm.stats()
    for c in CAMS:
        assert st[c].emitted == len(batches)
        assert st[c].decoded == st[c].emitted + st[c].dropped
    assert sum(st[c].dropped for c in CAMS) > 0


def test_realtime_fast_consumer_gets_every_frame():
    vm = VideoManager([FakeSource(c, 10) for c in CAMS[:2]], RealtimeClock(T0, speed=10.0))
    assert [b.frame_index for b in asyncio.run(collect(vm))] == list(range(10))


def test_decoded_frame_validation():
    img = np.zeros((4, 4, 3), np.uint8)
    kw = dict(camera_id="Camera_0000", frame_index=0, timestamp_unix=T0, decode_start_wall_unix=T0,
              ingest_wall_unix=T0 + 1, available_wall_unix=T0 + 1, decode_start_perf=1.0, ingest_perf=2.0,
              available_perf=2.0, source_uri="x", image=img)
    DecodedFrame(**kw)
    with pytest.raises(ValueError):
        DecodedFrame(**{**kw, "image": np.zeros((4, 4), np.uint8)})
    with pytest.raises(ValueError):
        DecodedFrame(**{**kw, "available_wall_unix": T0})
    with pytest.raises(ValueError):
        DecodedFrame(**{**kw, "available_perf": 1.5})  # released before decode finished


# ---------------------------------------------------------------- OpenCV source


@pytest.fixture()
def mp4(tmp_path):
    return write_mp4(tmp_path / "Camera_0000.mp4", [square_frame(i) for i in range(15)], fps=10)


def test_opencv_source_sequential_and_random_access(mp4):
    src = OpenCVVideoSource("Camera_0000", mp4, expected_size=(160, 120))
    assert src.fps == pytest.approx(10.0) and src.frame_count == 15
    frames = []
    while (got := src.read_next()) is not None:
        frames.append(got)
    assert [i for i, _ in frames] == list(range(15))
    # random access uses its own handle and returns the same pixels
    assert np.abs(src.read_at(7).astype(int) - frames[7][1].astype(int)).mean() < 2
    with pytest.raises(IndexError):
        src.read_at(15)
    src.close()


def test_opencv_source_rejects_wrong_size_and_missing_file(mp4, tmp_path):
    src = OpenCVVideoSource("Camera_0000", mp4, expected_size=(1280, 720))
    with pytest.raises(VideoSourceError, match="transcode"):
        src.read_next()
    src.close()
    with pytest.raises(VideoSourceError, match="not found"):
        OpenCVVideoSource("Camera_0000", tmp_path / "nope.mp4")


def test_video_manager_over_real_files(tmp_path):
    paths = [write_mp4(tmp_path / f"{c}.mp4", [square_frame(i) for i in range(8)], fps=10) for c in CAMS]
    vm = VideoManager([OpenCVVideoSource(c, p) for c, p in zip(CAMS, paths)], SteppedClock(T0))
    batches = asyncio.run(collect(vm))
    assert [b.frame_index for b in batches] == list(range(8))
