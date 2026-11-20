"""Multi-camera video ingestion with one shared playback clock.

One asyncio task per camera. Each task decodes through OpenCV on a
dedicated decode thread pool (cv2 reads block, so they never run on the
event loop). Frames carry timestamp = clock.to_scene_unix(n, fps) =
t0_unix + n / fps. `VideoManager.batches()` yields FrameBatch objects,
each holding the SAME frame index n for every camera, so the cameras
advance together.

Stepped mode (SteppedClock): each camera hands over through a size-1
queue, so a reader decodes at most one frame ahead and then waits.
Nothing is dropped and every batch n contains frame n of all cameras.

Realtime mode (RealtimeClock): readers release frame n when the clock
reaches its timestamp, into a small per-camera ring. The batcher emits
the newest frame index present on all cameras. Frames the consumer was
too slow to take are dropped and counted (decoded - emitted).

VideoSource is an interface; MEVA or live cameras plug in here without
touching any agent.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from infrastructure.clock import PlaybackClock
from models.messages import CameraId, UnixTime


class DecodedFrame(BaseModel):
    """Pixels plus metadata, handed from ingestion to Perception in-process.

    Not an inter-agent message: VideoManager is infrastructure and the
    payload is a numpy array. Still typed and validated.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    camera_id: CameraId
    frame_index: int = Field(ge=0)
    timestamp_unix: UnixTime  # scene time = t0_unix + frame_index / fps
    decode_start_wall_unix: UnixTime
    ingest_wall_unix: UnixTime  # wall time decode finished
    available_wall_unix: UnixTime  # wall time the frame was released to the pipeline:
    # stepped = ingest_wall_unix; realtime = when the playback clock reached its timestamp
    # perf_counter() at the same three points. Durations use these, never the wall fields (CLAUDE.md).
    decode_start_perf: float
    ingest_perf: float
    available_perf: float  # latency origin
    source_uri: str = Field(min_length=1)
    image: np.ndarray  # HxWx3 uint8 BGR

    @model_validator(mode="after")
    def _image(self) -> DecodedFrame:
        img = self.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError(f"image must be HxWx3 uint8, got shape={img.shape} dtype={img.dtype}")
        if self.ingest_wall_unix < self.decode_start_wall_unix:
            raise ValueError("ingest_wall_unix must be >= decode_start_wall_unix")
        if self.available_wall_unix < self.ingest_wall_unix:
            raise ValueError("available_wall_unix must be >= ingest_wall_unix")
        if not self.decode_start_perf <= self.ingest_perf <= self.available_perf:
            raise ValueError("perf stamps must satisfy decode_start_perf <= ingest_perf <= available_perf")
        return self

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class FrameBatch(BaseModel):
    """Frame n of every camera, sorted by camera_id."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    frame_index: int = Field(ge=0)
    timestamp_unix: UnixTime
    frames: tuple[DecodedFrame, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _aligned(self) -> FrameBatch:
        ids = [f.camera_id for f in self.frames]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise ValueError("frames must be unique per camera and sorted by camera_id")
        for f in self.frames:
            if f.frame_index != self.frame_index or f.timestamp_unix != self.timestamp_unix:
                raise ValueError("all frames in a batch share frame_index and timestamp")
        return self


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------


class VideoSource(ABC):
    """One camera. read_next serves the fast loop; read_at serves evidence
    extraction on the slow loop and must use a separate decoder handle."""

    camera_id: str
    uri: str

    @property
    @abstractmethod
    def fps(self) -> float: ...

    @property
    @abstractmethod
    def frame_count(self) -> int | None:
        """None for unbounded (live) sources."""

    @abstractmethod
    def read_next(self) -> tuple[int, np.ndarray] | None:
        """Blocking. (frame_index, BGR image) or None at end of stream."""

    @abstractmethod
    def read_at(self, frame_index: int) -> np.ndarray: ...

    @abstractmethod
    def close(self) -> None: ...


class VideoSourceError(RuntimeError):
    pass


class OpenCVVideoSource(VideoSource):
    def __init__(self, camera_id: str, path: Path, *, uri: str | None = None,
                 expected_size: tuple[int, int] | None = None):
        self.camera_id = camera_id
        self.path = Path(path)
        self.uri = uri or self.path.as_posix()
        self.expected_size = expected_size
        if not self.path.is_file():
            raise VideoSourceError(f"{camera_id}: video not found: {self.path}")
        self._cap = self._open()
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._count = n if n > 0 else None
        if self._fps <= 0:
            raise VideoSourceError(f"{camera_id}: cannot read fps from {self.path}")
        self._next = 0
        self._seek_cap: cv2.VideoCapture | None = None

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise VideoSourceError(f"{self.camera_id}: OpenCV cannot open {self.path}")
        return cap

    def _check(self, img: np.ndarray) -> np.ndarray:
        if self.expected_size is not None and (img.shape[1], img.shape[0]) != self.expected_size:
            raise VideoSourceError(
                f"{self.camera_id}: frame is {img.shape[1]}x{img.shape[0]}, expected "
                f"{self.expected_size[0]}x{self.expected_size[1]}. Run data/scripts/transcode.py"
            )
        return img

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int | None:
        return self._count

    def read_next(self) -> tuple[int, np.ndarray] | None:
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        idx = self._next
        self._next += 1
        return idx, self._check(img)

    def read_at(self, frame_index: int) -> np.ndarray:
        if frame_index < 0 or (self._count is not None and frame_index >= self._count):
            raise IndexError(f"{self.camera_id}: frame {frame_index} out of range")
        if self._seek_cap is None:
            self._seek_cap = self._open()
        self._seek_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, img = self._seek_cap.read()
        if not ok or img is None:
            raise VideoSourceError(f"{self.camera_id}: cannot read frame {frame_index}")
        return self._check(img)

    def close(self) -> None:
        self._cap.release()
        if self._seek_cap is not None:
            self._seek_cap.release()


# --------------------------------------------------------------------------
# Manager
# --------------------------------------------------------------------------


@dataclass
class CameraIngestStats:
    decoded: int = 0
    decode_s: float = 0.0  # summed time inside read_next, measured in the decode thread
    emitted: int = 0

    @property
    def dropped(self) -> int:
        return self.decoded - self.emitted

    @property
    def decode_fps(self) -> float | None:
        return self.decoded / self.decode_s if self.decoded and self.decode_s > 0 else None


class SyncError(RuntimeError):
    pass


_END = object()


class _ReaderFailed:
    def __init__(self, exc: BaseException):
        self.exc = exc


class VideoManager:
    def __init__(self, sources: Sequence[VideoSource], clock: PlaybackClock, *,
                 max_frames: int | None = None, realtime_ring: int = 4):
        if not sources:
            raise ValueError("at least one source")
        ids = [s.camera_id for s in sources]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate camera ids")
        fps = {round(s.fps, 6) for s in sources}
        if len(fps) != 1:
            raise SyncError(f"cameras must share one frame rate to advance together, got {sorted(fps)}")
        self.sources = sorted(sources, key=lambda s: s.camera_id)
        self.fps = sources[0].fps
        self.clock = clock
        self.max_frames = max_frames
        self._ring_len = realtime_ring
        self._stats = {s.camera_id: CameraIngestStats() for s in self.sources}
        self._pool = ThreadPoolExecutor(max_workers=len(self.sources), thread_name_prefix="decode")
        self._tasks: list[asyncio.Task] = []
        self.truncated: list[str] = []  # cameras that still had frames when another ended

    @property
    def camera_ids(self) -> list[str]:
        return [s.camera_id for s in self.sources]

    def stats(self) -> dict[str, CameraIngestStats]:
        return self._stats

    # -- decoding ------------------------------------------------------------

    def _decode_one(self, src: VideoSource) -> DecodedFrame | None:
        """Runs in a decode thread. Times only the decoder call."""
        if self.max_frames is not None and self._stats[src.camera_id].decoded >= self.max_frames:
            return None
        start_wall, t = time.time(), time.perf_counter()
        got = src.read_next()
        dt = time.perf_counter() - t
        if got is None:
            return None
        idx, img = got
        st = self._stats[src.camera_id]
        st.decoded += 1
        st.decode_s += dt
        return DecodedFrame(camera_id=src.camera_id, frame_index=idx,
                            timestamp_unix=self.clock.to_scene_unix(idx, self.fps),
                            decode_start_wall_unix=start_wall, ingest_wall_unix=start_wall + dt,
                            available_wall_unix=start_wall + dt,
                            decode_start_perf=t, ingest_perf=t + dt, available_perf=t + dt,
                            source_uri=src.uri, image=img)

    async def _decode(self, src: VideoSource) -> DecodedFrame | None:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._decode_one, src)

    # -- stepped -------------------------------------------------------------

    async def _stepped_reader(self, src: VideoSource, q: asyncio.Queue) -> None:
        try:
            while (frame := await self._decode(src)) is not None:
                await q.put(frame)  # size-1 queue: waits for the consumer (stepped = no drops)
            await q.put(_END)
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # surfaced to the consumer, never swallowed
            await q.put(_ReaderFailed(e))

    async def _stepped(self) -> AsyncIterator[FrameBatch]:
        queues = {s.camera_id: asyncio.Queue(maxsize=1) for s in self.sources}
        self._tasks = [asyncio.create_task(self._stepped_reader(s, queues[s.camera_id]), name=f"read-{s.camera_id}")
                       for s in self.sources]
        while True:
            items = await asyncio.gather(*(queues[c].get() for c in self.camera_ids))
            for it in items:
                if isinstance(it, _ReaderFailed):
                    raise it.exc
            if any(it is _END for it in items):
                self.truncated = [c for c, it in zip(self.camera_ids, items) if it is not _END]
                return
            idx = {f.frame_index for f in items}
            if len(idx) != 1:
                raise SyncError(f"cameras out of step: frame indices {sorted(idx)}")
            n = items[0].frame_index
            ts = self.clock.to_scene_unix(n, self.fps)
            if ts > self.clock.now_scene_unix():
                self.clock.advance_to(ts)
            for f in items:
                self._stats[f.camera_id].emitted += 1
            yield FrameBatch(frame_index=n, timestamp_unix=ts, frames=tuple(items))

    # -- realtime ------------------------------------------------------------

    async def _realtime_reader(self, src: VideoSource, ring: deque, wake: asyncio.Event,
                               done: dict[str, object]) -> None:
        try:
            while (frame := await self._decode(src)) is not None:
                await self.clock.wait_until(frame.timestamp_unix)
                frame = frame.model_copy(update={"available_wall_unix": max(time.time(), frame.ingest_wall_unix),
                                                 "available_perf": max(time.perf_counter(), frame.ingest_perf)})
                ring.append(frame)  # maxlen ring: oldest unconsumed frame falls off (counted as dropped)
                wake.set()
            done[src.camera_id] = _END
        except asyncio.CancelledError:
            raise
        except BaseException as e:
            done[src.camera_id] = _ReaderFailed(e)
        wake.set()

    async def _realtime(self) -> AsyncIterator[FrameBatch]:
        start = getattr(self.clock, "start", None)
        if callable(start):
            start()
        rings = {c: deque(maxlen=self._ring_len) for c in self.camera_ids}
        wake = asyncio.Event()
        done: dict[str, object] = {}
        self._tasks = [asyncio.create_task(self._realtime_reader(s, rings[s.camera_id], wake, done),
                                           name=f"read-{s.camera_id}") for s in self.sources]
        last = -1
        while True:
            await wake.wait()
            wake.clear()
            for v in done.values():
                if isinstance(v, _ReaderFailed):
                    raise v.exc
            common = set.intersection(*({f.frame_index for f in rings[c]} for c in self.camera_ids))
            common = {i for i in common if i > last}
            if common:
                n = max(common)
                frames = []
                for c in self.camera_ids:
                    frames.append(next(f for f in rings[c] if f.frame_index == n))
                    while rings[c] and rings[c][0].frame_index <= n:
                        rings[c].popleft()
                    self._stats[c].emitted += 1
                last = n
                yield FrameBatch(frame_index=n, timestamp_unix=frames[0].timestamp_unix, frames=tuple(frames))
                wake.set()  # re-check: more may be ready
            elif len(done) == len(self.camera_ids) or any(
                done.get(c) is _END and not rings[c] for c in self.camera_ids
            ):
                self.truncated = [c for c in self.camera_ids if done.get(c) is not _END]
                return

    # -- public --------------------------------------------------------------

    def batches(self) -> AsyncIterator[FrameBatch]:
        return self._realtime() if self.clock.is_realtime else self._stepped()

    async def aclose(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._pool.shutdown(wait=True, cancel_futures=True)
        for s in self.sources:
            s.close()

    async def __aenter__(self) -> VideoManager:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
