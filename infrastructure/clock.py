"""One shared playback clock for all cameras, derived from t0_unix.

    timestamp_unix(frame n) = t0_unix + n / fps         (to_scene_unix)

This is the only frame-to-time conversion in the system, so frame n of
every camera carries an identical timestamp.

SteppedClock   time moves only when the consumer finishes a batch. No
               drops; deterministic. Used for evaluation and benchmarks.
RealtimeClock  scene time follows wall time x speed from start(). Frames
               are released when due; a slow consumer causes drops.

Wall time appears only in emitted_at_unix / ingest_wall_unix (latency).
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod


class PlaybackClock(ABC):
    def __init__(self, t0_unix: float):
        self.t0_unix = float(t0_unix)

    @abstractmethod
    def now_scene_unix(self) -> float:
        """Current scene time. Monotonic non-decreasing."""

    @abstractmethod
    async def wait_until(self, scene_unix: float) -> None:
        """Return once scene time >= scene_unix."""

    @abstractmethod
    def advance_to(self, scene_unix: float) -> None:
        """Stepped mode: move the clock forward. Realtime mode raises."""

    @property
    @abstractmethod
    def is_realtime(self) -> bool: ...

    def media_seconds(self, scene_unix: float) -> float:
        return scene_unix - self.t0_unix

    def to_scene_unix(self, frame_index: int, fps: float) -> float:
        if frame_index < 0 or fps <= 0:
            raise ValueError("frame_index must be >= 0 and fps > 0")
        return self.t0_unix + frame_index / fps


class SteppedClock(PlaybackClock):
    def __init__(self, t0_unix: float):
        super().__init__(t0_unix)
        self._now = self.t0_unix
        self._changed: asyncio.Event | None = None

    def now_scene_unix(self) -> float:
        return self._now

    def advance_to(self, scene_unix: float) -> None:
        if scene_unix < self._now:
            raise ValueError("clock cannot move backwards")
        self._now = scene_unix
        if self._changed is not None:
            self._changed.set()

    async def wait_until(self, scene_unix: float) -> None:
        while self._now < scene_unix:
            if self._changed is None:
                self._changed = asyncio.Event()
            self._changed.clear()
            await self._changed.wait()

    @property
    def is_realtime(self) -> bool:
        return False


class RealtimeClock(PlaybackClock):
    def __init__(self, t0_unix: float, speed: float = 1.0):
        super().__init__(t0_unix)
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.speed = speed
        self._start_mono: float | None = None

    def start(self) -> None:
        if self._start_mono is None:
            self._start_mono = time.perf_counter()

    def now_scene_unix(self) -> float:
        if self._start_mono is None:
            return self.t0_unix
        return self.t0_unix + (time.perf_counter() - self._start_mono) * self.speed

    async def wait_until(self, scene_unix: float) -> None:
        self.start()
        # asyncio schedules timers on time.monotonic(), which on Windows is GetTickCount64 with ~15.6 ms
        # resolution, so one sleep can wake up to a tick early against perf_counter. Re-check and sleep the
        # remainder, so a frame is never released before its scene time.
        while (delay := (scene_unix - self.now_scene_unix()) / self.speed) > 0:
            await asyncio.sleep(delay)

    def advance_to(self, scene_unix: float) -> None:
        raise RuntimeError("RealtimeClock follows wall time; it cannot be advanced")

    @property
    def is_realtime(self) -> bool:
        return True
