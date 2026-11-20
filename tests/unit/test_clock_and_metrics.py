from __future__ import annotations

import asyncio
import time

import pytest

from infrastructure.clock import RealtimeClock, SteppedClock
from infrastructure.metrics import Summary, fmt, percentile, rate
from tests.synthetic import T0


def test_to_scene_unix_is_t0_plus_n_over_fps():
    c = SteppedClock(T0)
    assert c.to_scene_unix(0, 10) == T0
    assert c.to_scene_unix(37, 10) == pytest.approx(T0 + 3.7)
    with pytest.raises(ValueError):
        c.to_scene_unix(-1, 10)


def test_stepped_clock_waits_for_advance():
    async def go():
        c = SteppedClock(T0)
        waiter = asyncio.create_task(c.wait_until(T0 + 1))
        await asyncio.sleep(0.01)
        assert not waiter.done()
        c.advance_to(T0 + 1)
        await asyncio.wait_for(waiter, 1)
        with pytest.raises(ValueError):
            c.advance_to(T0)

    asyncio.run(go())


def test_realtime_clock_follows_wall_time_scaled():
    async def go():
        c = RealtimeClock(T0, speed=10.0)
        t = time.perf_counter()
        await c.wait_until(T0 + 1.0)  # 1 s of scene time at 10x = 0.1 s wall
        el = time.perf_counter() - t
        assert 0.08 <= el < 0.5
        assert c.now_scene_unix() >= T0 + 1.0
        with pytest.raises(RuntimeError):
            c.advance_to(T0 + 5)

    asyncio.run(go())


def test_statistics_not_measured_is_none():
    assert percentile([], 50) is None
    s = Summary.of([])
    assert (s.n, s.p50, s.p99, s.mean) == (0, None, None, None)
    assert rate(0, 1.0) is None and rate(5, 0.0) is None
    assert fmt(None) == "not measured"


def test_statistics_values():
    s = Summary.of([1, 2, 3, 4, 100])
    assert s.p50 == 3 and s.n == 5
    assert s.p99 == pytest.approx(96.16)
    assert rate(10, 2.0) == 5.0
