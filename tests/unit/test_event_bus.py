"""Bounded channels: every overflow policy behaves as docs/ARCHITECTURE.md section 4 says, past capacity."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from infrastructure.event_bus import (
    CHANNELS,
    AsyncChannel,
    ChannelPolicyError,
    ChannelSpec,
    EventBus,
    OverflowPolicy,
)
from models.events import AgentName, LoopSide

P, R = AgentName.PERCEPTION, AgentName.ROUTER


def spec(policy, capacity=3, side=LoopSide.FAST):
    return ChannelSpec(f"t_{policy.value}", "Item", (P,), side, (R,), capacity, policy)


@dataclass(frozen=True)
class Item:
    n: int
    priority: int = 5


def drain(ch):
    out = []
    while (x := ch.get_nowait()) is not None:
        out.append(x.n)
    return out


@pytest.mark.parametrize("policy", [OverflowPolicy.DROP_OLDEST, OverflowPolicy.DROP_NEWEST,
                                    OverflowPolicy.DROP_LOWEST_PRIORITY])
def test_never_grows_past_capacity_and_counts_every_drop(policy):
    ch = AsyncChannel(spec(policy, capacity=3))
    for i in range(1000):
        ch.publish_nowait(Item(i))
        assert ch.qsize() <= 3
    st = ch.stats()
    assert st.published == 1000 and st.dropped == 997 and st.high_water == 3
    assert sum(st.drop_reasons.values()) == 997


def test_drop_oldest_keeps_the_newest():
    ch = AsyncChannel(spec(OverflowPolicy.DROP_OLDEST))
    assert all(ch.publish_nowait(Item(i)) for i in range(5))  # evictions still return True
    assert drain(ch) == [2, 3, 4] and ch.stats().drop_reasons == {"evicted_oldest": 2}


def test_latest_only_overwrites():
    ch = AsyncChannel(ChannelSpec("f", "Item", (P,), LoopSide.FAST, (R,), 1, OverflowPolicy.LATEST_ONLY))
    for i in range(4):
        ch.publish_nowait(Item(i))
    assert drain(ch) == [3] and ch.stats().drop_reasons == {"overwritten": 3}


def test_drop_newest_refuses_and_tells_the_producer():
    ch = AsyncChannel(spec(OverflowPolicy.DROP_NEWEST))
    assert [ch.publish_nowait(Item(i)) for i in range(5)] == [True, True, True, False, False]
    assert drain(ch) == [0, 1, 2] and ch.stats().drop_reasons == {"refused_newest": 2}


def test_drop_lowest_priority_evicts_the_least_urgent_or_refuses_the_new_one():
    ch = AsyncChannel(spec(OverflowPolicy.DROP_LOWEST_PRIORITY))
    for n, p in [(0, 5), (1, 9), (2, 3)]:
        ch.publish_nowait(Item(n, p))
    assert ch.publish_nowait(Item(3, 1)) is True       # more urgent: evicts n=1 (priority 9)
    assert ch.publish_nowait(Item(4, 9)) is False      # least urgent of all: refused
    assert ch.publish_nowait(Item(5, 5)) is False      # as unurgent as the worst queued (5): refused, older kept
    assert drain(ch) == [3, 2, 0]                      # served most urgent first (D-040), not in arrival order
    assert ch.stats().drop_reasons == {"evicted_lowest_priority": 1, "refused_lowest_priority": 2}


def test_priority_channel_is_fifo_among_equals_and_reports_evictions():
    ch = AsyncChannel(spec(OverflowPolicy.DROP_LOWEST_PRIORITY))
    evicted = []
    ch.on_evict = lambda item, reason: evicted.append((item.n, reason))
    for n in range(3):
        ch.publish_nowait(Item(n, 5))
    assert ch.publish_nowait(Item(3, 2)) is True       # evicts the oldest of the least urgent
    assert evicted == [(0, "evicted_lowest_priority")]
    assert drain(ch) == [3, 1, 2]


def test_block_channel_awaits_space_and_refuses_publish_nowait():
    async def go():
        ch = AsyncChannel(spec(OverflowPolicy.BLOCK, capacity=2, side=LoopSide.SLOW))
        with pytest.raises(ChannelPolicyError):
            ch.publish_nowait(Item(0))
        await ch.publish(Item(0))
        await ch.publish(Item(1))
        third = asyncio.create_task(ch.publish(Item(2)))
        await asyncio.sleep(0.05)
        assert not third.done() and ch.qsize() == 2  # producer is held, queue does not grow
        assert (await ch.get()).n == 0
        await asyncio.wait_for(third, 1.0)
        assert drain(ch) == [1, 2] and ch.stats().dropped == 0

    asyncio.run(go())


def test_non_block_channel_refuses_await_publish():
    async def go():
        with pytest.raises(ChannelPolicyError):
            await AsyncChannel(spec(OverflowPolicy.DROP_OLDEST)).publish(Item(0))
    asyncio.run(go())


def test_join_waits_for_taken_items_to_be_done_and_evictions_do_not_hang_it():
    async def go():
        ch = AsyncChannel(spec(OverflowPolicy.DROP_OLDEST, capacity=2))
        for i in range(5):
            ch.publish_nowait(Item(i))  # 3 evicted; only 2 will ever be taken
        joined = asyncio.create_task(ch.join())
        await asyncio.sleep(0.01)
        assert not joined.done()
        for _ in range(2):
            await ch.get()
            ch.task_done()
        await asyncio.wait_for(joined, 1.0)

    asyncio.run(go())


# ---------------------------------------------------------------- the bus over the real channel table

@dataclass(frozen=True)
class SceneState:  # a stand-in carrying the real type *name* the bus checks
    message_id: str
    camera_id: str
    timestamp_unix: float = 0.0


@dataclass(frozen=True)
class AgentStatus:
    message_id: str
    camera_id: str = "global"


def test_bus_type_checks_fans_out_and_keeps_a_bounded_log():
    async def go():
        bus = EventBus(CHANNELS, log_capacity=5)
        with pytest.raises(TypeError):
            bus.publish_nowait("scene_states.trigger", AgentStatus("x"))
        for i in range(10):
            bus.publish_nowait("scene_states.trigger", SceneState(f"m{i}", "Camera_0000"))
        assert len(bus.log) == 5 and bus.log[-1].message_id == "m9"  # bounded, newest kept
        q = bus.channel("scene_states.trigger", AgentName.TRIGGER)
        assert q.qsize() == 10  # capacity 32
        with pytest.raises(KeyError):
            bus.channel("scene_states.trigger", AgentName.ROUTER)  # not a consumer of that topic

    asyncio.run(go())


def test_fan_out_gives_each_consumer_its_own_bounded_queue():
    async def go():
        bus = EventBus(CHANNELS, log_capacity=100)

        @dataclass(frozen=True)
        class ReasoningResult:
            message_id: str
            camera_id: str = "Camera_0000"
            event_id: str = "e1"

        await bus.publish("reasoning_results", ReasoningResult("r1"))
        v = bus.channel("reasoning_results", AgentName.VERIFIER)
        m = bus.channel("reasoning_results", AgentName.MEMORY)
        assert v is not m and v.qsize() == 1 and m.qsize() == 1
        assert [e.event_id for e in bus.messages_for("e1")] == ["e1", "e1"]

    asyncio.run(go())


def test_per_camera_channel_keeps_cameras_apart():
    async def go():
        bus = EventBus(CHANNELS, log_capacity=100)

        @dataclass(frozen=True)
        class DecodedFrame:
            camera_id: str
            message_id: str = ""

        for cam in ("Camera_0000", "Camera_0001"):
            for _ in range(3):
                bus.publish_nowait("frames", DecodedFrame(cam))
        for cam in ("Camera_0000", "Camera_0001"):
            ch = bus.channel("frames", AgentName.PERCEPTION, cam)
            assert ch.qsize() == 1 and ch.stats().drop_reasons == {"overwritten": 2}

    asyncio.run(go())
