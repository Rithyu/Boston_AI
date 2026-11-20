"""Event bus: named, bounded, typed channels between agents.

Phase 0 defines the channel table and the policy rules; Phase 3 implements
them (`AsyncChannel`, `EventBus`). Design and
rationale: docs/ARCHITECTURE.md section 4.

The hard rule: a channel whose producer runs on the FAST loop must never
block that producer. Such channels get a non-blocking overflow policy and
the producer uses `publish_nowait`, a plain (non-async) method, so it has
nothing to await. ChannelSpec enforces this when the spec is constructed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Generic, TypeVar

from models.events import AgentName, LoopSide

T = TypeVar("T")
_log = logging.getLogger("vision.bus")


class OverflowPolicy(StrEnum):
    LATEST_ONLY = "latest_only"      # capacity 1, a new item replaces the old one
    DROP_OLDEST = "drop_oldest"      # evict the head, accept the new item
    DROP_NEWEST = "drop_newest"      # refuse the new item; publish_nowait returns False
    DROP_LOWEST_PRIORITY = "drop_lowest_priority"  # evict the least urgent (highest priority number)
    BLOCK = "block"                  # producer awaits space (slow-to-slow only)


NON_BLOCKING = frozenset(
    {
        OverflowPolicy.LATEST_ONLY,
        OverflowPolicy.DROP_OLDEST,
        OverflowPolicy.DROP_NEWEST,
        OverflowPolicy.DROP_LOWEST_PRIORITY,
    }
)


class ChannelPolicyError(ValueError):
    """Raised when a channel spec would let a fast-loop producer block."""


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    message_type: str  # class name, kept as a string to avoid importing numpy-bearing types here
    producers: tuple[AgentName, ...]
    producer_side: LoopSide  # FAST if any producer runs on the fast loop
    consumers: tuple[AgentName, ...]
    capacity: int
    policy: OverflowPolicy
    note: str = ""
    per_camera: bool = False  # one queue instance per camera_id

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ChannelPolicyError(f"{self.name}: capacity must be >= 1 (queues are always bounded)")
        if self.policy is OverflowPolicy.LATEST_ONLY and self.capacity != 1:
            raise ChannelPolicyError(f"{self.name}: LATEST_ONLY implies capacity 1")
        if self.producer_side is LoopSide.FAST and self.policy not in NON_BLOCKING:
            raise ChannelPolicyError(
                f"{self.name}: a producer is on the fast loop; policy {self.policy.value} could block it"
            )
        if not self.producers:
            raise ChannelPolicyError(f"{self.name}: needs at least one producer")
        if not self.consumers:
            raise ChannelPolicyError(f"{self.name}: needs at least one consumer")


# Single source of truth for the bus topology. docs/ARCHITECTURE.md section 4
# reproduces this table, and tests/unit/test_event_bus_spec.py keeps the two in step.
CHANNELS: tuple[ChannelSpec, ...] = (
    ChannelSpec("frames", "DecodedFrame", (AgentName.VIDEO_MANAGER,), LoopSide.FAST,
                (AgentName.PERCEPTION,), 1, OverflowPolicy.LATEST_ONLY,
                "Realtime mode: stale frames are overwritten and counted. Stepped mode: the reader waits for the slot (see clock).",
                per_camera=True),
    ChannelSpec("scene_states.trigger", "SceneState", (AgentName.PERCEPTION,), LoopSide.FAST,
                (AgentName.TRIGGER,), 32, OverflowPolicy.DROP_OLDEST,
                "Trigger is deterministic and sub-millisecond; overflow means a bug and marks Trigger degraded."),
    ChannelSpec("scene_states.memory", "SceneState", (AgentName.PERCEPTION,), LoopSide.FAST,
                (AgentName.MEMORY,), 1024, OverflowPolicy.DROP_OLDEST,
                "Track history for the Verifier. Memory batch-writes; drops are counted and reduce verifiability."),
    ChannelSpec("candidates.router", "EventCandidate", (AgentName.TRIGGER,), LoopSide.FAST,
                (AgentName.ROUTER,), 64, OverflowPolicy.DROP_LOWEST_PRIORITY,
                "THE fast/slow boundary. A dropped candidate is still recorded through candidates.memory."),
    ChannelSpec("candidates.memory", "EventCandidate", (AgentName.TRIGGER,), LoopSide.FAST,
                (AgentName.MEMORY,), 512, OverflowPolicy.DROP_OLDEST,
                "Every candidate becomes an EventRecord whether or not it is ever reasoned about."),
    ChannelSpec("routing_decisions", "RoutingDecision", (AgentName.ROUTER,), LoopSide.SLOW,
                (AgentName.MEMORY,), 256, OverflowPolicy.BLOCK),
    ChannelSpec("reasoning_requests", "ReasoningRequest", (AgentName.ROUTER,), LoopSide.SLOW,
                (AgentName.REASONER,), 8, OverflowPolicy.DROP_LOWEST_PRIORITY,
                "Most urgent first (D-040). A refused request becomes SKIP/reasoner_saturated, an evicted one "
                "SKIP/evicted_lowest_priority; the Router records both."),
    ChannelSpec("reasoning_results", "ReasoningResult", (AgentName.REASONER,), LoopSide.SLOW,
                (AgentName.VERIFIER, AgentName.MEMORY), 64, OverflowPolicy.BLOCK,
                "Fan-out: one queue per consumer, each with this capacity."),
    ChannelSpec("verification_results", "VerificationResult", (AgentName.VERIFIER,), LoopSide.SLOW,
                (AgentName.MEMORY,), 64, OverflowPolicy.BLOCK),
    ChannelSpec("incidents", "IncidentRecord", (AgentName.CORRELATION,), LoopSide.SLOW,
                (AgentName.MEMORY,), 64, OverflowPolicy.BLOCK),
    ChannelSpec("agent_status", "AgentStatus",
                (AgentName.PERCEPTION, AgentName.TRIGGER, AgentName.ROUTER, AgentName.REASONER,
                 AgentName.MEMORY, AgentName.VERIFIER, AgentName.VIDEO_MANAGER), LoopSide.FAST,
                (AgentName.DASHBOARD,), 64, OverflowPolicy.DROP_OLDEST,
                "Fast-loop agents publish here too, so the policy is non-blocking for everyone."),
)


def channel(name: str) -> ChannelSpec:
    for spec in CHANNELS:
        if spec.name == name:
            return spec
    raise KeyError(name)


@dataclass
class ChannelStats:
    published: int = 0
    delivered: int = 0
    dropped: int = 0
    high_water: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)


class Channel(ABC, Generic[T]):
    """One bounded queue. Implemented by AsyncChannel (Phase 3)."""

    spec: ChannelSpec

    @abstractmethod
    def publish_nowait(self, item: T) -> bool:
        """Never blocks, never awaits. Returns False if `item` itself was
        refused (DROP_NEWEST). Evictions of older items still return True
        and are counted in stats."""

    @abstractmethod
    async def publish(self, item: T) -> None:
        """Awaits space. Only legal on BLOCK channels; raises
        ChannelPolicyError otherwise."""

    @abstractmethod
    async def get(self) -> T: ...

    @abstractmethod
    def qsize(self) -> int: ...

    @abstractmethod
    def stats(self) -> ChannelStats: ...


# --------------------------------------------------------------------------- implementation (Phase 3)

class AsyncChannel(Channel[T]):
    """One bounded queue on the event loop, enforcing its spec's overflow policy.

    Never grows past `spec.capacity`. Every refusal or eviction is counted in
    `stats().dropped` and `stats().drop_reasons`. Consumers call `task_done()`
    after handling an item, so `join()` can wait for a channel to drain.
    """

    def __init__(self, spec: ChannelSpec, *, priority_of: Callable[[T], int] | None = None):
        self.spec = spec
        self._items: deque[T] = deque()
        self._stats = ChannelStats()
        self._nonempty = asyncio.Event()
        self._nonfull = asyncio.Event()
        self._nonfull.set()
        self._unfinished = 0
        self._drained = asyncio.Event()
        self._drained.set()
        self.priority_of: Callable[[T], int] = priority_of or (lambda item: int(getattr(item, "priority", 5)))
        # Called with (item, reason) when a queued item is evicted. Must not block or await (it runs inside
        # publish_nowait, possibly on the fast side); schedule follow-up work instead.
        self.on_evict: Callable[[T, str], None] | None = None

    # -- producers
    def publish_nowait(self, item: T) -> bool:
        if self.spec.policy is OverflowPolicy.BLOCK:
            raise ChannelPolicyError(f"{self.spec.name}: BLOCK channel; slow producers must `await publish()`")
        self._stats.published += 1
        if len(self._items) < self.spec.capacity:
            self._accept(item)
            return True
        policy = self.spec.policy
        if policy in (OverflowPolicy.LATEST_ONLY, OverflowPolicy.DROP_OLDEST):
            self._evict(self._items.popleft(), "overwritten" if policy is OverflowPolicy.LATEST_ONLY else "evicted_oldest")
            self._accept(item)
            return True
        if policy is OverflowPolicy.DROP_NEWEST:
            self._count_drop("refused_newest")
            return False
        # DROP_LOWEST_PRIORITY: priority 0 is most urgent. Evict the least urgent queued item (the oldest of
        # equals), unless the new item is at least as unurgent as it, in which case the new item is refused.
        worst_i = max(range(len(self._items)), key=lambda i: (self.priority_of(self._items[i]), -i))
        if self.priority_of(item) >= self.priority_of(self._items[worst_i]):
            self._count_drop("refused_lowest_priority")
            return False
        victim = self._items[worst_i]
        del self._items[worst_i]
        self._evict(victim, "evicted_lowest_priority")
        self._accept(item)
        return True

    async def publish(self, item: T) -> None:
        if self.spec.policy is not OverflowPolicy.BLOCK:
            raise ChannelPolicyError(f"{self.spec.name}: policy {self.spec.policy.value}; use publish_nowait()")
        self._stats.published += 1
        while len(self._items) >= self.spec.capacity:
            self._nonfull.clear()
            await self._nonfull.wait()
        self._accept(item)

    # -- consumers
    async def get(self) -> T:
        while not self._items:
            self._nonempty.clear()
            await self._nonempty.wait()
        return self._take()

    def get_nowait(self) -> T | None:
        return self._take() if self._items else None

    def task_done(self) -> None:
        if self._unfinished <= 0:
            raise ValueError(f"{self.spec.name}: task_done() called more times than items were taken")
        self._unfinished -= 1
        if self._unfinished == 0 and not self._items:
            self._drained.set()

    async def join(self) -> None:
        """Wait until every accepted item has been taken and marked done."""
        await self._drained.wait()

    def qsize(self) -> int:
        return len(self._items)

    def stats(self) -> ChannelStats:
        s = self._stats
        return ChannelStats(s.published, s.delivered, s.dropped, s.high_water, dict(s.drop_reasons))

    # -- internals
    def _accept(self, item: T) -> None:
        self._items.append(item)
        self._unfinished += 1
        self._drained.clear()
        self._stats.high_water = max(self._stats.high_water, len(self._items))
        self._nonempty.set()
        if len(self._items) >= self.spec.capacity:
            self._nonfull.clear()

    def _take(self) -> T:
        if self.spec.policy is OverflowPolicy.DROP_LOWEST_PRIORITY and len(self._items) > 1:
            # a priority channel serves the most urgent item first (the oldest of equals), D-040
            best = min(range(len(self._items)), key=lambda i: (self.priority_of(self._items[i]), i))
            item = self._items[best]
            del self._items[best]
        else:
            item = self._items.popleft()
        self._stats.delivered += 1
        self._nonfull.set()
        return item

    def _evict(self, item: T, reason: str) -> None:
        self._unfinished -= 1  # an evicted item will never be taken
        self._count_drop(reason)
        if self.on_evict is not None:
            self.on_evict(item, reason)

    def _count_drop(self, reason: str) -> None:
        self._stats.dropped += 1
        self._stats.drop_reasons[reason] = self._stats.drop_reasons.get(reason, 0) + 1


@dataclass(frozen=True)
class LogEntry:
    """One structured record per publish, per consumer queue."""

    seq: int
    topic: str
    consumer: str
    message_id: str
    message_type: str
    source_agent: str
    camera_id: str
    timestamp_unix: float  # scene time
    emitted_at_perf: float
    published_perf: float
    event_id: str | None
    accepted: bool


Observer = Callable[[str, object], None]


class EventBus:
    """Topic-based bus over `CHANNELS`: one AsyncChannel per (topic, consumer[, camera]).

    Fan-out topics (several consumers) give each consumer its own queue. Every publish is
    type-checked against the spec's message type and logged (bounded, `log_capacity`).
    """

    def __init__(self, specs: Iterable[ChannelSpec] = CHANNELS, *, log_capacity: int,
                 observer: Observer | None = None):
        self.specs = {s.name: s for s in specs}
        self._queues: dict[tuple[str, AgentName, str | None], AsyncChannel] = {}
        self.log: deque[LogEntry] = deque(maxlen=log_capacity)
        self._seq = 0
        self._observer = observer
        for spec in self.specs.values():
            if not spec.per_camera:
                for consumer in spec.consumers:
                    self._queues[(spec.name, consumer, None)] = AsyncChannel(spec)

    def channel(self, topic: str, consumer: AgentName, camera_id: str | None = None) -> AsyncChannel:
        spec = self.specs[topic]
        key = (topic, consumer, camera_id if spec.per_camera else None)
        if key not in self._queues:
            if not spec.per_camera:
                raise KeyError(f"{consumer.value} does not consume {topic}")
            self._queues[key] = AsyncChannel(spec)
        return self._queues[key]

    def publish_nowait(self, topic: str, msg: object) -> bool:
        """Fast-loop safe: never awaits. True only if every consumer queue accepted the message."""
        ok = True
        for q in self._targets(topic, msg):
            accepted = q.publish_nowait(msg)
            self._log(topic, q, msg, accepted)
            ok &= accepted
        return ok

    async def publish(self, topic: str, msg: object) -> None:
        """Slow loop, BLOCK channels: awaits space in every consumer queue."""
        for q in self._targets(topic, msg):
            await q.publish(msg)
            self._log(topic, q, msg, True)

    async def get(self, topic: str, consumer: AgentName, camera_id: str | None = None):
        return await self.channel(topic, consumer, camera_id).get()

    def stats(self) -> dict[str, ChannelStats]:
        return {f"{t}->{c.value}" + (f"[{cam}]" if cam else ""): q.stats() for (t, c, cam), q in self._queues.items()}

    def messages_for(self, event_id: str) -> list[LogEntry]:
        return [e for e in self.log if e.event_id == event_id]

    def _targets(self, topic: str, msg: object) -> list[AsyncChannel]:
        spec = self.specs[topic]
        if type(msg).__name__ != spec.message_type:
            raise TypeError(f"{topic} carries {spec.message_type}, got {type(msg).__name__}")
        cam = getattr(msg, "camera_id", None) if spec.per_camera else None
        return [self.channel(topic, consumer, cam) for consumer in spec.consumers]

    def _log(self, topic: str, q: AsyncChannel, msg: object, accepted: bool) -> None:
        self._seq += 1
        event_id = getattr(msg, "event_id", None)
        if event_id is None and type(msg).__name__ == "EventCandidate":
            event_id = msg.message_id  # type: ignore[attr-defined]
        entry = LogEntry(
            seq=self._seq, topic=topic, consumer=",".join(c.value for c in q.spec.consumers),
            message_id=getattr(msg, "message_id", ""), message_type=type(msg).__name__,
            source_agent=getattr(getattr(msg, "source_agent", None), "value", ""),
            camera_id=getattr(msg, "camera_id", ""), timestamp_unix=float(getattr(msg, "timestamp_unix", 0.0)),
            emitted_at_perf=float(getattr(msg, "emitted_at_perf", 0.0)), published_perf=time.perf_counter(),
            event_id=event_id, accepted=accepted)
        self.log.append(entry)
        _log.debug("bus %s", entry)
        if self._observer is not None:
            self._observer(topic, msg)
