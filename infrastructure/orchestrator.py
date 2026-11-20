"""Phase 3 orchestration: agent lifecycle, status heartbeat, execution traces, pipeline wiring.

Topology (docs/ARCHITECTURE.md sections 3-4, channel table in infrastructure/event_bus.py):

  fast loop task:  frames -> Perception (detector executor) -> scene_states.trigger / scene_states.memory
  Trigger worker:  scene_states.trigger -> candidates.router / candidates.memory       (fast side)
  ---------------- the fast/slow boundary is candidates.router (DROP_LOWEST_PRIORITY) ----------------
  Router worker:   candidates.router -> routing_decisions, reasoning_requests (DROP_LOWEST_PRIORITY, D-040)
  Reasoner worker: reasoning_requests -> reasoning_results (fan-out: Verifier, Memory)
  Verifier worker: reasoning_results -> verification_results
  Memory workers:  scene_states.memory, candidates.memory, routing_decisions, reasoning_results,
                   verification_results, incidents

Every duration here is time.perf_counter() (CLAUDE.md, Measurement).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from agents.base import (
    Agent,
    MemoryAgent,
    PerceptionAgent,
    ReasonerAgent,
    RouterAgent,
    TriggerAgent,
    VerifierAgent,
)
from infrastructure.event_bus import AsyncChannel, EventBus
from infrastructure.video_manager import DecodedFrame
from models.events import AgentName, AgentState
from models.messages import AgentStatus, EventCandidate, RoutingContext

_log = logging.getLogger("vision.orchestrator")


# --------------------------------------------------------------------------- tracing

@dataclass(frozen=True)
class Hop:
    agent: str
    action: str
    message_id: str
    message_type: str
    perf: float
    ms_since_prev: float | None  # None for the first hop


class Tracer:
    """Per-event ordered hops. Bounded: at most `capacity` hops in total, oldest events evicted first."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._events: OrderedDict[str, list[tuple[float, str, str, str, str]]] = OrderedDict()
        self._n = 0

    def hop(self, event_id: str, agent: AgentName, action: str, message: object | None = None,
            perf: float | None = None) -> None:
        """Record that `agent` handled `event_id`. Time = the message's emitted_at_perf, else now."""
        t = perf if perf is not None else getattr(message, "emitted_at_perf", None)
        t = time.perf_counter() if t is None else t
        self._events.setdefault(event_id, []).append(
            (t, agent.value, action, getattr(message, "message_id", ""), type(message).__name__ if message else "-"))
        self._n += 1
        while self._n > self.capacity and self._events:
            _, hops = self._events.popitem(last=False)
            self._n -= len(hops)

    def trace(self, event_id: str) -> list[Hop]:
        rows = sorted(self._events.get(event_id, []))
        out, prev = [], None
        for t, agent, action, mid, mtype in rows:
            out.append(Hop(agent, action, mid, mtype, t, None if prev is None else (t - prev) * 1000))
            prev = t
        return out

    def event_ids(self) -> list[str]:
        return list(self._events)

    def format(self, event_id: str) -> str:
        hops = self.trace(event_id)
        if not hops:
            return f"event {event_id}: no trace"
        total = (hops[-1].perf - hops[0].perf) * 1000
        lines = [f"event {event_id}: {len(hops)} hops, {total:.2f} ms end to end"]
        for h in hops:
            dt = "start" if h.ms_since_prev is None else f"+{h.ms_since_prev:.3f} ms"
            lines.append(f"  {h.agent:<10} {h.action:<28} {h.message_type:<20} {dt}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- lifecycle

Handler = Callable[[object], Awaitable[None] | None]


class AgentRunner:
    """Start, stop and health for one agent. A handler that raises marks the agent DEGRADED, publishes a
    status at once, and the worker carries on with the next message: one agent's failure never stops another."""

    def __init__(self, agent: Agent, bus: EventBus, status_interval_s: float):
        self.agent = agent
        self.bus = bus
        self.status_interval_s = status_interval_s
        self.handled = 0
        self.errors = 0
        self.last_error: str | None = None
        self.state = AgentState.STARTING
        self._workers: list[tuple[AsyncChannel, Handler, str]] = []
        self._mains: list[Callable[[], Awaitable[None]]] = []
        self._tasks: list[asyncio.Task] = []

    @property
    def name(self) -> AgentName:
        return self.agent.name

    def add_worker(self, channel: AsyncChannel, handler: Handler, label: str) -> None:
        self._workers.append((channel, handler, label))

    def add_main(self, coro_fn: Callable[[], Awaitable[None]]) -> None:
        self._mains.append(coro_fn)

    def fail(self, exc: BaseException, where: str) -> None:
        self.errors += 1
        self.last_error = f"{where}: {type(exc).__name__}: {exc}"[:500]
        self.state = AgentState.DEGRADED
        _log.error("%s degraded in %s", self.name.value, where, exc_info=exc)
        self.publish_status()

    def start(self) -> None:
        if self.state is AgentState.STARTING:
            self.state = AgentState.RUNNING
        for ch, handler, label in self._workers:
            self._tasks.append(asyncio.create_task(self._work(ch, handler, label), name=f"{self.name.value}:{label}"))
        for main in self._mains:
            self._tasks.append(asyncio.create_task(main(), name=f"{self.name.value}:main"))
        self._tasks.append(asyncio.create_task(self._heartbeat(), name=f"{self.name.value}:status"))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self.state = AgentState.STOPPED
        self.publish_status()

    def health(self) -> AgentStatus:
        """The agent's own status, overlaid with the runner's lifecycle state, counters and last error.
        Built through model_validate, so it is validated like any other message."""
        base = self.agent.status()
        state = self.state
        if state is AgentState.RUNNING and base.state is AgentState.DEGRADED:
            state = AgentState.DEGRADED
        data = base.model_dump(exclude={"message_id", "emitted_at_unix", "emitted_at_perf"})
        data.update(state=state, counters={**base.counters, "handled": self.handled, "errors": self.errors},
                    detail=self.last_error or base.detail, timestamp_unix=time.time())
        return AgentStatus.model_validate(data)

    def publish_status(self) -> None:
        self.bus.publish_nowait("agent_status", self.health())

    async def _work(self, ch: AsyncChannel, handler: Handler, label: str) -> None:
        while True:
            item = await ch.get()
            try:
                r = handler(item)
                if inspect.isawaitable(r):
                    await r
                self.handled += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - isolation is the point
                self.fail(exc, label)
            finally:
                ch.task_done()

    async def _heartbeat(self) -> None:
        while True:
            self.publish_status()
            await asyncio.sleep(self.status_interval_s)


# --------------------------------------------------------------------------- pipeline

@dataclass
class FastLoopStats:
    """How long the perception task was held up after its own work finished: resume lag on the event
    loop plus publishing. Must stay under one frame interval (docs/TESTING.md, Phase 3)."""

    ticks: int = 0
    max_blocked_s: float = 0.0
    total_blocked_s: float = 0.0
    max_publish_s: float = 0.0


@dataclass
class RoutingLogRow:
    """One request the Router sent (PHASES Phase 4 step 6): backend, reason, request time, then latency,
    success or failure, and the provider-reported usage once the Reasoner answers. Unanswered fields stay None
    ("not measured"), never 0."""

    event_id: str
    decision_id: str
    request_id: str
    backend: str
    reason_code: str
    reason: str
    priority: int
    request_wall_unix: float
    frames: int
    outcome: str = "queued"          # queued | ok | failed | refused | evicted
    model: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    uncertainty: str | None = None
    confidence: float | None = None

    def complete(self, result) -> None:  # type: ignore[no-untyped-def]
        self.outcome = "failed" if result.error else "ok"
        self.model, self.latency_ms, self.error = result.model, result.latency_ms, result.error
        self.input_tokens, self.output_tokens, self.cost_usd = result.input_tokens, result.output_tokens, result.cost_usd
        self.uncertainty, self.confidence = result.uncertainty.value, result.confidence


async def paced(batches: Iterable[Sequence[DecodedFrame]], speed: float = 1.0):
    """Release recorded batches at scene time / speed (realtime replay). Re-checks perf_counter after each sleep,
    because asyncio's timer clock is coarse on Windows (D-039)."""
    start = t0 = None
    for b in batches:
        ts = min(f.timestamp_unix for f in b)
        if start is None:
            start, t0 = time.perf_counter(), ts
        while (delay := start + (ts - t0) / speed - time.perf_counter()) > 0:
            await asyncio.sleep(delay)
        yield b


async def _aiter(batches: AsyncIterable | Iterable):
    if hasattr(batches, "__aiter__"):
        async for b in batches:  # type: ignore[union-attr]
            yield b
    else:
        for b in batches:  # type: ignore[union-attr]
            yield b


class Pipeline:
    """Wires the six agents onto the bus and runs one stream through them."""

    def __init__(self, *, perception: PerceptionAgent, trigger: TriggerAgent, router: RouterAgent,
                 reasoner: ReasonerAgent, verifier: VerifierAgent, memory: MemoryAgent, bus: EventBus,
                 tracer: Tracer, status_interval_s: float, cloud_available: bool = False,
                 cloud_calls_remaining: int | None = None, budget_remaining_usd: float | None = None,
                 on_states: Callable[[Sequence[DecodedFrame], list, float, float], None] | None = None):
        """on_states(frames, states, handed_perf, done_perf): called after each perception batch, for measurement
        (live runs record e2e latency and detector time through it). Must be cheap and must not block."""
        self.on_states = on_states
        self.perception, self.trigger, self.router = perception, trigger, router
        self.reasoner, self.verifier, self.memory = reasoner, verifier, memory
        self.bus, self.tracer = bus, tracer
        self.cloud_available = cloud_available
        self.cloud_calls_remaining, self.budget_remaining_usd = cloud_calls_remaining, budget_remaining_usd
        self.fast = FastLoopStats()
        self.scene_now: float | None = None
        self.routing_log: list[RoutingLogRow] = []
        self._log_by_request: dict[str, RoutingLogRow] = {}
        self._candidates: dict[str, EventCandidate] = {}
        self._decisions: dict[str, object] = {}
        self._background: set[asyncio.Task] = set()
        self._last_trigger_state = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")
        r = {a.name: AgentRunner(a, bus, status_interval_s)
             for a in (perception, trigger, router, reasoner, verifier, memory)}
        self.runners = r
        A = AgentName
        r[A.TRIGGER].add_worker(bus.channel("scene_states.trigger", A.TRIGGER), self._on_scene_state, "scene_states")
        r[A.ROUTER].add_worker(bus.channel("candidates.router", A.ROUTER), self._on_candidate, "candidates")
        r[A.REASONER].add_worker(bus.channel("reasoning_requests", A.REASONER), self._on_request, "requests")
        r[A.VERIFIER].add_worker(bus.channel("reasoning_results", A.VERIFIER), self._on_result, "results")
        m = r[A.MEMORY]
        m.add_worker(bus.channel("scene_states.memory", A.MEMORY), lambda s: memory.record_scene_states([s]), "scene_states")
        m.add_worker(bus.channel("candidates.memory", A.MEMORY), self._memory_candidate, "candidates")
        m.add_worker(bus.channel("routing_decisions", A.MEMORY), memory.record_routing, "routing")
        m.add_worker(bus.channel("reasoning_results", A.MEMORY), memory.record_reasoning, "reasoning")
        m.add_worker(bus.channel("verification_results", A.MEMORY), self._memory_verification, "verification")
        m.add_worker(bus.channel("incidents", A.MEMORY), memory.record_incident, "incidents")
        # priority channels: requests take their candidate's priority; every eviction becomes a recorded SKIP
        cand_ch = bus.channel("candidates.router", A.ROUTER)
        cand_ch.on_evict = lambda c, _reason: self._later(self._record_eviction(c, None))
        req_ch = bus.channel("reasoning_requests", A.REASONER)
        req_ch.priority_of = lambda req: self._candidates[req.event_id].priority if req.event_id in self._candidates else 5
        req_ch.on_evict = lambda req, _reason: self._later(self._record_eviction(
            self._candidates[req.event_id], self._decisions.get(req.event_id), request=req))
        watch = getattr(reasoner, "watch_health", None)
        if watch is not None:
            r[A.REASONER].add_main(lambda: watch(status_interval_s))

    # -- status
    def status(self) -> dict[AgentName, AgentStatus]:
        """Queryable while running: the current AgentStatus of every agent."""
        return {name: runner.health() for name, runner in self.runners.items()}

    # -- run
    async def run(self, batches: AsyncIterable[Sequence[DecodedFrame]] | Iterable[Sequence[DecodedFrame]]) -> None:
        for runner in self.runners.values():
            runner.start()
        try:
            await self._fast_loop(batches)
            await self._drain()
        finally:
            for runner in self.runners.values():
                await runner.stop()
            self._executor.shutdown(wait=True)

    async def _fast_loop(self, batches) -> None:
        loop = asyncio.get_running_loop()
        runner = self.runners[AgentName.PERCEPTION]
        async for frames in _aiter(batches):
            def work(frames=frames):
                states = self.perception.process_batch(frames)
                return states, time.perf_counter()
            handed = time.perf_counter()
            try:
                states, done = await loop.run_in_executor(self._executor, work)
            except Exception as exc:  # noqa: BLE001
                runner.fail(exc, "process_batch")
                continue
            if self.on_states is not None:
                self.on_states(frames, states, handed, done)
            t = time.perf_counter()
            for s in states:
                self.bus.publish_nowait("scene_states.trigger", s)
                self.bus.publish_nowait("scene_states.memory", s)
                self.scene_now = s.timestamp_unix if self.scene_now is None else max(self.scene_now, s.timestamp_unix)
            end = time.perf_counter()
            blocked = end - done
            f = self.fast
            f.ticks += 1
            f.total_blocked_s += blocked
            f.max_blocked_s = max(f.max_blocked_s, blocked)
            f.max_publish_s = max(f.max_publish_s, end - t)
            runner.handled += 1

    async def _drain(self) -> None:
        """Stream over: let the fast side empty, close open Trigger episodes, then let the slow side empty."""
        A = AgentName
        await self.bus.channel("scene_states.trigger", A.TRIGGER).join()
        end = self.scene_now if self.scene_now is not None else 0.0
        try:
            for c in self.trigger.on_end_of_stream(end):
                self._emit_candidate(c, None)
        except Exception as exc:  # noqa: BLE001
            self.runners[A.TRIGGER].fail(exc, "on_end_of_stream")
        order = [("scene_states.memory", A.MEMORY), ("candidates.memory", A.MEMORY), ("candidates.router", A.ROUTER),
                 ("reasoning_requests", A.REASONER), ("reasoning_results", A.VERIFIER),
                 ("reasoning_results", A.MEMORY), ("verification_results", A.MEMORY),
                 ("routing_decisions", A.MEMORY), ("incidents", A.MEMORY)]
        for _ in range(3):  # a later stage can feed an earlier-drained queue (a SKIP, a fallback request); repeat
            for topic, consumer in order:
                await self.bus.channel(topic, consumer).join()
            while self._background:
                await asyncio.gather(*list(self._background))

    # -- handlers
    def _emit_candidate(self, c: EventCandidate, state) -> None:
        if state is not None:
            self.tracer.hop(c.message_id, AgentName.PERCEPTION, "scene_state", state)
        self.tracer.hop(c.message_id, AgentName.TRIGGER, "candidate", c)
        self.bus.publish_nowait("candidates.router", c)
        self.bus.publish_nowait("candidates.memory", c)

    def _on_scene_state(self, s) -> None:
        for c in self.trigger.on_scene_state(s):
            self._emit_candidate(c, s)

    async def _memory_candidate(self, c: EventCandidate) -> None:
        await self.memory.record_candidate(c)
        self.tracer.hop(c.message_id, AgentName.MEMORY, "candidate recorded", c, perf=time.perf_counter())

    async def _memory_verification(self, v) -> None:
        await self.memory.record_verification(v)
        self.tracer.hop(v.event_id, AgentName.MEMORY, "verification recorded", v, perf=time.perf_counter())

    def _later(self, coro) -> None:
        """Schedule follow-up work from a synchronous hook (an eviction inside publish_nowait); drain awaits it."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _record_eviction(self, c: EventCandidate, decision, request=None) -> None:
        skip = self.router.on_evicted(c, decision, self._context(c))
        if request is not None and request.message_id in self._log_by_request:
            self._log_by_request[request.message_id].outcome = "evicted"
        await self.bus.publish("routing_decisions", skip)
        self.tracer.hop(c.message_id, AgentName.ROUTER, "skip evicted_lowest_priority", skip)

    def _available(self) -> tuple[bool, bool]:
        avail = getattr(self.reasoner, "available", None)
        if isinstance(avail, dict):
            from models.events import BackendKind
            return bool(avail.get(BackendKind.LOCAL)), bool(avail.get(BackendKind.CLOUD))
        return True, self.cloud_available

    def _context(self, c: EventCandidate) -> RoutingContext:
        q = self.bus.channel("reasoning_requests", AgentName.REASONER)
        local_ok, cloud_ok = self._available()
        return RoutingContext(now_scene_unix=max(self.scene_now or c.timestamp_unix, c.timestamp_unix),
                              local_available=local_ok, cloud_available=cloud_ok,
                              local_queue_depth=q.qsize(), reasoner_queue_free=q.spec.capacity - q.qsize(),
                              cloud_calls_remaining=self.cloud_calls_remaining,
                              budget_remaining_usd=self.budget_remaining_usd)

    async def _on_candidate(self, c: EventCandidate) -> None:
        self._candidates[c.message_id] = c
        decision = self.router.decide(c, self._context(c))
        await self._submit(c, decision, f"route {decision.route.value}")

    async def _submit(self, c: EventCandidate, decision, action: str) -> None:
        """Record a decision; if it routes to a backend, queue the request (or record why it could not be)."""
        self._decisions[c.message_id] = decision
        await self.bus.publish("routing_decisions", decision)
        self.tracer.hop(c.message_id, AgentName.ROUTER, action, decision)
        try:
            req = self.router.build_request(c, decision, time.time())
        except ValueError as exc:  # e.g. no FRAME evidence to anchor keyframes: record, never crash the router
            from models.events import RouteChoice
            from models.messages import RoutingDecision
            skip = RoutingDecision(camera_id=decision.camera_id, timestamp_unix=decision.timestamp_unix,
                                   source_agent=AgentName.ROUTER, event_id=decision.event_id, route=RouteChoice.SKIP,
                                   reason_code="no_keyframes", reason=f"keyframe selection failed: {exc}"[:500],
                                   inputs=decision.inputs, fallback_from=decision.route)
            await self.bus.publish("routing_decisions", skip)
            return
        if req is None:
            return
        row = RoutingLogRow(event_id=c.message_id, decision_id=decision.message_id, request_id=req.message_id,
                            backend=req.backend.value, reason_code=decision.reason_code, reason=decision.reason,
                            priority=c.priority, request_wall_unix=time.time(), frames=len(req.evidence))
        self.routing_log.append(row)
        self._log_by_request[req.message_id] = row
        if self.bus.publish_nowait("reasoning_requests", req):
            if req.backend.value == "cloud" and self.cloud_calls_remaining is not None:
                self.cloud_calls_remaining = max(0, self.cloud_calls_remaining - 1)
        else:
            row.outcome = "refused"
            skip = self.router.on_reasoner_saturated(c, decision)
            await self.bus.publish("routing_decisions", skip)
            self.tracer.hop(c.message_id, AgentName.ROUTER, "skip reasoner_saturated", skip)

    async def _on_request(self, req) -> None:
        result = await self.reasoner.reason(req)
        self.tracer.hop(req.event_id, AgentName.REASONER, "reasoned" if not result.error else "failed", result)
        row = self._log_by_request.get(req.message_id)
        if row is not None:
            row.complete(result)
        if result.cost_usd is not None and self.budget_remaining_usd is not None:
            self.budget_remaining_usd = max(0.0, self.budget_remaining_usd - result.cost_usd)
        observe = getattr(self.router, "observe", None)
        if observe is not None:
            observe(result)
        await self.bus.publish("reasoning_results", result)
        c = self._candidates.get(req.event_id)
        if c is None:
            record = await self.memory.get_event(req.event_id)
            c = record.candidate if record is not None else None
        if c is None:
            return
        if result.error:
            d = self.router.on_backend_failure(result, c, self._context(c))
            await self._submit(c, d, f"fallback {d.route.value} ({d.reason_code})")
            return
        on_result = getattr(self.router, "on_result", None)
        follow = on_result(result, c, self._context(c)) if on_result is not None else None
        if follow is not None:
            await self._submit(c, follow, f"escalate {follow.route.value}")

    async def _on_result(self, result) -> None:
        if result.error:
            return  # nothing to verify; the failure is recorded by Memory and the Router
        cams = sorted({e.camera_id for e in result.evidence})
        t0 = min(e.t_start_unix for e in result.evidence)
        t1 = max(e.t_end_unix for e in result.evidence)
        facts = await self.memory.track_facts(cams, t0, t1)
        v = self.verifier.verify(result, facts)
        self.tracer.hop(result.event_id, AgentName.VERIFIER, f"verified {v.verdict.value}", v)
        await self.bus.publish("verification_results", v)
