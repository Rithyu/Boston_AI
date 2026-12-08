"""SqliteMemory (build Phase 5) gives the same answers as InMemoryMemory for the same messages, in any arrival
order, and its in-process caches fall back to SQL when they no longer cover a question."""

from __future__ import annotations

import asyncio
import time

import pytest

from agents.base import MemoryAgent
from agents.memory_agent import SqliteMemory
from agents.stub_agents import InMemoryMemory, StubReasoner, StubRouter, StubVerifier
from database.sqlite_repository import open_read_only
from infrastructure.event_bus import CHANNELS, EventBus
from infrastructure.run_recorder import RunRecorder
from models.events import AgentName, EventStatus, EventType, IdentityStatus
from models.messages import EventQuery, IncidentRecord, TrackFacts
from tests.unit.test_stub_agents import CAM, T0, candidate, ctx, state


def _mem(tmp_path, **kw) -> SqliteMemory:
    return SqliteMemory(tmp_path / "m.db", "run1", short_term_s=2.0, fps=5.0, clip_set_id="wh026",
                        playback_mode="stepped", config_json="{}", **kw)


def _messages(n_events=3):
    """A scripted run: scene states, then per event candidate, routing, reasoning, verification (each message
    built once, so both memories receive the very same messages)."""
    states = [state(i) for i in range(25)]
    facts = TrackFacts(camera_ids=[CAM], t_start_unix=T0, t_end_unix=T0 + 1.0,
                       tracks=[t for s in states if s.timestamp_unix <= T0 + 1.0 for t in s.tracks])
    rt, out = StubRouter(120.0), []
    for k in range(n_events):
        c = candidate(t=1.0 + k)
        d = rt.decide(c, ctx())
        res = asyncio.run(StubReasoner().reason(rt.build_request(c, d, time.time())))
        out.append((c, d, res, StubVerifier().verify(res, facts)))
    return states, out


async def _feed(m: MemoryAgent, states, events, order: str):
    await m.record_scene_states(states)
    for c, d, res, v in events:
        if order == "in_order":
            await m.record_candidate(c), await m.record_routing(d), await m.record_reasoning(res)
            await m.record_verification(v)
        else:  # children first, as separate bus workers may deliver them
            await m.record_verification(v), await m.record_routing(d), await m.record_reasoning(res)
            await m.record_candidate(c)


@pytest.mark.parametrize("order", ["in_order", "children_first"])
def test_parity_with_in_memory(tmp_path, order):
    states, events = _messages()

    async def go():
        ref, m = InMemoryMemory(2.0, 5.0), _mem(tmp_path)
        assert isinstance(m, MemoryAgent)
        for x in (ref, m):
            await _feed(x, states, events, order)
        for c, d, res, _ in events:
            a, b = await ref.get_event(c.message_id), await m.get_event(c.message_id)
            assert b.model_dump(exclude={"message_id", "emitted_at_unix", "emitted_at_perf", "timestamp_unix"}) == \
                a.model_dump(exclude={"message_id", "emitted_at_unix", "emitted_at_perf", "timestamp_unix"})
            assert b.status is EventStatus.VERIFIED
            assert m.routing_history(c.message_id) == ref.routing_history(c.message_id)
            assert m.reasoning_attempts(c.message_id) == ref.reasoning_attempts(c.message_id)
        q = EventQuery(camera_ids=[CAM], event_types=[EventType.ZONE_ENTRY])
        assert [e.event_id for e in await m.query_events(q)] == [e.event_id for e in await ref.query_events(q)]
        assert await m.track_facts([CAM], T0, T0 + 1) == await ref.track_facts([CAM], T0, T0 + 1)
        assert m.short_term(CAM) == ref.short_term(CAM)
        assert await m.scene_summary(CAM, 5.0) == await ref.scene_summary(CAM, 5.0)
        assert m.stats() == ref.stats()
        assert m.close() == {"waiting_for_parent": 0}
        # and the database holds the same, read from another connection
        ro = open_read_only(tmp_path / "m.db")
        for c, *_ in events:
            assert ro.get_event(c.message_id).status is EventStatus.VERIFIED
        assert ro.runs()[0]["ended_wall"] is not None
        ro.close()

    asyncio.run(go())


def test_duplicate_reasoning_is_refused_at_the_call(tmp_path):
    states, events = _messages(1)
    c, d, res, _ = events[0]

    async def go():
        m = _mem(tmp_path)
        await m.record_candidate(c)
        await m.record_reasoning(res)
        with pytest.raises(ValueError):
            await m.record_reasoning(res)
        m.close()

    asyncio.run(go())


def test_caches_are_bounded_and_fall_back_to_sql(tmp_path):
    """recent_events_cap=2 and a 1 s facts horizon: older events and windows come from SQL, with equal answers."""
    states, events = _messages(4)

    async def go():
        ref, m = InMemoryMemory(2.0, 5.0), _mem(tmp_path, recent_events_cap=2, facts_horizon_s=1.0)
        for x in (ref, m):
            await _feed(x, states, events, "in_order")
        first = events[0][0].message_id
        assert first not in m._events  # evicted from the cache
        a, b = await ref.get_event(first), await m.get_event(first)
        assert b.status is a.status and b.reasoning == a.reasoning and b.verification == a.verification
        old = await m.track_facts([CAM], T0, T0 + 1.0)  # before the horizon: SQL
        assert old == await ref.track_facts([CAM], T0, T0 + 1.0)
        st = m.status().counters
        assert st["recent_events_evicted"] == 2 and st["events_read_from_sql"] == 1 and st["facts_read_from_sql"] >= 1
        m.close()

    asyncio.run(go())


def test_orphans_still_waiting_at_close_are_reported(tmp_path):
    states, events = _messages(1)
    c, d, res, _ = events[0]

    async def go():
        m = _mem(tmp_path)
        await m.record_routing(d)  # its candidate never arrives
        left = m.close()
        assert left == {"waiting_for_parent": 1}
        ro = open_read_only(tmp_path / "m.db")
        assert ro.artifact("run1", "memory_unwritten") == {"waiting_for_parent": {c.message_id: ["routing"]}}
        ro.close()

    asyncio.run(go())


def test_incidents_link_events_and_stay_tentative(tmp_path):
    states, events = _messages(2)

    async def go():
        m = _mem(tmp_path)
        inc = IncidentRecord(camera_id=CAM, timestamp_unix=T0, source_agent=AgentName.CORRELATION,
                             event_ids=[events[0][0].message_id, events[1][0].message_id], camera_ids=[CAM],
                             same_object=True, identity_status=IdentityStatus.TENTATIVE, rationale="transit fits")
        await m.record_incident(inc)  # before its events: parked
        for c, *_ in events:
            await m.record_candidate(c)
        assert m.incidents == [inc]
        assert (await m.get_event(events[0][0].message_id)).incident_id == inc.incident_id
        m.close()

    asyncio.run(go())


def test_scene_summaries_are_deterministic_windows(tmp_path):
    async def go():
        m = _mem(tmp_path, summary_window_s=2.0)
        await m.record_scene_states([state(i) for i in range(25)])  # 0.0 .. 4.8 s: windows 0-2, 2-4, 4-6
        m.close()
        ro = open_read_only(tmp_path / "m.db")
        rows = ro.scene_summaries("run1", CAM)
        assert [r["text"] for r in rows] == [f"{CAM}, 0-2 s: 1 person track (10 observations)",
                                            f"{CAM}, 2-4 s: 1 person track (10 observations)",
                                            f"{CAM}, 4-6 s: 1 person track (5 observations)"]
        assert rows[0]["counts"] == {"tracks": {"person": 1}, "observations": {"person": 10}}
        ro.close()

    asyncio.run(go())


def test_run_recorder_captures_every_bus_entry_and_bounds_its_buffer(tmp_path):
    async def go():
        m = _mem(tmp_path)
        rec = RunRecorder(m, interval_s=0.05, max_pending=5)
        bus = EventBus(CHANNELS, log_capacity=3, observer=rec.observe)  # bus log smaller than what is published
        rec.attach(bus, None, lambda: {})
        rec.start()
        for i in range(4):
            bus.publish_nowait("scene_states.memory", state(i))
        await asyncio.sleep(0.15)  # one poll writes those 4
        for i in range(4, 12):
            bus.publish_nowait("scene_states.memory", state(i))  # 8 more before the next poll: 3 dropped
        summary = await rec.stop()
        assert summary["bus_entries_written"] == 9 and summary["bus_entries_dropped"] == 3
        m.close()
        ro = open_read_only(tmp_path / "m.db")
        assert ro.con.execute("SELECT count(*) FROM bus_log").fetchone()[0] == 9
        assert ro.artifact("run1", "recorder")["bus_entries_dropped"] == 3  # reported, not silent
        ro.close()

    asyncio.run(go())
