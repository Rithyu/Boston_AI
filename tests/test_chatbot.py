"""GroundedChatbot against the fixture database (tests/fixtures/wh026.db, built by `main.py build-fixture`).

Fabrication tests: a question with nothing behind it must return NO_RECORDS, cite nothing, retrieve nothing and
call no model. The phraser here fails the test if it is ever called on those paths."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

import pytest

from config import Settings
from database.sqlite_repository import open_read_only
from models.events import AgentName, AnswerSource, EventType
from models.messages import GLOBAL_CAMERA_ID, ChatQuery, EventQuery
from services.chatbot_service import GroundedChatbot, Vocabulary, parse_question

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wh026.db"
T0 = Settings().t0_unix

pytestmark = pytest.mark.skipif(not FIXTURE.is_file(), reason="no fixture DB: run `python main.py build-fixture`")


class FailIfCalled:
    name = "fail-if-called"

    def phrase(self, question, facts, draft):  # type: ignore[no-untyped-def]
        raise AssertionError("a model was called on a path that must not call one")


class Echo:
    """A phraser that returns the draft unchanged (or transformed), to exercise the post-check."""

    name = "echo"

    def __init__(self, fn=lambda d: d):  # type: ignore[no-untyped-def]
        self.fn, self.calls = fn, 0

    def phrase(self, question, facts, draft):  # type: ignore[no-untyped-def]
        self.calls += 1
        return self.fn(draft)


@pytest.fixture(scope="module")
def repo():
    r = open_read_only(FIXTURE)
    yield r
    r.close()


def bot(repo, phraser=None) -> GroundedChatbot:  # type: ignore[no-untyped-def]
    return GroundedChatbot(repo, t0_unix=T0, phraser=phraser)


def test_a_matching_question_returns_real_rows_with_times_and_evidence(repo):
    t = bot(repo).ask("What happened on camera 2?")
    r = t.response
    assert r.answer_source is AnswerSource.TEMPLATE and not t.model_called
    assert r.retrieved_event_ids and set(r.cited_event_ids) == set(r.retrieved_event_ids)
    assert all("Camera_0002" in rec.candidate.camera_ids for rec in t.records)
    assert r.evidence and all(ev.frame_index is not None for ev in r.evidence)
    for rec in t.records:  # every row's start time and evidence frame is in the text
        assert f"{rec.candidate.t_start_unix - T0:.1f} s" in r.answer_text
        assert f"frame {rec.candidate.evidence[0].frame_index}" in r.answer_text
    assert t.total == repo.count_events(EventQuery(camera_ids=["Camera_0002"]), t.run_id)


def test_zone_entries_match_the_stored_rows(repo):
    t = bot(repo).ask("Who entered aisle_lane?")
    stored = repo.con.execute("SELECT count(*) FROM events WHERE event_type='zone_entry' AND zone_id='aisle_lane'"
                              ).fetchone()[0]
    assert t.total == stored == len(t.response.cited_event_ids)
    assert all(rec.candidate.event_type is EventType.ZONE_ENTRY for rec in t.records)


@pytest.mark.parametrize("question", [
    "What happened on camera 7?",                          # a camera that does not exist
    "Anything between 70 and 80 s?",                       # a time range outside the 60 s clip
    "Were there any interactions?",                        # an event type never recorded
    "Were any forklifts seen?",                            # an object label never recorded
    "What happened after person_B entered the aisle?",     # an anchor the records do not hold (answer-key name)
])
def test_nothing_behind_the_question_means_no_records_and_no_model(repo, question):
    t = bot(repo, FailIfCalled()).ask(question)
    r = t.response
    assert r.answer_source is AnswerSource.NO_RECORDS
    assert r.retrieved_event_ids == [] and r.cited_event_ids == [] and r.evidence == []
    assert not t.model_called and t.records == []
    assert not re.search(r"\[e:[0-9a-f]{8}\]", r.answer_text)  # no event id anywhere in the text


def test_what_happened_after_an_event(repo):
    t = bot(repo).ask("What happened after the zone entry on camera 3?")
    anchor, rest = t.records[0], t.records[1:]
    assert anchor.candidate.event_type is EventType.ZONE_ENTRY and anchor.candidate.camera_id == "Camera_0003"
    assert rest and all(r.candidate.t_start_unix > anchor.candidate.t_start_unix for r in rest)
    assert anchor.event_id in t.response.cited_event_ids
    assert [p for p, _, _ in t.sql] == ["anchor", "events"]


def test_a_question_about_nothing_is_not_answered_with_everything(repo):
    t = bot(repo, FailIfCalled()).ask("What's the weather like?")
    assert t.response.answer_source is AnswerSource.NO_RECORDS


def test_phrased_answer_is_kept_only_if_it_passes_the_post_check(repo):
    ok = Echo()
    t = bot(repo, ok).ask("Who entered aisle_lane?")
    assert t.response.answer_source is AnswerSource.LLM_GROUNDED and ok.calls == 1 and t.fallback_reason is None

    cases = {
        "numbers not in the records": lambda d: d + "\nAlso 7 forklifts at 99.9 s.",
        "cites events not retrieved": lambda d: d + " [e:deadbeef]",
        "no event cited": lambda d: re.sub(r"\[e:[0-9a-f]{8}\]", "", d),
        "cameras not in the records": lambda d: d + " Seen on Camera_0002 too.",
    }
    for why, fn in cases.items():
        t = bot(repo, Echo(fn)).ask("Who entered aisle_lane?")
        assert t.response.answer_source is AnswerSource.TEMPLATE, why
        assert t.fallback_reason and why in t.fallback_reason
        assert t.model_called


def test_a_failing_phraser_falls_back_to_the_template(repo):
    class Boom:
        name = "boom"

        def phrase(self, *a):  # type: ignore[no-untyped-def]
            raise TimeoutError

    t = bot(repo, Boom()).ask("Who entered aisle_lane?")
    assert t.response.answer_source is AnswerSource.TEMPLATE and "TimeoutError" in t.fallback_reason


def test_async_interface(repo):
    q = ChatQuery(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.CHATBOT,
                  text="What happened on camera 7?")
    r = asyncio.run(bot(repo).answer(q))
    assert r.answer_source is AnswerSource.NO_RECORDS and r.query_id == q.message_id


# ---------------------------------------------------------------- the parser alone (no database)

VOCAB = Vocabulary(cameras=["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"], labels=["person", "suitcase"],
                   zones=["aisle_lane"], track_ids={"Camera_0003:1", "Camera_0001:1"}, event_types=["zone_entry"],
                   span_s=(0.0, 59.8))


def test_parser_is_deterministic_and_reports_what_it_could_not_resolve():
    p = parse_question("How many people entered aisle_lane on cameras 1 and 3 between 10 and 20 s?", VOCAB)
    assert p.camera_ids == ["Camera_0001", "Camera_0003"] and (p.t_from_s, p.t_to_s) == (10.0, 20.0)
    assert p.event_types == [EventType.ZONE_ENTRY] and p.zone_id == "aisle_lane" and p.object_label == "person"
    assert p.count and not p.unresolved
    assert parse_question(p.text, VOCAB) == p
    assert parse_question("track 1", VOCAB).track_ids == ["Camera_0001:1", "Camera_0003:1"]
    assert parse_question("Camera_0003:1 events", VOCAB).track_ids == ["Camera_0003:1"]
    assert parse_question("in the first 2 minutes", VOCAB).t_to_s == 120.0
    assert parse_question("what happened in the last 10 s", VOCAB).t_from_s == pytest.approx(49.8)
    assert parse_question("between 20 and 10 s", VOCAB).unresolved  # reversed range
    assert parse_question("people and suitcases on camera 1", VOCAB).unresolved  # two object types
    assert parse_question("what did worker_A do", VOCAB).unresolved[0][0] == "worker_A"
    assert parse_question("what happened after it", VOCAB).unresolved  # anchor names no event
    assert parse_question("what colour was the vest", VOCAB).visual


def test_box_words_name_the_carton_class_only_when_the_run_has_it():
    yoloe = VOCAB.model_copy(update={"labels": ["person", "stack of boxes", "forklift"]}) if hasattr(VOCAB, "model_copy") \
        else Vocabulary(cameras=VOCAB.cameras, labels=["person", "stack of boxes", "forklift"], zones=VOCAB.zones,
                        track_ids=VOCAB.track_ids, event_types=VOCAB.event_types, span_s=VOCAB.span_s)
    for q in ("where were the boxes?", "any cartons on camera 3", "stacks of boxes on camera 0"):
        assert parse_question(q, yoloe).object_label == "stack of boxes", q
    assert parse_question("where were the boxes?", VOCAB).object_label == "box"  # a yolo11n run: no such label
