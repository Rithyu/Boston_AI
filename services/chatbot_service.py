"""Chatbot interface. Grounding is enforced by control flow (rule 5).

The pipeline is fixed. Phase 6 implements it as a template method, so no
subclass can reorder it:

  1. parse      text -> EventQuery          (deterministic; an LLM may only fill filter fields)
  2. retrieve   EventQuery -> EventRecords  (SQL through MemoryAgent; the only source of facts)
  3. if no records: return AnswerSource.NO_RECORDS. No model is called,
     so there is nothing that could invent an observation.
  4. compose    a model sees ONLY the retrieved records and must cite ids
  5. check      every cited id is in the retrieved set and at least one is
                cited; otherwise discard the prose and fall back to TEMPLATE
  6. respond    ChatResponse.evidence and retrieved_event_ids are copied
                from the database rows, never from model text. The
                ChatResponse validator rejects citations outside the retrieved set.

GroundedChatbot (Review Phase 2 Step 1) implements it over a SqliteRepository (normally read-only):
  * the parser is deterministic Python (no model) and reports what it could not resolve, with the reason;
  * any unresolved filter (a name not in the records, a reversed range, two object types) means no retrieval
    and a NO_RECORDS answer saying why, because answering without that filter would answer another question;
  * the answer text is a template over the rows; an optional phraser (Gemini, when a key is configured) may
    reword it, and its text is kept only if the post-check passes: every citation is a retrieved event, at
    least one is cited, and every number and camera in the text appears in the rows or the question;
  * times are scene seconds from the clip start (t0), as on every other page.
"""

from __future__ import annotations

import asyncio
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

from database.sqlite_repository import SqliteRepository
from models.events import AgentName, AnswerSource, EventType
from models.messages import GLOBAL_CAMERA_ID, ChatQuery, ChatResponse, EventQuery, EventRecord


class ChatbotService(ABC):
    @abstractmethod
    async def answer(self, query: ChatQuery) -> ChatResponse: ...


# ============================================================================ parsing

_UNIT = r"(?:s|sec|secs|second|seconds|min|mins|minute|minutes)\b"
_NUM = r"(\d+(?:\.\d+)?)"
_WORDNUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}
_CAMNUM = r"(\d+|" + "|".join(_WORDNUM) + r")"

# Words -> event types. Only words; no model. "leave/left" is disappearance (out of view); "exit" is zone_exit.
_TYPE_WORDS: list[tuple[str, EventType]] = [
    (r"\bzone entr(?:y|ies)\b|\bent(?:er|ers|ered|ering|ry|ries)\b", EventType.ZONE_ENTRY),
    (r"\bzone exits?\b|\bexit(?:s|ed|ing)?\b", EventType.ZONE_EXIT),
    (r"\bappear(?:s|ed|ing|ance|ances)?\b|\barriv(?:e|es|ed|al|als)\b", EventType.OBJECT_APPEARANCE),
    (r"\bdisappear(?:s|ed|ing|ance|ances)?\b|\bvanish(?:es|ed)?\b|\bleft view\b|\bgone\b|\bleav(?:e|es|ing)\b",
     EventType.OBJECT_DISAPPEARANCE),
    (r"\bstationary\b|\bnot moving\b|\bstood still\b|\bstand(?:s|ing)? still\b|\bidle\b|\bparked\b",
     EventType.STATIONARY_OBJECT),
    (r"\bcross[- ]camera\b|\bhand-?offs?\b|\bbetween cameras\b", EventType.CROSS_CAMERA_MOVEMENT),
    (r"\binteract(?:s|ed|ion|ions)?\b", EventType.OBJECT_INTERACTION),
    (r"\bvisual changes?\b", EventType.VISUAL_CHANGE),
]
# Object words people use for detector labels. A word here becomes a label filter; whether that label exists is
# then a database fact (zero rows -> no records), not something the parser decides.
_LABEL_SYNONYMS = {"people": "person", "persons": "person", "man": "person", "men": "person", "woman": "person",
                   "women": "person", "worker": "person", "workers": "person", "pedestrian": "person",
                   "pedestrians": "person", "boxes": "box", "forklifts": "forklift", "pallets": "pallet"}
# Words for cartons. With the YOLOE vocabulary (D-065) the detector's carton class is "stack of boxes"; when a
# run has that label these words filter by it, otherwise they stay "box" (no such label -> no records).
_BOX_WORDS = {"box", "boxes", "carton", "cartons", "crate", "crates", "stack", "stacks"}
_STACK_LABEL = "stack of boxes"
_OBJECT_WORDS = {"person", "forklift", "pallet", "box", "cart", "trolley", "vehicle", "car", "truck", "bicycle",
                 "ladder", "suitcase", "backpack", "chair", "bus", "dog", "handbag", "bottle", "tv"}
_EVENT_WORDS = re.compile(r"\bhappen(?:s|ed|ing)?\b|\bevents?\b|\bactivity\b|\bgoing on\b|\banything\b|"
                          r"\brecorded\b|\bdetected\b|\bobserved\b|\bseen\b|\bsee\b|\bshow\b|\blist\b|\bwho\b")
_VISUAL_WORDS = re.compile(r"\bcolou?rs?\b|\bwear(?:s|ing)?\b|\bholding\b|\bcarry(?:ing)?\b|\blooks? like\b|"
                           r"\bdoing\b|\bclothes\b|\bshirt\b|\bhelmet\b|\bvest\b|\bhi-?vis\b")


@dataclass
class ParsedQuestion:
    """What the deterministic parser understood. Times are scene seconds from t0 (None = unbounded)."""

    text: str
    camera_ids: list[str] | None = None
    camera_mentions: dict[str, str] = field(default_factory=dict)  # what was said -> camera id
    t_from_s: float | None = None
    t_to_s: float | None = None
    event_types: list[EventType] | None = None
    object_label: str | None = None
    track_ids: list[str] | None = None
    zone_id: str | None = None
    count: bool = False
    visual: bool = False
    anchor: ParsedQuestion | None = None
    anchor_text: str | None = None
    unresolved: list[tuple[str, str]] = field(default_factory=list)  # (fragment, reason)

    def has_filter(self) -> bool:
        return any(v is not None for v in (self.camera_ids, self.t_from_s, self.t_to_s, self.event_types,
                                           self.object_label, self.track_ids, self.zone_id, self.anchor))

    def describe(self) -> list[str]:
        out = []
        for said, cam in self.camera_mentions.items():
            out.append(f"'{said}' -> {cam}")
        if self.t_from_s is not None or self.t_to_s is not None:
            out.append(f"time {_s(self.t_from_s) if self.t_from_s is not None else 'start'} to "
                       f"{_s(self.t_to_s) if self.t_to_s is not None else 'end'}")
        if self.event_types:
            out.append("types " + ", ".join(t.value for t in self.event_types))
        if self.object_label:
            out.append(f"object label {self.object_label}")
        if self.track_ids:
            out.append("tracks " + ", ".join(self.track_ids))
        if self.zone_id:
            out.append(f"zone {self.zone_id}")
        if self.anchor_text:
            out.append(f"after: '{self.anchor_text}'")
        if self.visual:
            out.append("visual question: answered from stored records only")
        for frag, why in self.unresolved:
            out.append(f"unresolved '{frag}': {why}")
        return out


@dataclass
class Vocabulary:
    """What the records contain, read from the database for one run. The parser resolves names against it."""

    cameras: list[str]
    labels: list[str]
    zones: list[str]
    track_ids: set[str]
    event_types: list[str]
    span_s: tuple[float, float] | None

    @classmethod
    def from_repo(cls, repo: SqliteRepository, run_id: str, t0_unix: float) -> Vocabulary:
        span = repo.run_time_range(run_id)
        return cls(cameras=repo.run_cameras(run_id), labels=repo.run_labels(run_id), zones=repo.run_zones(run_id),
                   track_ids=repo.run_track_ids(run_id), event_types=repo.run_event_types(run_id),
                   span_s=None if span is None else (span[0] - t0_unix, span[1] - t0_unix))


def _camera_id(token: str) -> str:
    n = _WORDNUM[token] if token in _WORDNUM else int(token)
    return f"Camera_{n:04d}"


def _seconds(value: str, unit: str) -> float:
    return float(value) * (60.0 if unit.startswith("m") else 1.0)


def parse_question(text: str, vocab: Vocabulary, *, _anchor: bool = False) -> ParsedQuestion:
    """Deterministic: the same text and vocabulary give the same ParsedQuestion."""
    q = ParsedQuestion(text=text)
    stripped = text.strip()
    low = " " + stripped.lower() + " "
    low = re.sub(r"[?!,;]", " ", low)

    # "after X" where X is not a time: an anchor event, parsed on its own.
    if not _anchor:
        m = re.search(r"\bafter\b(?!\s+" + _NUM + r"\s*" + _UNIT + ")", low)
        if m:
            q.anchor_text = stripped[m.end() - 1:].strip(" ?!.,;")  # same offsets: low = " " + stripped.lower()
            low = low[: m.start()] + " "
            q.anchor = parse_question(q.anchor_text, vocab, _anchor=True)
            if not (q.anchor.event_types or q.anchor.track_ids or q.anchor.zone_id or q.anchor.object_label):
                q.unresolved.append((q.anchor_text, "does not name an event (no event type, track, zone or object)"))
            q.unresolved += [(f, f"in 'after ...': {why}") for f, why in q.anchor.unresolved]

    consumed: list[tuple[int, int]] = []

    def take(m: re.Match) -> None:
        consumed.append(m.span())

    # track ids: Camera_0003:12, or "track 12" (+ cameras mentioned)
    tracks: list[str] = []
    for m in re.finditer(r"\bcamera_(\d{4}):(\d+)\b", low):
        tracks.append(f"Camera_{m.group(1)}:{m.group(2)}")
        take(m)
    track_nums = []
    for m in re.finditer(r"\btracks?\s+(?:id\s+)?(\d+)\b", low):
        track_nums.append(m.group(1))
        take(m)

    # cameras: "camera 2", "cam 2", "camera_0002", "cameras 1 and 3", "camera two"
    cams: list[str] = []
    for m in re.finditer(r"\b(?:cameras?|cams?)[ _]?" + _CAMNUM + r"((?:\s*(?:,|and|or|&)\s*" + _CAMNUM + r")*)\b", low):
        toks = [m.group(1)] + re.findall(_CAMNUM, m.group(2) or "")
        for tok in toks:
            cid = _camera_id(tok)
            if cid not in cams:
                cams.append(cid)
            q.camera_mentions[f"camera {tok}"] = cid
        take(m)
    for tid in tracks:
        cam = tid.split(":")[0]
        if cam not in cams:
            cams.append(cam)
    if track_nums:
        pool = cams or vocab.cameras
        tracks += [f"{c}:{n}" for n in track_nums for c in pool if f"{c}:{n}" in vocab.track_ids]
        if not tracks:
            q.unresolved.append((f"track {', '.join(track_nums)}", "no track with that number in the records"
                                 + (" on " + ", ".join(cams) if cams else "")))
    if cams:
        q.camera_ids = cams
    if tracks:
        q.track_ids = list(dict.fromkeys(tracks))

    # time
    if not _anchor:
        for pat, kind in [
            (r"\bbetween\s+" + _NUM + r"\s*" + f"(?:{_UNIT})?" + r"\s+and\s+" + _NUM + r"\s*(" + _UNIT[3:-3] + r")\b", "range"),
            (r"\bfrom\s+" + _NUM + r"\s*" + f"(?:{_UNIT})?" + r"\s+(?:to|until|till)\s+" + _NUM + r"\s*(" + _UNIT[3:-3] + r")\b", "range"),
            (r"\b(?:after|since)\s+" + _NUM + r"\s*(" + _UNIT[3:-3] + r")\b", "from"),
            (r"\bbefore\s+" + _NUM + r"\s*(" + _UNIT[3:-3] + r")\b", "to"),
            (r"\b(?:at|around)\s+" + _NUM + r"\s*(" + _UNIT[3:-3] + r")\b", "at"),
            (r"\bfirst\s+(?:" + _NUM + r"\s*)?(" + _UNIT[3:-3] + r")\b", "first"),
            (r"\blast\s+(?:" + _NUM + r"\s*)?(" + _UNIT[3:-3] + r")\b", "last"),
        ]:
            for m in re.finditer(pat, low):
                take(m)
                if kind == "range":
                    a, b = _seconds(m.group(1), m.group(3)), _seconds(m.group(2), m.group(3))
                    if b < a:
                        q.unresolved.append((m.group(0).strip(), "the range ends before it starts"))
                    q.t_from_s, q.t_to_s = a, b
                elif kind == "from":
                    q.t_from_s = _seconds(m.group(1), m.group(2))
                elif kind == "to":
                    q.t_to_s = _seconds(m.group(1), m.group(2))
                elif kind == "at":
                    q.t_from_s = q.t_to_s = _seconds(m.group(1), m.group(2))
                else:
                    n = _seconds(m.group(1) or "1", m.group(2))
                    if kind == "first":
                        q.t_from_s, q.t_to_s = 0.0, n
                    elif vocab.span_s is None:
                        q.unresolved.append((m.group(0).strip(), "the run has no observations to count back from"))
                    else:
                        q.t_from_s, q.t_to_s = vocab.span_s[1] - n, vocab.span_s[1]

    # event types
    types = []
    for pat, et in _TYPE_WORDS:
        for m in re.finditer(pat, low):
            take(m)
            if et not in types:
                types.append(et)
    # zones: the full id, or a word of it ("aisle")
    for z in vocab.zones:
        parts = [z] + [p for p in z.split("_") if len(p) >= 4]
        for p in parts:
            m = re.search(r"\b" + re.escape(p) + r"\b", low)
            if m:
                q.zone_id = z
                take(m)
                break
    if q.zone_id and not types:
        types = [EventType.ZONE_ENTRY, EventType.ZONE_EXIT]
    if types:
        q.event_types = types

    # object labels
    labels = []
    known = set(vocab.labels) | _OBJECT_WORDS
    for m in re.finditer(r"\b[a-z]+\b", low):
        w = m.group(0)
        lab = _STACK_LABEL if w in _BOX_WORDS and _STACK_LABEL in vocab.labels else _LABEL_SYNONYMS.get(w, w)
        if lab not in known and lab.endswith("s") and lab[:-1] in known:
            lab = lab[:-1]
        if lab in known:
            take(m)
            if lab not in labels:
                labels.append(lab)
    if len(labels) > 1:
        q.unresolved.append((" and ".join(labels), "more than one object type; ask about one at a time"))
    elif labels:
        q.object_label = labels[0]

    q.count = bool(re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", low))
    q.visual = bool(_VISUAL_WORDS.search(low))

    # identifier-like leftovers (person_B, worker_a, cam7x): names the records do not hold
    rest = list(low)
    for a, b in consumed:
        rest[a:b] = " " * (b - a)
    for m in re.finditer(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b|\b(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]+\b", "".join(rest)):
        tok = m.group(0)
        if re.fullmatch(r"\d+(?:st|nd|rd|th|s)", tok):
            continue
        orig = re.search(re.escape(tok), text, flags=re.IGNORECASE)
        q.unresolved.append((orig.group(0) if orig else tok, "not a camera, track, zone or object label in the records"))
    if not _anchor and not q.has_filter() and not _EVENT_WORDS.search(low) and not q.unresolved:
        q.unresolved.append((text.strip(), "names no camera, time, event type, object, track or zone, "
                                           "and does not ask what happened"))
    return q


# ============================================================================ answering

def _s(x: float) -> str:
    return f"{x:.1f} s"


_TYPE_TEXT = {t: t.value.replace("_", " ") for t in EventType}
# EventStatus in words: VERIFIED means the Verifier ran, whatever its verdict (the verdict is shown separately).
_STATUS_TEXT = {"recorded": "recorded, not routed", "routed": "routed, awaiting reasoning",
                "skipped": "skipped (no model call)", "reasoned": "reasoned, not verified",
                "verified": "verifier ran", "failed": "reasoning failed"}


class Phraser(Protocol):
    """Rewords a grounded draft. Sees only the question, the retrieved facts and the draft."""

    name: str

    def phrase(self, question: str, facts: str, draft: str) -> str: ...


@dataclass
class ChatTurn:
    """Everything the chat page shows about one answer."""

    response: ChatResponse
    parsed: ParsedQuestion
    run_id: str
    sql: list[tuple[str, str, list]]          # (purpose, sql, args) actually executed
    records: list[EventRecord]
    total: int | None                          # how many matched before the limit; None if no retrieval ran
    model_called: bool
    phraser: str | None
    fallback_reason: str | None
    notes: list[str]


class GroundedChatbot(ChatbotService):
    def __init__(self, repo: SqliteRepository, run_id: str | None = None, *, t0_unix: float,
                 phraser: Phraser | None = None, limit: int = 20):
        self.repo = repo
        self.run_id = run_id or repo.latest_run()
        if self.run_id is None:
            raise LookupError("the database holds no run")
        self.t0 = t0_unix
        self.phraser = phraser
        self.limit = limit
        self.vocab = Vocabulary.from_repo(repo, self.run_id, t0_unix)
        run = next((r for r in repo.runs() if r["run_id"] == self.run_id), None)
        self.playback_mode = run["playback_mode"] if run else "unknown"

    async def answer(self, query: ChatQuery) -> ChatResponse:
        return (await asyncio.to_thread(self.ask, query)).response

    # ------------------------------------------------------------------ the fixed pipeline
    def ask(self, query: ChatQuery | str) -> ChatTurn:
        if isinstance(query, str):
            query = ChatQuery(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(),
                              source_agent=AgentName.CHATBOT, text=query)
        parsed = parse_question(query.text, self.vocab)  # 1. parse
        sql: list[tuple[str, str, list]] = []
        notes: list[str] = []
        if parsed.unresolved:
            return self._no_records(query, parsed, sql, None, [f"'{f}' {why}" for f, why in parsed.unresolved])

        anchor_rec = None
        if parsed.anchor is not None:  # 2a. resolve "after X" to one stored event
            aq, extra = self._event_query(parsed.anchor)
            sql.append(("anchor", *self.repo.query_sql(aq, self.run_id, **extra)))
            anchors = self.repo.query_events(aq, self.run_id, **extra)
            if not anchors:
                return self._no_records(query, parsed, sql, 0,
                                        [f"no stored event matches '{parsed.anchor_text}'"])
            anchor_rec = anchors[0]
            if len(anchors) > 1:
                notes.append(f"{len(anchors)} events match '{parsed.anchor_text}'; the earliest is used")

        eq, extra = self._event_query(parsed)  # 2b. retrieve
        if anchor_rec is not None:
            extra["started_after_unix"] = anchor_rec.candidate.t_start_unix
            extra["exclude_event_ids"] = [anchor_rec.event_id]
        sql.append(("events", *self.repo.query_sql(eq, self.run_id, **extra)))
        records = self.repo.query_events(eq, self.run_id, **extra)
        total = self.repo.count_events(eq, self.run_id, **extra)
        if not records:  # 3. no rows: answer in Python, no model
            return self._no_records(query, parsed, sql, 0, [self._why_empty(parsed)])

        if parsed.visual:
            notes.append("Visual details are not in the records; the model descriptions below are stored model "
                         "output, shown with their verifier verdict. Asking the Reasoner on demand is not built.")
        all_recs = ([anchor_rec] if anchor_rec else []) + records
        draft = self._template(parsed, anchor_rec, records, total, notes)  # 4. compose
        allowed = self._allowed(all_recs, parsed, total, len(records))
        ok, why = self._check(draft, all_recs, allowed)
        if not ok:  # the template is ours: a failure here is a bug, never shipped silently
            raise AssertionError(f"template failed its own grounding check: {why}")
        text, source, model_called, fallback = draft, AnswerSource.TEMPLATE, False, None
        if self.phraser is not None:
            model_called = True
            try:
                phrased = self.phraser.phrase(query.text, self._facts(all_recs), draft)
            except Exception as exc:  # noqa: BLE001 - any phraser failure falls back to the template
                phrased, fallback = None, f"phraser failed ({type(exc).__name__})"
            if phrased is not None:
                ok, why = self._check(phrased, all_recs, allowed)  # 5. check
                if ok:
                    text, source = phrased, AnswerSource.LLM_GROUNDED
                else:
                    fallback = f"phrased answer rejected: {why}"
        cited = self._cited(text, all_recs)
        retrieved = [r.event_id for r in all_recs]
        evidence = list({ev.evidence_id: ev for r in all_recs for ev in r.candidate.evidence}.values())
        resp = ChatResponse(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.CHATBOT,
                            query_id=query.message_id, answer_text=text[:8000], answer_source=source,
                            retrieved_event_ids=retrieved, cited_event_ids=cited, evidence=evidence)  # 6. respond
        return ChatTurn(resp, parsed, self.run_id, sql, all_recs, total, model_called,
                        getattr(self.phraser, "name", None), fallback, notes)

    # ------------------------------------------------------------------ pieces
    def _event_query(self, p: ParsedQuestion) -> tuple[EventQuery, dict]:
        eq = EventQuery(t_from_unix=None if p.t_from_s is None else self.t0 + p.t_from_s,
                        t_to_unix=None if p.t_to_s is None else self.t0 + p.t_to_s,
                        camera_ids=p.camera_ids, event_types=p.event_types, object_label=p.object_label,
                        limit=self.limit)
        extra: dict = {}
        if p.track_ids:
            extra["track_ids"] = p.track_ids
        if p.zone_id:
            extra["zone_id"] = p.zone_id
        return eq, extra

    def _why_empty(self, p: ParsedQuestion) -> str:
        """Which filter has nothing behind it, stated from what the records hold."""
        v = self.vocab
        missing = [c for c in (p.camera_ids or []) if c not in v.cameras]
        if missing:
            return f"{', '.join(missing)} has no records in this run"
        if p.object_label and p.object_label not in v.labels:
            return f"no track in this run has the label '{p.object_label}'"
        if p.event_types and not {t.value for t in p.event_types} & set(v.event_types):
            return "no " + " or ".join(_TYPE_TEXT[t] for t in p.event_types) + " events were recorded in this run"
        if v.span_s is not None and ((p.t_from_s is not None and p.t_from_s > v.span_s[1])
                                     or (p.t_to_s is not None and p.t_to_s < v.span_s[0])):
            return "the requested time is outside the recorded span"
        return "no stored event matches all of the filters together"

    def _run_facts_line(self) -> str:
        v = self.vocab
        span = "no observations" if v.span_s is None else f"{_s(v.span_s[0])} to {_s(v.span_s[1])}"
        types = ", ".join(t.replace("_", " ") for t in v.event_types) or "none"
        return (f"Run {self.run_id} ({self.playback_mode} mode) covers {span} on {', '.join(v.cameras) or 'no cameras'}; "
                f"event types recorded: {types}.")

    def _no_records(self, query: ChatQuery, parsed: ParsedQuestion, sql, total, reasons: list[str]) -> ChatTurn:
        text = "No records match: " + "; ".join(reasons) + ". " + self._run_facts_line()
        resp = ChatResponse(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.CHATBOT,
                            query_id=query.message_id, answer_text=text, answer_source=AnswerSource.NO_RECORDS)
        return ChatTurn(resp, parsed, self.run_id, sql, [], total, False, None, None, [])

    def _rel(self, t: float) -> str:
        return _s(t - self.t0)

    def _line(self, r: EventRecord) -> str:
        c = r.candidate
        span = self._rel(c.t_start_unix) if c.t_start_unix == c.t_end_unix else \
            f"{self._rel(c.t_start_unix)} to {self._rel(c.t_end_unix)}"
        bits = [span, _TYPE_TEXT[c.event_type], ", ".join(c.camera_ids)]
        if c.object_ids:
            bits.append("track " + ", ".join(c.object_ids))
        if c.zone_id:
            bits.append(f"zone {c.zone_id}")
        bits.append(_STATUS_TEXT[r.status.value])
        ev = c.evidence[0]
        if ev.frame_index is not None:
            bits.append(f"evidence {ev.camera_id} frame {ev.frame_index}")
        line = "- " + " · ".join(bits) + f" [e:{r.event_id[:8]}]"
        if c.identity_status is not None:
            line += f" (identity {c.identity_status.value})"
        rs = r.reasoning
        if rs is not None and rs.error is None and rs.description:
            verdict = r.verification.verdict.value if r.verification is not None else "not verified"
            line += f"\n  model {rs.model} ({rs.backend.value}) described it as: \"{rs.description}\" (verifier: {verdict})"
        return line

    def _template(self, p: ParsedQuestion, anchor: EventRecord | None, recs: list[EventRecord], total: int,
                  notes: list[str]) -> str:
        what = []
        if p.event_types:
            what.append(" or ".join(_TYPE_TEXT[t] for t in p.event_types))
        noun = "event" if total == 1 else "events"
        head = f"{total} {' '.join(what) + ' ' if what else ''}{noun}"
        if p.object_label:
            head += f" involving a {p.object_label} track"
        if p.track_ids:
            head += " involving " + ", ".join(p.track_ids)
        if p.zone_id:
            head += f" in zone {p.zone_id}"
        if p.camera_ids:
            head += " on " + ", ".join(p.camera_ids)
        if p.t_from_s is not None and p.t_to_s is not None:
            head += f" between {_s(p.t_from_s)} and {_s(p.t_to_s)}" if p.t_from_s != p.t_to_s else f" at {_s(p.t_from_s)}"
        elif p.t_from_s is not None:
            head += f" from {_s(p.t_from_s)}"
        elif p.t_to_s is not None:
            head += f" up to {_s(p.t_to_s)}"
        if anchor is not None:
            head += (f" after the {_TYPE_TEXT[anchor.candidate.event_type]} at {self._rel(anchor.candidate.t_start_unix)}"
                     f" on {anchor.candidate.camera_id} [e:{anchor.event_id[:8]}]")
        head += f" in run {self.run_id} ({self.playback_mode} mode)."
        if len(recs) < total:
            head += f" Showing the first {len(recs)} by start time."
        lines = [head] + [self._line(r) for r in recs]
        lines += [f"Note: {n}" for n in notes]
        return "\n".join(lines)

    def _facts(self, recs: list[EventRecord]) -> str:
        return "\n".join(self._line(r) for r in recs)

    def _allowed(self, recs: list[EventRecord], p: ParsedQuestion, total: int,
                 shown: int) -> tuple[set[str], set[str]]:
        """Numbers and camera ids that may appear in an answer: those in the retrieved rows (as rendered and as
        stored text) and in the question. Not the run-wide facts: a camera or time that exists in the run but in no
        retrieved row is not evidence for this answer."""
        texts = [self._facts(recs), self._template(p, None, recs, len(recs), []), p.text,
                 *(r.candidate.reason for r in recs)]
        nums = {n for t in texts for n in re.findall(r"\d+(?:\.\d+)?", t)}
        nums |= {str(len(recs)), str(total), str(shown)}
        cams = {c for t in texts for c in re.findall(r"Camera_\d{4}", t)}
        return nums, cams

    @staticmethod
    def _cited(text: str, recs: list[EventRecord]) -> list[str]:
        out = []
        for short in re.findall(r"\[e:([0-9a-f]{8})\]", text):
            for r in recs:
                if r.event_id.startswith(short) and r.event_id not in out:
                    out.append(r.event_id)
        return out

    def _check(self, text: str, recs: list[EventRecord], allowed: tuple[set[str], set[str]]) -> tuple[bool, str]:
        shorts = re.findall(r"\[e:([0-9a-f]{8})\]", text)
        if not shorts:
            return False, "no event cited"
        ids = {r.event_id[:8] for r in recs}
        bad = [s for s in shorts if s not in ids]
        if bad:
            return False, f"cites events not retrieved: {', '.join(bad)}"
        body = re.sub(r"\[e:[0-9a-f]{8}\]", " ", text)
        nums, cams = allowed
        stray = [n for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"Camera_\d{4}(?::\d+)?", " ", body)) if n not in nums]
        if stray:
            return False, f"numbers not in the records: {', '.join(sorted(set(stray)))}"
        stray_c = [c for c in re.findall(r"Camera_\d{4}", body) if c not in cams]
        if stray_c:
            return False, f"cameras not in the records: {', '.join(sorted(set(stray_c)))}"
        return True, ""


# ============================================================================ optional phraser

class GeminiPhraser:
    """Rewords the template with Gemini (text only). Used only when a cloud key is configured; every answer it
    writes still passes GroundedChatbot's post-check or is discarded. The key travels only in a header."""

    name = "gemini"

    def __init__(self, model: str, api_key, timeout_s: float, base_url: str | None = None):  # type: ignore[no-untyped-def]
        import httpx

        from services.vlm_service import GEMINI_BASE_URL

        self.model = model
        self.timeout_s = timeout_s
        self._client = httpx.Client(base_url=(base_url or GEMINI_BASE_URL).rstrip("/"),
                                    headers={"x-goog-api-key": api_key.get_secret_value()})

    def __repr__(self) -> str:
        return f"GeminiPhraser(model={self.model!r})"

    def phrase(self, question: str, facts: str, draft: str) -> str:
        system = ("You rewrite a factual answer about warehouse camera events in plain English. Use ONLY the facts "
                  "given. Keep every [e:xxxxxxxx] citation next to the fact it supports. Do not add numbers, times, "
                  "cameras, identities or descriptions that are not in the facts. Identity across cameras is "
                  "tentative; never say two tracks are the same person.")
        user = f"Question: {question}\n\nFacts (one event per line):\n{facts}\n\nDraft answer:\n{draft}\n\nRewrite the draft."
        r = self._client.post(f"/models/{self.model}:generateContent", timeout=self.timeout_s, json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": 1024}})
        r.raise_for_status()
        return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"]).strip()


def make_phraser(settings) -> Phraser | None:  # type: ignore[no-untyped-def]
    """Gemini when VS_VLM_CLOUD_PROVIDER=gemini and a key is set; otherwise None (template answers)."""
    if settings.vlm_cloud_provider == "gemini" and settings.vlm_cloud_api_key is not None and settings.vlm_cloud_model:
        return GeminiPhraser(settings.vlm_cloud_model, settings.vlm_cloud_api_key, settings.vlm_cloud_timeout_s)
    return None
