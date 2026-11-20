"""Typed inter-agent messages (rule 3).

Every message subclasses `Message`, which carries:

    message_id       32-hex uuid4, generated if not supplied
    camera_id        the camera the content is about, or GLOBAL_CAMERA_ID
    timestamp_unix   SCENE time: t0_unix + media position. Not wall time.
    emitted_at_unix  WALL time the message object was created (a timestamp, not for durations)
    emitted_at_perf  time.perf_counter() when created: use differences of this for every duration
    source_agent     AgentName of the producer

All models are frozen (immutable after construction) and reject unknown
fields. Cross-field invariants are checked by validators, so a malformed
payload raises pydantic.ValidationError at construction time and never
reaches a queue.

Value objects (BoundingBox, EvidenceRef, Claim, ClaimCheck, RoutingInputs,
RoutingContext, TrackFacts, EventQuery) are not messages. They are always
embedded in a message or passed as a function argument, never sent on the
bus alone, so they do not carry an envelope.
"""

from __future__ import annotations

import math
import time
import uuid
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.events import (
    ZONE_EVENT_TYPES,
    AgentName,
    AgentState,
    AnswerSource,
    BackendKind,
    ClaimKind,
    EventStatus,
    EventType,
    EvidenceKind,
    IdentityStatus,
    LoopSide,
    RouteChoice,
    TrackState,
    UncertaintyLevel,
    VerificationVerdict,
)

GLOBAL_CAMERA_ID = "global"
"""camera_id for messages not bound to one camera (chat, router status).
Multi-camera events use their primary camera here and list all cameras in
camera_ids."""

# Timestamps must lie after 2000-01-01 and be finite. This catches the
# common bug of passing media seconds (e.g. 12.3) where unix time belongs.
_MIN_UNIX = 946_684_800.0

CameraId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")]
HexId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
UnixTime = Annotated[float, Field(ge=_MIN_UNIX, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
NonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
TrackId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_\-]{1,64}:\d+$")]
"""Per-camera track id: '<camera_id>:<tracker integer id>', e.g. 'Camera_0000:17'."""

_TIME_EPS = 1e-6


def new_id() -> str:
    return uuid.uuid4().hex


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


# --------------------------------------------------------------------------
# Value objects
# --------------------------------------------------------------------------


class BoundingBox(_Frozen):
    """Axis-aligned box in pixels of the working resolution (1280x720)."""

    x1: NonNegFloat
    y1: NonNegFloat
    x2: NonNegFloat
    y2: NonNegFloat

    @model_validator(mode="after")
    def _ordered(self) -> BoundingBox:
        if not (self.x2 > self.x1 and self.y2 > self.y1):
            raise ValueError("bounding box requires x2 > x1 and y2 > y1")
        return self

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground contact point, the input to homography projection."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


class EvidenceRef(_Frozen):
    """Pointer to pixels that support a claim (rule 4).

    For prerecorded sources a FRAME or CLIP ref points into the source
    video by frame index and is materialised on demand by the slow loop.
    The fast loop therefore never encodes or writes images.
    """

    evidence_id: HexId = Field(default_factory=new_id)
    kind: EvidenceKind
    camera_id: CameraId
    uri: str = Field(min_length=1, description="Repo-relative path of the video or image file")
    frame_index: int | None = Field(default=None, ge=0, description="FRAME: the frame; CLIP: first frame")
    frame_end_index: int | None = Field(default=None, ge=0, description="CLIP only: last frame, inclusive")
    t_start_unix: UnixTime
    t_end_unix: UnixTime

    @model_validator(mode="after")
    def _shape(self) -> EvidenceRef:
        if self.t_end_unix < self.t_start_unix:
            raise ValueError("t_end_unix must be >= t_start_unix")
        if self.kind is EvidenceKind.FRAME:
            if self.frame_index is None or self.frame_end_index is not None:
                raise ValueError("FRAME evidence needs frame_index and no frame_end_index")
            if not math.isclose(self.t_start_unix, self.t_end_unix, abs_tol=_TIME_EPS):
                raise ValueError("FRAME evidence is instantaneous: t_start_unix == t_end_unix")
        elif self.kind is EvidenceKind.CLIP:
            if self.frame_index is None or self.frame_end_index is None:
                raise ValueError("CLIP evidence needs frame_index and frame_end_index")
            if self.frame_end_index <= self.frame_index:
                raise ValueError("CLIP evidence needs frame_end_index > frame_index")
        return self


class Claim(_Frozen):
    """One statement from the Reasoner, labelled as observation or inference.

    The checkable fields (object_label, track_id, count, t_unix) are what
    the Verifier compares against recorded tracks. An observation with none
    of them filled cannot be checked and will be marked uncertain.
    """

    kind: ClaimKind
    text: str = Field(min_length=1, max_length=2000)
    camera_id: CameraId | None = None
    t_unix: UnixTime | None = None
    object_label: str | None = Field(default=None, min_length=1, max_length=64)
    track_id: TrackId | None = None
    count: int | None = Field(default=None, ge=0)


class ClaimCheck(_Frozen):
    claim_index: int = Field(ge=0)
    verdict: VerificationVerdict
    basis: str = Field(min_length=1, description="What the claim was compared against, in words")
    checked_refs: list[str] = Field(default_factory=list, description="Track ids / evidence ids consulted")


class RoutingInputs(_Frozen):
    """Snapshot of everything the Router looked at, stored with its decision."""

    complexity: Probability
    trigger_confidence: Probability
    local_available: bool
    cloud_available: bool
    local_queue_depth: int = Field(ge=0)
    cloud_calls_remaining: int | None = Field(default=None, ge=0, description="None = no call cap configured")
    budget_remaining_usd: NonNegFloat | None = Field(default=None, description="None = no cost cap configured")
    candidate_age_s: NonNegFloat = Field(description="Scene-time age of the candidate when routed")


class RoutingContext(_Frozen):
    """Live system state handed to RouterAgent.decide(). Not persisted itself.
    Its relevant parts are copied into RoutingInputs."""

    now_scene_unix: UnixTime
    local_available: bool
    cloud_available: bool
    local_queue_depth: int = Field(ge=0)
    reasoner_queue_free: int = Field(ge=0)
    cloud_calls_remaining: int | None = Field(default=None, ge=0)
    budget_remaining_usd: NonNegFloat | None = None


class EventQuery(_Frozen):
    """Structured retrieval filter used by Memory and the chatbot."""

    t_from_unix: UnixTime | None = None
    t_to_unix: UnixTime | None = None
    camera_ids: list[CameraId] | None = None
    event_types: list[EventType] | None = None
    object_label: str | None = None
    event_ids: list[HexId] | None = None
    limit: int = Field(default=20, ge=1, le=200)

    @model_validator(mode="after")
    def _range(self) -> EventQuery:
        if self.t_from_unix is not None and self.t_to_unix is not None and self.t_to_unix < self.t_from_unix:
            raise ValueError("t_to_unix must be >= t_from_unix")
        return self


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------


class Message(_Frozen):
    """Base envelope carried by every bus message."""

    schema_version: Literal[1] = 1
    message_id: HexId = Field(default_factory=new_id)
    camera_id: CameraId
    timestamp_unix: UnixTime
    emitted_at_unix: UnixTime = Field(default_factory=time.time)
    # Durations come from perf_counter, never from time.time(), which ticks about every 15.6 ms on Windows
    # (CLAUDE.md, Measurement). perf_counter has an arbitrary origin per process: only differences between
    # messages created in the same process are meaningful.
    emitted_at_perf: float = Field(default_factory=time.perf_counter)
    source_agent: AgentName


def _require_source(msg: Message, *allowed: AgentName) -> None:
    if msg.source_agent not in allowed:
        names = ", ".join(a.value for a in allowed)
        raise ValueError(f"{type(msg).__name__} must come from {names}, got {msg.source_agent.value}")


def _check_identity(status: IdentityStatus | None, validation_ref: str | None, *, required: bool) -> None:
    """Rule 6: VALIDATED needs a ground-truth reference; otherwise TENTATIVE."""
    if required and status is None:
        raise ValueError("identity_status is required for cross-camera content")
    if status is IdentityStatus.VALIDATED and not validation_ref:
        raise ValueError("identity_status=validated requires validation_ref (ground truth with global ids)")
    if status is not IdentityStatus.VALIDATED and validation_ref:
        raise ValueError("validation_ref is only meaningful with identity_status=validated")


# --------------------------------------------------------------------------
# Perception
# --------------------------------------------------------------------------


class ObjectDetection(Message):
    frame_index: int = Field(ge=0)
    bbox: BoundingBox
    label: str = Field(min_length=1, max_length=64)
    class_id: int = Field(ge=0)
    confidence: Probability

    @model_validator(mode="after")
    def _src(self) -> ObjectDetection:
        _require_source(self, AgentName.PERCEPTION)
        return self


class ObjectTrack(Message):
    """State of one per-camera track at timestamp_unix."""

    track_id: TrackId
    label: str = Field(min_length=1, max_length=64)
    bbox: BoundingBox
    confidence: Probability
    state: TrackState
    first_seen_unix: UnixTime
    hits: int = Field(ge=1, description="Frames in which this track was matched to a detection")

    @model_validator(mode="after")
    def _consistent(self) -> ObjectTrack:
        _require_source(self, AgentName.PERCEPTION)
        if not self.track_id.startswith(f"{self.camera_id}:"):
            raise ValueError("track_id must be prefixed with its camera_id")
        if self.first_seen_unix > self.timestamp_unix + _TIME_EPS:
            raise ValueError("first_seen_unix cannot be after timestamp_unix")
        return self


class FrameObservation(Message):
    """Detections for one decoded frame, plus a reference to the frame itself."""

    frame_index: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    ingest_wall_unix: UnixTime = Field(description="Wall time the frame left the decoder; latency origin")
    detections: list[ObjectDetection] = Field(default_factory=list)
    evidence: EvidenceRef

    @model_validator(mode="after")
    def _consistent(self) -> FrameObservation:
        _require_source(self, AgentName.PERCEPTION)
        for d in self.detections:
            if d.camera_id != self.camera_id or d.frame_index != self.frame_index:
                raise ValueError("detection camera_id/frame_index must match the frame")
            if not math.isclose(d.timestamp_unix, self.timestamp_unix, abs_tol=_TIME_EPS):
                raise ValueError("detection timestamp must match the frame")
        ev = self.evidence
        if ev.kind is not EvidenceKind.FRAME or ev.camera_id != self.camera_id or ev.frame_index != self.frame_index:
            raise ValueError("frame evidence must be a FRAME ref to this camera and frame_index")
        return self


class SceneState(Message):
    """Perception's output per camera per processed frame: the frame plus
    the tracker's view of it. Consumed by Trigger (fast) and Memory (slow)."""

    frame: FrameObservation
    tracks: list[ObjectTrack] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> SceneState:
        _require_source(self, AgentName.PERCEPTION)
        if self.frame.camera_id != self.camera_id:
            raise ValueError("frame camera_id must match")
        if not math.isclose(self.frame.timestamp_unix, self.timestamp_unix, abs_tol=_TIME_EPS):
            raise ValueError("frame timestamp must match")
        seen: set[str] = set()
        for t in self.tracks:
            if t.camera_id != self.camera_id:
                raise ValueError("all tracks must belong to this camera")
            if t.track_id in seen:
                raise ValueError(f"duplicate track_id {t.track_id}")
            seen.add(t.track_id)
        return self

    def counts_by_label(self, *, active_only: bool = True) -> dict[str, int]:
        return dict(
            Counter(t.label for t in self.tracks if not active_only or t.state is TrackState.ACTIVE)
        )


# --------------------------------------------------------------------------
# Trigger and events
# --------------------------------------------------------------------------


class EventCandidate(Message):
    """Something the Trigger thinks may matter, with the reason it fired.

    timestamp_unix is the scene time at which the rule fired, which is
    >= t_end_unix. The event interval [t_start_unix, t_end_unix] is what
    gets scored (docs/TESTING.md).
    """

    event_type: EventType
    trigger_rule: str = Field(pattern=r"^[a-z][a-z0-9_.]{1,63}$")
    reason: str = Field(min_length=1, max_length=500)
    t_start_unix: UnixTime
    t_end_unix: UnixTime
    camera_ids: list[CameraId] = Field(min_length=1)
    object_ids: list[TrackId] = Field(default_factory=list)
    zone_id: str | None = Field(default=None, min_length=1, max_length=64)
    evidence: list[EvidenceRef] = Field(min_length=1)
    trigger_confidence: Probability
    priority: int = Field(default=5, ge=0, le=9, description="0 = most urgent")
    supporting_values: dict[str, float] = Field(
        default_factory=dict, description="Numbers the rule used, e.g. dwell_s, displacement_px"
    )
    identity_status: IdentityStatus | None = None
    validation_ref: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> EventCandidate:
        _require_source(self, AgentName.TRIGGER)
        if self.t_end_unix < self.t_start_unix:
            raise ValueError("t_end_unix must be >= t_start_unix")
        if self.t_end_unix > self.timestamp_unix + _TIME_EPS:
            raise ValueError("a candidate cannot describe the future: t_end_unix <= timestamp_unix")
        if self.camera_id not in self.camera_ids:
            raise ValueError("camera_id (primary camera) must be in camera_ids")
        if len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError("camera_ids must be unique")
        if self.event_type in ZONE_EVENT_TYPES and self.zone_id is None:
            raise ValueError(f"{self.event_type.value} requires zone_id")
        cross = self.event_type is EventType.CROSS_CAMERA_MOVEMENT
        if cross and len(self.camera_ids) < 2:
            raise ValueError("cross_camera_movement requires at least two camera_ids")
        _check_identity(self.identity_status, self.validation_ref, required=cross)
        for ev in self.evidence:
            if ev.camera_id not in self.camera_ids:
                raise ValueError("evidence camera must be one of camera_ids")
        for oid in self.object_ids:
            if oid.split(":", 1)[0] not in self.camera_ids:
                raise ValueError(f"object {oid} belongs to a camera not in camera_ids")
        return self


class RoutingDecision(Message):
    event_id: HexId
    route: RouteChoice
    reason_code: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    reason: str = Field(min_length=1, max_length=500)
    inputs: RoutingInputs
    fallback_from: RouteChoice | None = Field(default=None, description="Set when this decision replaces a failed route")
    retry_after_s: NonNegFloat | None = Field(default=None, description="MORE_EVIDENCE only")

    @model_validator(mode="after")
    def _consistent(self) -> RoutingDecision:
        _require_source(self, AgentName.ROUTER)
        if (self.route is RouteChoice.MORE_EVIDENCE) != (self.retry_after_s is not None):
            raise ValueError("retry_after_s is required for, and only for, MORE_EVIDENCE")
        if self.fallback_from is not None and self.fallback_from == self.route:
            raise ValueError("fallback_from must differ from route")
        return self


class ReasoningRequest(Message):
    event_id: HexId
    routing_decision_id: HexId
    backend: BackendKind
    evidence: list[EvidenceRef] = Field(min_length=1, max_length=8)
    prompt_id: str = Field(pattern=r"^[a-z][a-z0-9_.]{1,63}$")
    question: str = Field(min_length=1, max_length=2000)
    context_facts: list[str] = Field(
        default_factory=list, max_length=50, description="Deterministic facts from tracks, given to the VLM as context"
    )
    deadline_unix: UnixTime = Field(description="WALL time after which the result is no longer wanted")

    @model_validator(mode="after")
    def _src(self) -> ReasoningRequest:
        _require_source(self, AgentName.ROUTER)
        return self


class ReasoningResult(Message):
    """Reasoner output. raw_text is kept verbatim and never edited.

    The model is frozen, the SQLite row is protected by an UPDATE-abort
    trigger, and VerificationResult only references this result by id.
    Together those make "never edit the reasoning" structural (section 5).
    """

    request_id: HexId
    event_id: HexId
    backend: BackendKind
    model: str = Field(min_length=1, max_length=128)
    raw_text: str = Field(max_length=20_000)
    description: str | None = Field(default=None, max_length=4000)
    claims: list[Claim] = Field(default_factory=list, max_length=50)
    uncertainty: UncertaintyLevel
    confidence: Probability | None = Field(
        default=None, description="The model's own confidence in its description, 0-1. None = the model gave none "
                                  "(or the call failed); never defaulted (rule 8)")
    evidence: list[EvidenceRef] = Field(min_length=1, description="What was actually sent to the model")
    latency_ms: NonNegFloat | None = Field(default=None, description="None means not measured")
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: NonNegFloat | None = Field(default=None, description="None means not measured")
    error: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _consistent(self) -> ReasoningResult:
        _require_source(self, AgentName.REASONER)
        if self.error is not None:
            if self.claims or self.uncertainty is not UncertaintyLevel.INSUFFICIENT_EVIDENCE:
                raise ValueError("a failed result has no claims and uncertainty=insufficient_evidence")
        elif self.uncertainty is UncertaintyLevel.CONFIDENT and not any(
            c.kind is ClaimKind.OBSERVATION for c in self.claims
        ):
            raise ValueError("uncertainty=confident requires at least one observation claim")
        return self


class VerificationResult(Message):
    """Verifier output. References the reasoning by id and never copies or
    alters its text."""

    reasoning_result_id: HexId
    event_id: HexId
    verdict: VerificationVerdict
    checks: list[ClaimCheck] = Field(default_factory=list)
    checked_against: list[str] = Field(default_factory=list, description="Track/evidence ids consulted overall")

    @model_validator(mode="after")
    def _consistent(self) -> VerificationResult:
        _require_source(self, AgentName.VERIFIER)
        idx = [c.claim_index for c in self.checks]
        if len(set(idx)) != len(idx):
            raise ValueError("each claim is checked at most once")
        verdicts = {c.verdict for c in self.checks}
        if VerificationVerdict.UNSUPPORTED in verdicts and self.verdict is not VerificationVerdict.UNSUPPORTED:
            raise ValueError("any unsupported claim makes the overall verdict unsupported")
        if not self.checks and self.verdict is not VerificationVerdict.UNCERTAIN:
            raise ValueError("with no checkable claims the verdict must be uncertain")
        return self


class IncidentRecord(Message):
    """Events correlated across cameras. Identity is tentative (rule 6)."""

    incident_id: HexId = Field(default_factory=new_id)
    event_ids: list[HexId] = Field(min_length=2)
    camera_ids: list[CameraId] = Field(min_length=1)
    same_object: bool
    identity_status: IdentityStatus
    validation_ref: str | None = None
    rationale: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def _consistent(self) -> IncidentRecord:
        _require_source(self, AgentName.CORRELATION)
        _check_identity(self.identity_status, self.validation_ref, required=True)
        if len(set(self.event_ids)) != len(self.event_ids):
            raise ValueError("event_ids must be unique")
        return self


class EventRecord(Message):
    """The stored event as Memory holds it. Each stage's output stays a
    separate field: the reasoning and the verification are never merged."""

    event_id: HexId
    status: EventStatus
    candidate: EventCandidate
    routing: RoutingDecision | None = None
    reasoning: ReasoningResult | None = None
    verification: VerificationResult | None = None
    incident_id: HexId | None = None

    @model_validator(mode="after")
    def _consistent(self) -> EventRecord:
        _require_source(self, AgentName.MEMORY)
        if self.event_id != self.candidate.message_id:
            raise ValueError("event_id is the candidate's message_id")
        if self.camera_id != self.candidate.camera_id:
            raise ValueError("camera_id must match the candidate")
        for part in (self.routing, self.reasoning, self.verification):
            if part is not None and part.event_id != self.event_id:
                raise ValueError(f"{type(part).__name__}.event_id does not match")
        if self.verification is not None:
            if self.reasoning is None or self.verification.reasoning_result_id != self.reasoning.message_id:
                raise ValueError("verification must reference this record's reasoning")
        if self.status is EventStatus.VERIFIED and self.verification is None:
            raise ValueError("status=verified requires a verification")
        if self.status is EventStatus.REASONED and self.reasoning is None:
            raise ValueError("status=reasoned requires a reasoning result")
        return self

    @property
    def evidence(self) -> list[EvidenceRef]:
        return list(self.candidate.evidence)


class TrackFacts(_Frozen):
    """What actually exists in a time window. Memory produces it, the Verifier
    consumes it."""

    camera_ids: list[CameraId] = Field(min_length=1)
    t_start_unix: UnixTime
    t_end_unix: UnixTime
    tracks: list[ObjectTrack] = Field(default_factory=list, description="Track snapshots within the window")
    evidence_ids: list[HexId] = Field(default_factory=list, description="Evidence that exists on record")

    @field_validator("t_end_unix")
    @classmethod
    def _order(cls, v: float, info) -> float:  # type: ignore[no-untyped-def]
        start = info.data.get("t_start_unix")
        if start is not None and v < start:
            raise ValueError("t_end_unix must be >= t_start_unix")
        return v


# --------------------------------------------------------------------------
# Operations and chat
# --------------------------------------------------------------------------


class AgentStatus(Message):
    """Heartbeat. A metric that was not collected is None, never 0 (rule 8)."""

    agent: AgentName
    loop: LoopSide
    state: AgentState
    detail: str = Field(default="", max_length=500)
    counters: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    metrics: dict[str, float | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> AgentStatus:
        if self.agent != self.source_agent:
            raise ValueError("agent must equal source_agent")
        for k, v in self.metrics.items():
            if v is not None and not math.isfinite(v):
                raise ValueError(f"metric {k} must be finite or None")
        return self


class ChatQuery(Message):
    text: str = Field(min_length=1, max_length=2000)
    filters: EventQuery = Field(default_factory=EventQuery)

    @model_validator(mode="after")
    def _src(self) -> ChatQuery:
        _require_source(self, AgentName.DASHBOARD, AgentName.CHATBOT)
        return self


class ChatResponse(Message):
    """Rule 5 at the schema level. Answers can cite only retrieved records.
    The records and evidence are copied from the database, not from model
    output."""

    query_id: HexId
    answer_text: str = Field(min_length=1, max_length=8000)
    answer_source: AnswerSource
    retrieved_event_ids: list[HexId] = Field(default_factory=list)
    cited_event_ids: list[HexId] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _grounded(self) -> ChatResponse:
        _require_source(self, AgentName.CHATBOT)
        retrieved = set(self.retrieved_event_ids)
        if not set(self.cited_event_ids) <= retrieved:
            raise ValueError("cited_event_ids must be a subset of retrieved_event_ids")
        if self.answer_source is AnswerSource.NO_RECORDS:
            if retrieved or self.cited_event_ids or self.evidence:
                raise ValueError("no_records answers carry no records, citations or evidence")
        else:
            if not retrieved:
                raise ValueError(f"{self.answer_source.value} answers require retrieved records")
            if not self.cited_event_ids:
                raise ValueError(f"{self.answer_source.value} answers must cite at least one record")
        return self


ALL_MESSAGE_TYPES: tuple[type[Message], ...] = (
    FrameObservation,
    ObjectDetection,
    ObjectTrack,
    SceneState,
    EventCandidate,
    EventRecord,
    ReasoningRequest,
    ReasoningResult,
    VerificationResult,
    AgentStatus,
    RoutingDecision,
    ChatQuery,
    ChatResponse,
    IncidentRecord,
)
