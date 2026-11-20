"""Rule 3: typed messages validate on construction and reject malformed payloads."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.events import (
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
from models.messages import (
    ALL_MESSAGE_TYPES,
    AgentStatus,
    BoundingBox,
    ChatQuery,
    ChatResponse,
    Claim,
    ClaimCheck,
    EventCandidate,
    EventRecord,
    EvidenceRef,
    FrameObservation,
    IncidentRecord,
    Message,
    ObjectDetection,
    ObjectTrack,
    ReasoningResult,
    RoutingDecision,
    RoutingInputs,
    SceneState,
    VerificationResult,
    new_id,
)

T0 = 1_767_225_600.0
CAM = "Camera_0000"
CAM2 = "Camera_0001"


def frame_ref(cam: str = CAM, idx: int = 30) -> EvidenceRef:
    t = T0 + idx / 10
    return EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri=f"data/proc/{cam}.mp4", frame_index=idx,
                       t_start_unix=t, t_end_unix=t)


def box() -> BoundingBox:
    return BoundingBox(x1=10, y1=20, x2=110, y2=220)


def detection(idx: int = 30, cam: str = CAM) -> ObjectDetection:
    return ObjectDetection(camera_id=cam, timestamp_unix=T0 + idx / 10, source_agent=AgentName.PERCEPTION,
                           frame_index=idx, bbox=box(), label="person", class_id=0, confidence=0.9)


def track(idx: int = 30, cam: str = CAM, tid: int = 1) -> ObjectTrack:
    return ObjectTrack(camera_id=cam, timestamp_unix=T0 + idx / 10, source_agent=AgentName.PERCEPTION,
                       track_id=f"{cam}:{tid}", label="person", bbox=box(), confidence=0.9,
                       state=TrackState.ACTIVE, first_seen_unix=T0, hits=5)


def frame_obs(idx: int = 30) -> FrameObservation:
    return FrameObservation(camera_id=CAM, timestamp_unix=T0 + idx / 10, source_agent=AgentName.PERCEPTION,
                            frame_index=idx, width=1280, height=720, ingest_wall_unix=T0 + 100,
                            detections=[detection(idx)], evidence=frame_ref(idx=idx))


def candidate(**kw) -> EventCandidate:
    base = dict(camera_id=CAM, timestamp_unix=T0 + 5, source_agent=AgentName.TRIGGER,
                event_type=EventType.OBJECT_APPEARANCE, trigger_rule="track.appearance",
                reason="new person track held for 1.0 s", t_start_unix=T0 + 3, t_end_unix=T0 + 4,
                camera_ids=[CAM], object_ids=[f"{CAM}:1"], evidence=[frame_ref()], trigger_confidence=0.8)
    base.update(kw)
    return EventCandidate(**base)


def reasoning(event_id: str, **kw) -> ReasoningResult:
    base = dict(camera_id=CAM, timestamp_unix=T0 + 5, source_agent=AgentName.REASONER, request_id=new_id(),
                event_id=event_id, backend=BackendKind.LOCAL, model="qwen2.5vl:3b",
                raw_text='{"claims": []}', claims=[Claim(kind=ClaimKind.OBSERVATION, text="a person", object_label="person")],
                uncertainty=UncertaintyLevel.CONFIDENT, evidence=[frame_ref()])
    base.update(kw)
    return ReasoningResult(**base)


# --------------------------------------------------------------- envelope


def test_every_message_type_has_the_envelope():
    for cls in ALL_MESSAGE_TYPES:
        assert issubclass(cls, Message)
        for f in ("message_id", "camera_id", "timestamp_unix", "source_agent", "emitted_at_unix"):
            assert f in cls.model_fields, f"{cls.__name__} lacks {f}"


def test_message_ids_are_generated_and_unique():
    a, b = detection(), detection()
    assert len(a.message_id) == 32 and a.message_id != b.message_id


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        ObjectDetection(**detection().model_dump(), surprise=1)


def test_messages_are_frozen():
    d = detection()
    with pytest.raises(ValidationError):
        d.confidence = 0.1  # type: ignore[misc]


def test_media_seconds_in_place_of_unix_time_rejected():
    with pytest.raises(ValidationError):
        ObjectDetection(**{**detection().model_dump(), "timestamp_unix": 12.3})


@pytest.mark.parametrize("bad", ["", "cam 0", "a/b", "x" * 65])
def test_bad_camera_id_rejected(bad):
    with pytest.raises(ValidationError):
        ObjectDetection(**{**detection().model_dump(), "camera_id": bad})


def test_wrong_source_agent_rejected():
    with pytest.raises(ValidationError, match="must come from perception"):
        ObjectDetection(**{**detection().model_dump(), "source_agent": AgentName.ROUTER})


def test_json_round_trip():
    c = candidate()
    assert EventCandidate.model_validate_json(c.model_dump_json()) == c


# --------------------------------------------------------- value objects


def test_bbox_must_be_ordered():
    with pytest.raises(ValidationError):
        BoundingBox(x1=50, y1=0, x2=10, y2=10)


@pytest.mark.parametrize("conf", [-0.1, 1.1, float("nan")])
def test_confidence_bounds(conf):
    with pytest.raises(ValidationError):
        ObjectDetection(**{**detection().model_dump(), "confidence": conf})


def test_frame_evidence_shape():
    with pytest.raises(ValidationError):
        EvidenceRef(kind=EvidenceKind.FRAME, camera_id=CAM, uri="x.mp4", t_start_unix=T0, t_end_unix=T0)
    with pytest.raises(ValidationError):
        EvidenceRef(kind=EvidenceKind.CLIP, camera_id=CAM, uri="x.mp4", frame_index=5, frame_end_index=5,
                    t_start_unix=T0, t_end_unix=T0 + 1)


# ------------------------------------------------------------ perception


def test_frame_observation_rejects_detection_from_other_frame():
    with pytest.raises(ValidationError, match="must match the frame"):
        FrameObservation(**{**frame_obs().model_dump(), "detections": [detection(idx=31).model_dump()]})


def test_track_id_must_carry_camera_prefix():
    with pytest.raises(ValidationError, match="prefixed"):
        ObjectTrack(**{**track().model_dump(), "track_id": f"{CAM2}:1"})


def test_scene_state_rejects_duplicate_tracks_and_counts_labels():
    t = track()
    with pytest.raises(ValidationError, match="duplicate"):
        SceneState(camera_id=CAM, timestamp_unix=T0 + 3, source_agent=AgentName.PERCEPTION,
                   frame=frame_obs(), tracks=[t, t])
    s = SceneState(camera_id=CAM, timestamp_unix=T0 + 3, source_agent=AgentName.PERCEPTION, frame=frame_obs(),
                   tracks=[track(tid=1), track(tid=2)])
    assert s.counts_by_label() == {"person": 2}


# ---------------------------------------------------------- events, rule 4 and 6


def test_candidate_requires_evidence():
    with pytest.raises(ValidationError):
        candidate(evidence=[])


def test_zone_events_require_zone_id():
    with pytest.raises(ValidationError, match="requires zone_id"):
        candidate(event_type=EventType.ZONE_ENTRY)
    assert candidate(event_type=EventType.ZONE_ENTRY, zone_id="dock").zone_id == "dock"


def test_candidate_cannot_describe_the_future():
    with pytest.raises(ValidationError, match="future"):
        candidate(t_end_unix=T0 + 9)


def test_cross_camera_identity_is_tentative_without_ground_truth():
    kw = dict(event_type=EventType.CROSS_CAMERA_MOVEMENT, camera_ids=[CAM, CAM2],
              object_ids=[f"{CAM}:1", f"{CAM2}:4"], evidence=[frame_ref(), frame_ref(CAM2)])
    with pytest.raises(ValidationError, match="identity_status is required"):
        candidate(**kw)
    with pytest.raises(ValidationError, match="validation_ref"):
        candidate(**kw, identity_status=IdentityStatus.VALIDATED)
    ok = candidate(**kw, identity_status=IdentityStatus.TENTATIVE)
    assert ok.identity_status is IdentityStatus.TENTATIVE


def test_incident_validated_requires_reference():
    kw = dict(camera_id=CAM, timestamp_unix=T0, source_agent=AgentName.CORRELATION, event_ids=[new_id(), new_id()],
              camera_ids=[CAM, CAM2], same_object=True, rationale="ground positions within 0.5 m")
    with pytest.raises(ValidationError):
        IncidentRecord(**kw, identity_status=IdentityStatus.VALIDATED)
    IncidentRecord(**kw, identity_status=IdentityStatus.TENTATIVE)


def test_evidence_camera_must_be_in_event_cameras():
    with pytest.raises(ValidationError, match="evidence camera"):
        candidate(evidence=[frame_ref(CAM2)])


# ---------------------------------------------------------- routing, reasoning, verification


def inputs() -> RoutingInputs:
    return RoutingInputs(complexity=0.4, trigger_confidence=0.8, local_available=True, cloud_available=False,
                         local_queue_depth=0, candidate_age_s=0.5)


def test_more_evidence_requires_retry_after():
    kw = dict(camera_id=CAM, timestamp_unix=T0, source_agent=AgentName.ROUTER, event_id=new_id(),
              reason_code="low_confidence", reason="need more frames", inputs=inputs())
    with pytest.raises(ValidationError):
        RoutingDecision(**kw, route=RouteChoice.MORE_EVIDENCE)
    RoutingDecision(**kw, route=RouteChoice.MORE_EVIDENCE, retry_after_s=2.0)
    with pytest.raises(ValidationError):
        RoutingDecision(**kw, route=RouteChoice.LOCAL, retry_after_s=2.0)


def test_failed_reasoning_has_no_claims():
    with pytest.raises(ValidationError):
        reasoning(new_id(), error="timeout")
    r = reasoning(new_id(), error="timeout", claims=[], raw_text="",
                  uncertainty=UncertaintyLevel.INSUFFICIENT_EVIDENCE)
    assert r.latency_ms is None  # not measured stays None


def test_confident_reasoning_needs_an_observation():
    with pytest.raises(ValidationError):
        reasoning(new_id(), claims=[Claim(kind=ClaimKind.INFERENCE, text="probably restocking")])


def test_verification_verdict_consistency():
    base = dict(camera_id=CAM, timestamp_unix=T0, source_agent=AgentName.VERIFIER, reasoning_result_id=new_id(),
                event_id=new_id())
    bad = ClaimCheck(claim_index=0, verdict=VerificationVerdict.UNSUPPORTED, basis="no person track in window")
    with pytest.raises(ValidationError):
        VerificationResult(**base, verdict=VerificationVerdict.SUPPORTED, checks=[bad])
    with pytest.raises(ValidationError):
        VerificationResult(**base, verdict=VerificationVerdict.SUPPORTED, checks=[])
    VerificationResult(**base, verdict=VerificationVerdict.UNCERTAIN, checks=[])


def test_event_record_keeps_reasoning_and_verification_separate_and_linked():
    c = candidate()
    r = reasoning(c.message_id)
    check = ClaimCheck(claim_index=0, verdict=VerificationVerdict.SUPPORTED, basis="person track Camera_0000:1")
    v = VerificationResult(camera_id=CAM, timestamp_unix=T0 + 5, source_agent=AgentName.VERIFIER,
                           reasoning_result_id=r.message_id, event_id=c.message_id,
                           verdict=VerificationVerdict.SUPPORTED, checks=[check])
    rec = EventRecord(camera_id=CAM, timestamp_unix=T0 + 5, source_agent=AgentName.MEMORY, event_id=c.message_id,
                      status=EventStatus.VERIFIED, candidate=c, reasoning=r, verification=v)
    assert rec.reasoning.raw_text == r.raw_text and rec.evidence
    other = reasoning(c.message_id)
    with pytest.raises(ValidationError, match="must reference"):
        EventRecord(**{**rec.model_dump(), "reasoning": other.model_dump()})


# ----------------------------------------------------------------- status and chat, rules 5 and 8


def test_status_metric_not_measured_is_none_not_zero():
    s = AgentStatus(camera_id="global", timestamp_unix=T0, source_agent=AgentName.TRIGGER, agent=AgentName.TRIGGER,
                    loop=LoopSide.FAST, state=AgentState.RUNNING, metrics={"latency_ms_p50": None})
    assert s.metrics["latency_ms_p50"] is None
    with pytest.raises(ValidationError):
        AgentStatus(**{**s.model_dump(), "agent": AgentName.ROUTER})


def chat_kw(**kw):
    base = dict(camera_id="global", timestamp_unix=T0, source_agent=AgentName.CHATBOT, query_id=new_id(),
                answer_text="...")
    base.update(kw)
    return base


def test_chat_cannot_cite_unretrieved_records():
    a, b = new_id(), new_id()
    with pytest.raises(ValidationError, match="subset"):
        ChatResponse(**chat_kw(answer_source=AnswerSource.LLM_GROUNDED, retrieved_event_ids=[a], cited_event_ids=[b]))
    ChatResponse(**chat_kw(answer_source=AnswerSource.LLM_GROUNDED, retrieved_event_ids=[a], cited_event_ids=[a]))


def test_chat_no_records_carries_nothing():
    ChatResponse(**chat_kw(answer_source=AnswerSource.NO_RECORDS))
    with pytest.raises(ValidationError):
        ChatResponse(**chat_kw(answer_source=AnswerSource.NO_RECORDS, retrieved_event_ids=[new_id()]))
    with pytest.raises(ValidationError, match="require retrieved"):
        ChatResponse(**chat_kw(answer_source=AnswerSource.TEMPLATE))


def test_chat_query_source():
    ChatQuery(camera_id="global", timestamp_unix=T0, source_agent=AgentName.DASHBOARD, text="who entered the dock?")
    with pytest.raises(ValidationError):
        ChatQuery(camera_id="global", timestamp_unix=T0, source_agent=AgentName.REASONER, text="x")
