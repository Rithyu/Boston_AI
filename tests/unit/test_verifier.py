"""TrackFactVerifier (Review Phase 2 Step 2, D-051): claims checked against recorded tracks, never against text."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.base import VerifierAgent
from agents.verifier_agent import TrackFactVerifier, is_identity_claim, normalise_label
from models.events import AgentName, BackendKind, ClaimKind, TrackState, UncertaintyLevel, VerificationVerdict
from models.messages import BoundingBox, Claim, ObjectTrack, ReasoningResult, TrackFacts, new_id
from services.detector import coco_labels
from tests.unit.test_messages import CAM, CAM2, T0, frame_ref

S, U, Q = VerificationVerdict.SUPPORTED, VerificationVerdict.UNSUPPORTED, VerificationVerdict.UNCERTAIN
LABELS = coco_labels()
WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "weights" / "yolo11n.pt"


def trk(tid: int, t: float, label: str = "person", cam: str = CAM) -> ObjectTrack:
    return ObjectTrack(camera_id=cam, timestamp_unix=T0 + t, source_agent=AgentName.PERCEPTION,
                       track_id=f"{cam}:{tid}", label=label, bbox=BoundingBox(x1=10, y1=20, x2=110, y2=220),
                       confidence=0.9, state=TrackState.ACTIVE, first_seen_unix=T0, hits=5)


def facts(*tracks: ObjectTrack, cams=(CAM,), t0: float = 2.0, t1: float = 4.0) -> TrackFacts:
    return TrackFacts(camera_ids=list(cams), t_start_unix=T0 + t0, t_end_unix=T0 + t1, tracks=list(tracks))


def result(*claims: Claim) -> ReasoningResult:
    obs = any(c.kind is ClaimKind.OBSERVATION for c in claims)
    return ReasoningResult(camera_id=CAM, timestamp_unix=T0 + 3, source_agent=AgentName.REASONER, request_id=new_id(),
                           event_id=new_id(), backend=BackendKind.CLOUD, model="gemini-test", raw_text="verbatim text",
                           claims=list(claims), uncertainty=UncertaintyLevel.CONFIDENT if obs else UncertaintyLevel.UNCERTAIN,
                           evidence=[frame_ref(idx=30)])


def obs(text: str = "x", **kw) -> Claim:
    return Claim(kind=ClaimKind.OBSERVATION, text=text, camera_id=kw.pop("camera_id", CAM), **kw)


TWO_PEOPLE = (trk(1, 2.0), trk(2, 2.0), trk(1, 2.2), trk(2, 2.2), trk(1, 2.4))


def check(claim: Claim, f: TrackFacts | None = None):
    v = TrackFactVerifier(LABELS).verify(result(claim), f or facts(*TWO_PEOPLE))
    return v, v.checks[0]


def test_is_a_verifier_agent():
    assert isinstance(TrackFactVerifier(LABELS), VerifierAgent)
    with pytest.raises(ValueError):
        TrackFactVerifier([])


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="yolo11n.pt not on disk")
def test_coco_labels_equal_the_real_detector_classes():
    from services.detector import YoloDetector

    assert list(YoloDetector(WEIGHTS).labels) == LABELS


def test_label_present_is_supported():
    v, c = check(obs(object_label="worker"))
    assert c.verdict is S and v.verdict is S
    assert c.checked_refs == [f"{CAM}:1", f"{CAM}:2"]


def test_detector_class_with_no_track_is_unsupported():
    v, c = check(obs("a truck by the racks", object_label="truck"))
    assert c.verdict is U and v.verdict is U
    assert "no truck track" in c.basis


def test_forklift_with_no_forklift_track_is_never_supported():
    """'forklift' is not a COCO class: no track can exist, so absence proves nothing (uncertain, not unsupported)."""
    v, c = check(obs("a forklift", object_label="forklift"))
    assert c.verdict is Q and v.verdict is Q
    assert "no class 'forklift'" in c.basis


def test_label_must_be_on_the_claimed_camera():
    f = facts(trk(1, 2.0, "person", CAM2), cams=(CAM, CAM2))
    _, c = check(obs(object_label="person", camera_id=CAM), f)
    assert c.verdict is U


def test_camera_outside_the_evidence_is_unsupported():
    _, c = check(obs(object_label="person", camera_id="Camera_0003"))
    assert c.verdict is U and "not among the evidence cameras" in c.basis


def test_time_outside_the_window_is_unsupported():
    _, c = check(obs(object_label="person", t_unix=T0 + 9.0))
    assert c.verdict is U and "outside the evidence window" in c.basis


def test_count_rules():
    assert check(obs(object_label="people", count=2))[1].verdict is S   # 2 at one instant
    assert check(obs(object_label="person", count=3))[1].verdict is U   # only 2 ever tracked
    assert check(obs(object_label="person", count=1))[1].verdict is Q   # fewer than seen at once
    assert check(obs(object_label="truck", count=0))[1].verdict is S
    assert check(obs(object_label="person", count=0))[1].verdict is Q
    assert check(obs(count=2))[1].verdict is Q                          # no label: not checked


def test_track_id_rules():
    assert check(obs(track_id=f"{CAM}:1"))[1].verdict is S
    assert check(obs(track_id=f"{CAM}:7"))[1].verdict is U
    assert check(obs(track_id=f"{CAM}:1", object_label="suitcase"))[1].verdict is U


def test_identity_claim_is_unsupported_and_tentative():
    v, c = check(obs("the same worker who was on Camera_0001", object_label="person"))
    assert c.verdict is U and v.verdict is U
    assert "identity tentative" in c.basis


def test_inference_is_never_supported():
    inf = Claim(kind=ClaimKind.INFERENCE, text="probably restocking", camera_id=CAM, object_label="person")
    _, c = check(inf)
    assert c.verdict is Q and c.basis.startswith("inference")
    inf_bad = Claim(kind=ClaimKind.INFERENCE, text="moving a truck", camera_id=CAM, object_label="truck")
    assert check(inf_bad)[1].verdict is U  # an inference that contradicts a fact is unsupported


def test_uncheckable_observation_is_uncertain_and_does_not_count():
    v = TrackFactVerifier(LABELS).verify(result(obs("it is busy"), obs(object_label="person")), facts(*TWO_PEOPLE))
    assert [c.verdict for c in v.checks] == [Q, S]
    assert v.verdict is S  # every checkable observation supported


def test_no_claims_gives_uncertain_with_no_checks():
    v = TrackFactVerifier(LABELS).verify(result(), facts(*TWO_PEOPLE))
    assert v.verdict is Q and v.checks == []


def test_reasoning_is_referenced_by_id_and_never_copied():
    r = result(obs(object_label="person"))
    v = TrackFactVerifier(LABELS).verify(r, facts(*TWO_PEOPLE))
    assert v.reasoning_result_id == r.message_id and v.event_id == r.event_id
    assert "verbatim text" not in v.model_dump_json()
    assert r.raw_text == "verbatim text"


def test_status_counts_verdicts():
    ver = TrackFactVerifier(LABELS)
    ver.verify(result(obs(object_label="person")), facts(*TWO_PEOPLE))
    ver.verify(result(obs(object_label="truck")), facts(*TWO_PEOPLE))
    st = ver.status().counters
    assert st["verified"] == 2 and st["supported"] == 1 and st["unsupported"] == 1 and st["uncertain"] == 0


def test_helpers():
    vocab = frozenset(LABELS)
    assert normalise_label(" Men ", vocab) == "person"
    assert normalise_label("Suitcases", vocab) == "suitcase"
    assert normalise_label("forklift", vocab) == "forklift"
    assert is_identity_claim("Same person as before") and not is_identity_claim("a person walks")


BAKED = Path(__file__).resolve().parents[2] / "data" / "weights" / "yoloe-11s-wh026.pt"


@pytest.mark.skipif(not BAKED.is_file(), reason="baked YOLOE weights not on disk (data/scripts/bake_yoloe.py)")
def test_the_baked_detector_outputs_exactly_the_vocabulary_file():
    from infrastructure.detector_vocab import load_vocabulary
    from services.detector import weights_labels

    assert weights_labels(BAKED) == load_vocabulary()


def test_a_run_is_verified_against_the_vocabulary_of_the_weights_that_recorded_it(tmp_path):
    from services.detector import weights_labels

    assert weights_labels(tmp_path / "yolo11n.pt") == LABELS  # recorded with yolo11n: COCO, even if not on disk
    with pytest.raises(FileNotFoundError):
        weights_labels(tmp_path / "yoloe-11s-wh026.pt")  # any other missing file: never guessed


def test_a_box_is_not_a_stack_of_boxes_to_the_verifier():
    vocab = frozenset(["person", "stack of boxes", "pallet", "forklift", "mobile robot"])
    assert normalise_label("stacks of boxes", vocab) == "stacks of boxes"  # not in vocabulary: stays uncertain
    assert normalise_label("Stack of boxes", vocab) == "stack of boxes"
    assert normalise_label("boxes", vocab) == "boxes"  # a count of boxes is not a count of stacks
