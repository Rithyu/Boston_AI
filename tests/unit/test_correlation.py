"""Cross-camera correlation (services/correlation.py): class agreement, timing, geometry, grouping, rule 6."""

from __future__ import annotations

from models.events import AgentName, EventType, EvidenceKind, IdentityStatus, TrackState
from models.messages import BoundingBox, EventCandidate, EvidenceRef, ObjectTrack
from services.correlation import (
    CorrelationConfig,
    TrackFacts,
    TransitionCorrelator,
    records_from_candidates,
)
from services.correlation_service import GroundProjector

T0 = 1_767_225_600.0
C0, C1, C2, C3 = "Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"


class PixelsAreWorld(GroundProjector):
    """World = bottom-centre pixels / 100, the same frame for every camera. None above y < 150."""

    def to_world(self, camera_id, bbox):
        x, y = bbox.bottom_center
        return None if y < 150 else (x / 100.0, y / 100.0)


def track(cam, lid, label, t, x, y):
    return ObjectTrack(camera_id=cam, timestamp_unix=T0 + t, source_agent=AgentName.PERCEPTION,
                       track_id=f"{cam}:{lid}", label=label, confidence=0.8, state=TrackState.ACTIVE,
                       first_seen_unix=T0 + t, hits=1, bbox=BoundingBox(x1=x - 20, y1=y - 100, x2=x + 20, y2=y))


def cand(cam, lid, typ, t):
    ev = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri=f"proc/x/{cam}.mp4", frame_index=0,
                     t_start_unix=T0 + t, t_end_unix=T0 + t)
    return EventCandidate(camera_id=cam, timestamp_unix=T0 + t + 6, source_agent=AgentName.TRIGGER,
                          event_type=typ, trigger_rule="test.rule", reason="t", t_start_unix=T0 + t,
                          t_end_unix=T0 + t + 2, camera_ids=[cam], object_ids=[f"{cam}:{lid}"],
                          evidence=[ev], trigger_confidence=0.9)


D, A = EventType.OBJECT_DISAPPEARANCE, EventType.OBJECT_APPEARANCE


def correlator(*tracks, **cfg):
    snaps = {}
    for tr in tracks:
        snaps.setdefault(tr.track_id, []).append((tr.timestamp_unix, tr))
    return TransitionCorrelator(TrackFacts(snaps), PixelsAreWorld(), CorrelationConfig(**cfg))


def test_same_class_nearby_and_soon_links_with_tentative_identity():
    c = correlator(track(C0, 1, "person", 39.0, 500, 400), track(C2, 9, "person", 40.0, 520, 410))
    recs = records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 40.0)])
    (inc,) = c.group(recs)
    assert sorted(inc.camera_ids) == [C0, C2] and inc.same_object is True
    assert inc.identity_status is IdentityStatus.TENTATIVE  # rule 6, always


def test_class_disagreement_never_links_whatever_the_timing():
    """A forklift vanishing on one camera and a person appearing on another, same place, same moment."""
    c = correlator(track(C0, 1, "truck", 39.0, 500, 400), track(C2, 9, "person", 39.5, 500, 400))
    assert c.group(records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 39.5)])) == []


def test_class_agreement_is_not_person_only():
    c = correlator(track(C0, 1, "truck", 39.0, 500, 400), track(C2, 9, "truck", 39.5, 510, 400))
    assert len(c.group(records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 39.5)]))) == 1


def test_same_camera_too_late_too_early_or_too_far_does_not_link():
    base = track(C0, 1, "person", 39.0, 500, 400)
    cases = [
        (track(C0, 9, "person", 40.0, 500, 400), cand(C0, 9, A, 40.0)),     # same camera
        (track(C2, 9, "person", 45.5, 500, 400), cand(C2, 9, A, 45.5)),     # gap 6.5 s > 5 s
        (track(C2, 9, "person", 36.5, 500, 400), cand(C2, 9, A, 36.5)),     # leads by 2.5 s > 2 s
        (track(C2, 9, "person", 40.0, 1200, 700), cand(C2, 9, A, 40.0)),    # 7.6 units in 1 s > 2.5 + 3
    ]
    for tr, a in cases:
        assert correlator(base, tr).group(records_from_candidates([cand(C0, 1, D, 39.0), a])) == []


def test_overlapping_views_allow_a_short_lead():
    c = correlator(track(C0, 1, "person", 39.0, 500, 400), track(C2, 9, "person", 37.5, 500, 400))
    assert len(c.group(records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 37.5)]))) == 1


def test_unprojectable_points_do_not_link():
    c = correlator(track(C0, 1, "person", 39.0, 500, 120), track(C2, 9, "person", 40.0, 500, 400))
    assert c.group(records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 40.0)])) == []


def test_two_departures_and_two_arrivals_of_one_person_form_one_incident():
    """The wh026 hand-off shape: leaves Cameras 0000 and 0001, arrives in 0002 and 0003."""
    c = correlator(track(C0, 1, "person", 39.4, 500, 400), track(C1, 2, "person", 38.4, 500, 400),
                   track(C2, 3, "person", 40.0, 510, 400), track(C3, 4, "person", 39.6, 505, 400))
    recs = records_from_candidates([cand(C0, 1, D, 39.4), cand(C1, 2, D, 38.4), cand(C2, 3, A, 40.0),
                                    cand(C3, 4, A, 39.6)])
    (inc,) = c.group(recs)
    assert sorted(inc.camera_ids) == [C0, C1, C2, C3] and len(inc.event_ids) == 4


def test_incremental_correlate_matches_the_batch_link_test():
    c = correlator(track(C0, 1, "person", 39.0, 500, 400), track(C2, 9, "person", 40.0, 520, 410))
    d, a = records_from_candidates([cand(C0, 1, D, 39.0), cand(C2, 9, A, 40.0)])
    inc = c.correlate(a, [d])
    assert inc is not None and set(inc.event_ids) == {d.event_id, a.event_id}
    assert c.correlate(d, []) is None
