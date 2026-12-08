"""Cross-camera correlation (services/correlation.py): class agreement, timing, geometry, grouping, rule 6."""

from __future__ import annotations

from models.events import AgentName, EventType, EvidenceKind, IdentityStatus, TrackState
from models.messages import BoundingBox, EventCandidate, EvidenceRef, ObjectTrack
from services.correlation import (
    CorrelationConfig,
    OneToOneCorrelator,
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


# ---- one-to-one (Review Phase 2 Step 2, D-045/D-050) ----------------------------------------------------------


class Overlap:
    def __init__(self, everything: bool = True):
        self.everything = everything

    def overlaps(self, a, b):
        return self.everything and a != b


def one_to_one(*tracks, overlap=True):
    snaps = {}
    for tr in tracks:
        snaps.setdefault(tr.track_id, []).append((tr.timestamp_unix, tr))
    return OneToOneCorrelator(TrackFacts(snaps), PixelsAreWorld(), Overlap(overlap))


def test_one_to_one_hand_off_is_one_tentative_incident_in_time_order():
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C2, 1, "person", 12, 500, 300))
    recs = records_from_candidates([cand(C2, 1, A, 12), cand(C0, 1, D, 10)])
    (inc,) = corr.group(recs)
    assert inc.identity_status is IdentityStatus.TENTATIVE and inc.same_object
    assert inc.camera_ids == [C0, C2]
    assert "identity tentative" in inc.rationale and "1.0 m/s" in inc.rationale


def test_one_to_one_impossible_transit_gives_no_link():
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C3, 1, "person", 11, 3300, 300))  # 30 m in 1 s
    assert corr.group(records_from_candidates([cand(C0, 1, D, 10), cand(C3, 1, A, 11)])) == []


def test_one_to_one_too_slow_or_arrival_well_before_departure_gives_no_link():
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C1, 1, "person", 40, 400, 300),
                      track(C2, 1, "person", 5, 400, 300))
    # 1 m in 30 s is under 0.5 m/s minus slack; an arrival 5 s before the departure is outside the 2 s window
    assert corr.group(records_from_candidates([cand(C0, 1, D, 10), cand(C1, 1, A, 40), cand(C2, 1, A, 5)])) == []


def test_one_to_one_class_must_agree():
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C2, 1, "suitcase", 12, 400, 300))
    assert corr.group(records_from_candidates([cand(C0, 1, D, 10), cand(C2, 1, A, 12)])) == []


def test_one_to_one_does_not_chain_across_three_departures():
    """Components would join C0 -> C1 -> C2 -> C3 into one 6-event incident; one-to-one gives three pairs."""
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C1, 1, "person", 12, 400, 300),
                      track(C1, 1, "person", 20, 400, 300), track(C2, 1, "person", 22, 500, 300),
                      track(C2, 1, "person", 30, 500, 300), track(C3, 1, "person", 32, 600, 300))
    recs = records_from_candidates([cand(C0, 1, D, 10), cand(C1, 1, A, 12), cand(C1, 1, D, 20),
                                    cand(C2, 1, A, 22), cand(C2, 1, D, 30), cand(C3, 1, A, 32)])
    incs = corr.group(recs)
    assert [inc.camera_ids for inc in incs] == [[C0, C1], [C1, C2], [C2, C3]]
    assert all(len(inc.event_ids) == 2 for inc in incs)
    used = [e for inc in incs for e in inc.event_ids]
    assert len(used) == len(set(used)) == 6


def test_one_to_one_each_arrival_is_used_once():
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C1, 1, "person", 10, 700, 300),
                      track(C2, 1, "person", 12, 500, 300))
    recs = records_from_candidates([cand(C0, 1, D, 10), cand(C1, 1, D, 10), cand(C2, 1, A, 12)])
    assert len(corr.transitions(recs)) == 3  # 4 m apart: two departures, not one
    (inc,) = corr.group(recs)
    assert len(inc.event_ids) == 2


def test_one_to_one_groups_simultaneous_views_only_on_overlapping_cameras():
    tracks = (track(C0, 1, "person", 10, 300, 300), track(C1, 1, "person", 10.4, 350, 300),
              track(C2, 1, "person", 12, 500, 300))
    recs = records_from_candidates([cand(C0, 1, D, 10), cand(C1, 1, D, 10.4), cand(C2, 1, A, 12)])
    (inc,) = one_to_one(*tracks).group(recs)
    assert inc.camera_ids == [C0, C1, C2] and "(2 views)" in inc.rationale
    apart = one_to_one(*tracks, overlap=False)
    assert len([t for t in apart.transitions(recs) if t.kind == "departure"]) == 2


def test_one_to_one_departure_and_arrival_must_not_share_a_camera():
    """The rule behind the diagnosed wh026 0/1 (D-050): an arrival group that reuses a departure camera is refused."""
    corr = one_to_one(track(C0, 1, "person", 10, 300, 300), track(C0, 2, "person", 11, 400, 300),
                      track(C2, 1, "person", 11, 420, 300))
    recs = records_from_candidates([cand(C0, 1, D, 10), cand(C0, 2, A, 11), cand(C2, 1, A, 11)])
    arrivals = [t for t in corr.transitions(recs) if t.kind == "arrival"]
    assert [sorted(a.cameras) for a in arrivals] == [[C0, C2]]
    assert corr.group(recs) == []
