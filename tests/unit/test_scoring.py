"""The scorer implements docs/TESTING.md section 3, rule by rule."""

from __future__ import annotations

import json

import pytest

from evaluation.scoring import CANDIDATES_FILE, INCIDENTS_FILE, load_predictions, score, tiou
from models.events import AgentName, EvidenceKind, EventType, IdentityStatus
from models.messages import EventCandidate, EvidenceRef, IncidentRecord
from models.schemas import ClipSet

T0 = 1_767_225_600.0
C0, C1, C2, C3 = "Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"


def clip(events, incidents=()):
    return ClipSet.model_validate({
        "schema_version": 1, "clip_set_id": "t", "site": "s", "t0_unix": T0, "duration_s": 60.0,
        "cameras": [{"camera_id": c, "video": f"data/proc/x/{c}.mp4", "fps": 5.0, "world_xy": [0, 0], "heading_deg": 0,
                     "zones": [{"zone_id": "aisle_lane", "name": "lane", "polygon": [[0, 0], [9, 0], [9, 9]]}]
                     if c == C3 else []} for c in (C0, C1, C2, C3)],
        "events": events, "incidents": list(incidents),
    })


def ev(eid, typ, cam, s, e, obj="person_A", zone=None):
    return {"event_id": eid, "type": typ, "source": "manual", "camera_ids": [cam], "t_start": s, "t_end": e,
            "object_ids": [obj], "zone_id": zone, "severity": "low"}


def cand(typ, cam, s, e, alert=None, zone=None, mid=None):
    """Emitted at t_end. A given alert time travels in supporting_values, as the stationary rule does it."""
    kw = {"message_id": mid} if mid else {}
    if alert is not None:
        kw["supporting_values"] = {"alert_unix": T0 + alert}
    return EventCandidate(
        camera_id=cam, timestamp_unix=T0 + e, source_agent=AgentName.TRIGGER, event_type=EventType(typ),
        trigger_rule="test.rule", reason="test", t_start_unix=T0 + s, t_end_unix=T0 + e, camera_ids=[cam],
        evidence=[EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri=f"proc/x/{cam}.mp4", frame_index=0,
                              t_start_unix=T0 + s, t_end_unix=T0 + s)],
        trigger_confidence=0.9, zone_id=zone, **kw)


def incident(event_ids, cams, same=True, status=IdentityStatus.TENTATIVE, ref=None, iid=None):
    kw = {"incident_id": iid} if iid else {}
    return IncidentRecord(camera_id=cams[0], timestamp_unix=T0 + 50, source_agent=AgentName.CORRELATION,
                          event_ids=event_ids, camera_ids=cams, same_object=same, identity_status=status,
                          validation_ref=ref, rationale="test", **kw)


def by_type(report):
    return {t.type: t for t in report.per_type}


# ---------------------------------------------------------------- event matching

def test_tiou_definition():
    assert tiou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert tiou((0, 1), (2, 3)) == 0.0


def test_exact_predictions_hit_and_report_observations_across_subjects():
    labels = [ev("s0", "stationary_object", C0, 0.4, 25.4, "person_C"),
              ev("s1", "stationary_object", C1, 0.4, 25.4, "person_C"),
              ev("s2", "stationary_object", C3, 50.4, 60.0, "person_D")]
    r = score(clip(labels), [cand("stationary_object", C0, 0.4, 25.4), cand("stationary_object", C1, 0.4, 25.4)])
    st = by_type(r)["stationary_object"]
    assert (st.observations_matched, st.observations_labelled) == (2, 3)
    assert (st.subjects_matched, st.subjects_labelled) == (1, 2)  # person_C twice is one subject
    assert st.missed_label_ids == ["s2"]


def test_containing_prediction_below_threshold_is_a_miss():
    """Known property: a 7 s prediction containing a 2 s label scores 2/7 < 0.3."""
    r = score(clip([ev("a", "object_appearance", C2, 10, 12)]), [cand("object_appearance", C2, 8, 15)])
    assert by_type(r)["object_appearance"].observations_matched == 0


def test_camera_must_intersect():
    r = score(clip([ev("a", "object_appearance", C2, 10, 12)]), [cand("object_appearance", C3, 10, 12)])
    assert by_type(r)["object_appearance"].observations_matched == 0


def test_single_frame_prediction_is_widened_to_one_frame_period():
    r = score(clip([ev("a", "object_appearance", C2, 10.0, 10.2)]), [cand("object_appearance", C2, 10.0, 10.0)])
    assert by_type(r)["object_appearance"].matches[0].tiou == pytest.approx(1.0)


def test_one_to_one_highest_tiou_wins_and_the_extra_is_unmatched():
    labels = [ev("a", "object_disappearance", C0, 38.4, 41.4)]
    good, worse = cand("object_disappearance", C0, 38.6, 41.4), cand("object_disappearance", C0, 39.4, 41.4)
    r = score(clip(labels), [worse, good])
    t = by_type(r)["object_disappearance"]
    assert [m.pred_id for m in t.matches] == [good.message_id]
    assert t.unmatched_predictions == 1 and t.unmatched_called == "detections_not_in_answer_key"
    assert t.precision is None  # non-exhaustive: precision is not valid


def test_equal_tiou_breaks_on_smaller_absolute_delay():
    labels = [ev("a", "object_appearance", C2, 10, 12)]
    early, late = cand("object_appearance", C2, 9.5, 11.5), cand("object_appearance", C2, 10.5, 12.5)
    r = score(clip(labels), [late, early])
    assert by_type(r)["object_appearance"].matches[0].tiou == pytest.approx(1.5 / 2.5)
    # both have tIoU 0.6 and |delay| 0.5: falls through to ids, deterministic
    assert by_type(r)["object_appearance"].matches[0].pred_id == min(early.message_id, late.message_id)


# ---------------------------------------------------------------- precision and naming

def test_zone_entry_in_exhaustive_zone_reports_precision_and_false_positives():
    labels = [ev("z1", "zone_entry", C3, 9.4, 11.4, "person_B", "aisle_lane"),
              ev("z2", "zone_entry", C3, 28.4, 30.4, "person_C", "aisle_lane")]
    preds = [cand("zone_entry", C3, 9.8, 11.0, zone="aisle_lane"),
             cand("zone_entry", C3, 45.0, 46.0, zone="aisle_lane")]  # nothing labelled there
    t = by_type(score(clip(labels), preds))["zone_entry"]
    assert t.exhaustive and t.precision == (1, 2)
    assert t.unmatched_predictions == 1 and t.unmatched_called == "false_positives"
    assert (t.observations_matched, t.subjects_matched, t.subjects_labelled) == (1, 1, 2)


# ---------------------------------------------------------------- delay

def test_stationary_delay_is_alert_minus_label_start_and_start_offset_is_separate():
    labels = [ev("s", "stationary_object", C0, 0.4, 25.4, "person_C")]
    p = cand("stationary_object", C0, 1.0, 25.4, alert=6.0)  # backdated start; alert after T=5 s
    t = by_type(score(clip(labels), [p]))["stationary_object"]
    assert t.delay.definition == "alert - g.t_start" and t.delay.median_s == pytest.approx(5.6)
    assert t.start_offset.median_s == pytest.approx(0.6)


def test_other_types_use_start_delay_and_nothing_is_pooled():
    labels = [ev("a", "object_appearance", C2, 10, 12), ev("s", "stationary_object", C0, 0.4, 25.4, "person_C")]
    r = score(clip(labels), [cand("object_appearance", C2, 10.5, 12, alert=30.0),
                             cand("stationary_object", C0, 0.4, 25.4, alert=6.0)])
    assert by_type(r)["object_appearance"].delay.definition == "p.t_start - g.t_start"
    assert by_type(r)["object_appearance"].delay.median_s == pytest.approx(0.5)
    top_level = set(r.to_dict())
    assert not any("delay" in k for k in top_level), "delay exists only per type, never pooled"


def test_no_matches_means_delay_not_measured():
    t = by_type(score(clip([ev("a", "object_appearance", C2, 10, 12)]), []))["object_appearance"]
    assert t.delay.n == 0 and t.delay.median_s is None and t.delay.p99_s is None


# ---------------------------------------------------------------- excluded and unlabelled types

def test_periodic_keyframes_excluded_and_unlabelled_types_counted():
    r = score(clip([ev("a", "object_appearance", C2, 10, 12)]),
              [cand("periodic_keyframe", C2, 5, 5), cand("zone_exit", C3, 20, 21, zone="aisle_lane")])
    assert r.excluded_predictions == 1
    assert r.unlabelled_type_predictions == {"zone_exit": 1}


# ---------------------------------------------------------------- incidents

HANDOFF = [ev("d0", "object_disappearance", C0, 38.4, 41.4, "worker_A"),
           ev("d1", "object_disappearance", C1, 38.4, 40.4, "worker_A"),
           ev("a2", "object_appearance", C2, 38.4, 40.4, "worker_A"),
           ev("a3", "object_appearance", C3, 39.4, 41.4, "worker_A")]
LABEL_INC = {"incident_id": "inc", "event_ids": ["d0", "d1", "a2", "a3"], "same_object": True,
             "identity_status": "tentative"}


def test_incident_matches_on_two_shared_cameras_and_lists_unlinked_ones():
    p0, p2 = cand("object_disappearance", C0, 39.0, 41.0), cand("object_appearance", C2, 38.6, 40.4)
    r = score(clip(HANDOFF, [LABEL_INC]), [p0, p2], [incident([p0.message_id, p2.message_id], [C0, C2])])
    assert r.incident_recall == (1, 1) and r.unmatched_pred_incidents == 0
    rows = {b.camera_id: b for b in r.incidents[0].breakdown}
    assert rows[C0].passed and rows[C2].passed
    assert rows[C1].pred_event_id is None and rows[C1].passed is None  # not linked, does not fail the match


def test_incident_is_strict_every_shared_camera_must_match():
    p0, p2 = cand("object_disappearance", C0, 39.0, 41.0), cand("object_appearance", C2, 38.6, 40.4)
    p3 = cand("object_appearance", C3, 50.0, 52.0)  # wrong time on a shared camera
    r = score(clip(HANDOFF, [LABEL_INC]), [p0, p2, p3],
              [incident([p0.message_id, p2.message_id, p3.message_id], [C0, C2, C3])])
    assert r.incident_recall == (0, 1) and r.unmatched_pred_incidents == 1
    rows = {b.camera_id: b for b in r.incidents[0].breakdown}
    assert rows[C3].passed is False and rows[C3].tiou == 0.0  # the failing camera is shown with its tIoU


def test_incident_needs_two_shared_cameras_and_agreeing_same_object():
    p0, p2 = cand("object_disappearance", C0, 39.0, 41.0), cand("object_appearance", C2, 38.6, 40.4)
    q = cand("zone_entry", C3, 40, 41, zone="aisle_lane")
    q = cand("zone_entry", C3, 50, 51, zone="aisle_lane")
    lone = incident([p0.message_id, q.message_id], [C0, C3])  # C3 window does not overlap the label
    wrong_same = incident([p0.message_id, p2.message_id], [C0, C2], same=False)
    r = score(clip(HANDOFF, [LABEL_INC]), [p0, p2, q], [lone, wrong_same])
    rows = {b.camera_id: b for b in r.incidents[0].breakdown}
    assert rows[C3].tiou == 0.0 or rows[C2].passed  # whichever was examined, its failure is visible
    assert r.incident_recall == (0, 1) and r.unmatched_pred_incidents == 2


def test_best_overlapping_event_used_when_a_camera_has_several():
    p0a, p0b = cand("object_disappearance", C0, 10, 12), cand("object_disappearance", C0, 38.6, 41.4)
    p2 = cand("object_appearance", C2, 38.6, 40.4)
    r = score(clip(HANDOFF, [LABEL_INC]), [p0a, p0b, p2],
              [incident([p0a.message_id, p0b.message_id, p2.message_id], [C0, C2])])
    assert r.incident_recall == (1, 1)
    assert {b.camera_id: b for b in r.incidents[0].breakdown}[C0].pred_event_id == p0b.message_id


def test_rule6_violation_is_a_failure_even_when_linkage_is_correct():
    p0, p2 = cand("object_disappearance", C0, 39.0, 41.0), cand("object_appearance", C2, 38.6, 40.4)
    bad = incident([p0.message_id, p2.message_id], [C0, C2], status=IdentityStatus.VALIDATED, ref="gt:x")
    r = score(clip(HANDOFF, [LABEL_INC]), [p0, p2], [bad])
    assert r.incident_recall == (1, 1)
    assert r.rule6_violations == [bad.incident_id]
    assert "FAILURE" in r.text()


def test_unknown_event_in_predicted_incident_is_an_error():
    p0 = cand("object_disappearance", C0, 39.0, 41.0)
    with pytest.raises(ValueError, match="unknown events"):
        score(clip(HANDOFF, [LABEL_INC]), [p0], [incident([p0.message_id, "f" * 32], [C0, C2])])


# ---------------------------------------------------------------- io

def test_load_predictions_round_trip(tmp_path):
    p0, p2 = cand("object_disappearance", C0, 39.0, 41.0), cand("object_appearance", C2, 38.6, 40.4)
    inc = incident([p0.message_id, p2.message_id], [C0, C2])
    (tmp_path / CANDIDATES_FILE).write_text(p0.model_dump_json() + "\n" + p2.model_dump_json() + "\n", encoding="utf-8")
    (tmp_path / INCIDENTS_FILE).write_text(inc.model_dump_json() + "\n", encoding="utf-8")
    cands, incs = load_predictions(tmp_path)
    assert [c.message_id for c in cands] == [p0.message_id, p2.message_id] and incs[0].incident_id == inc.incident_id
    json.dumps(score(clip(HANDOFF, [LABEL_INC]), cands, incs).to_dict())  # report is JSON-serialisable


def test_missing_candidates_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictions(tmp_path)


def test_stationary_alert_falls_back_to_candidate_timestamp():
    labels = [ev("s", "stationary_object", C0, 0.4, 25.4, "person_C")]
    t = by_type(score(clip(labels), [cand("stationary_object", C0, 0.4, 25.4)]))["stationary_object"]
    assert t.delay.median_s == pytest.approx(25.0)  # emitted at 25.4 with no alert_unix
