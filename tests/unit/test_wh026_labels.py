"""The real answer key (data/annotations/wh026.json) is valid and has the documented shape.

These numbers are the contract in docs/TESTING.md section 2. Changing the labels means
changing both.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import jsonschema
import pytest

from models.events import EventType, IdentityStatus
from models.schemas import ClipSet

ROOT = Path(__file__).resolve().parents[2]
DOC = json.loads((ROOT / "data/annotations/wh026.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "data/annotations/schema.json").read_text(encoding="utf-8"))
CS = ClipSet.model_validate(DOC)
BY_ID = {e.event_id: e for e in CS.events}

TRUNCATED = {
    "ev_stationary_cam0_person_C", "ev_stationary_cam1_person_C",
    "ev_stationary_cam3_person_C", "ev_stationary_cam3_person_D",
}


def test_passes_json_schema():
    jsonschema.Draft202012Validator(SCHEMA).validate(DOC)


def test_per_type_counts():
    counts = collections.Counter(e.type for e in CS.events)
    assert counts == {
        EventType.OBJECT_APPEARANCE: 2, EventType.OBJECT_DISAPPEARANCE: 2,
        EventType.ZONE_ENTRY: 3, EventType.STATIONARY_OBJECT: 5,
    }
    assert EventType.CROSS_CAMERA_MOVEMENT not in counts


def test_every_event_has_exactly_one_camera():
    assert all(len(e.camera_ids) == 1 for e in CS.events)


def test_zone_entries_are_three_distinct_subjects_in_aisle_lane():
    zes = [e for e in CS.events if e.type is EventType.ZONE_ENTRY]
    assert {e.zone_id for e in zes} == {"aisle_lane"} and {e.camera_ids[0] for e in zes} == {"Camera_0003"}
    assert len({tuple(e.object_ids) for e in zes}) == 3


def test_incident_links_one_observation_per_camera_with_tentative_identity():
    (inc,) = CS.incidents
    linked = [BY_ID[i] for i in inc.event_ids]
    assert sorted(e.camera_ids[0] for e in linked) == [f"Camera_000{i}" for i in range(4)]
    assert {e.type for e in linked} == {EventType.OBJECT_APPEARANCE, EventType.OBJECT_DISAPPEARANCE}
    assert inc.same_object is True and inc.identity_status is IdentityStatus.TENTATIVE


def test_truncated_events_are_exactly_those_cut_by_the_clip_boundary():
    assert {e.event_id for e in CS.events if e.truncated} == TRUNCATED
    for eid in TRUNCATED:  # each really touches a clip boundary
        e = BY_ID[eid]
        assert e.t_start <= 0.5 or e.t_end >= CS.duration_s - 0.5


def test_shortest_stationary_label_is_9_6_s():
    """D-032's dwell-threshold ceiling (T <= 0.7 * shortest label) is computed from this."""
    stationary = [e for e in CS.events if e.type is EventType.STATIONARY_OBJECT]
    assert min(e.t_end - e.t_start for e in stationary) == pytest.approx(9.6)
