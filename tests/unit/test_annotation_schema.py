"""data/annotations/schema.json and models/schemas.py agree, and both reject bad labels."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from models.events import EventType, IdentityStatus
from models.schemas import ClipSet

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "data/annotations/schema.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((ROOT / "tests/fixtures/example_clip_set.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def test_schema_is_valid_draft_2020_12():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def test_fixture_passes_both_validators():
    VALIDATOR.validate(FIXTURE)
    cs = ClipSet.model_validate(FIXTURE)
    assert cs.scene().camera("Camera_0000").zones[0].zone_id == "dock"


def test_event_type_enum_matches_python_vocabulary():
    schema_types = set(SCHEMA["$defs"]["event"]["properties"]["type"]["enum"])
    assert schema_types == {t.value for t in EventType} - {EventType.PERIODIC_KEYFRAME.value}


def mutate(fn):
    doc = copy.deepcopy(FIXTURE)
    fn(doc)
    return doc


JSON_SCHEMA_REJECTS = {
    "missing t0": lambda d: d.pop("t0_unix"),
    "extra field": lambda d: d.update(extra=1),
    "bad type": lambda d: d["events"][0].update(type="explosion"),
    "zone_entry without zone": lambda d: d["events"][1].update(zone_id=None),
    "cross-camera with one camera": lambda d: d["events"][2].update(camera_ids=["Camera_0000"]),
    "polygon with two points": lambda d: d["cameras"][0]["zones"][0].update(polygon=[[0, 0], [1, 1]]),
    "incident with one event": lambda d: d["incidents"][0].update(event_ids=["ev_zone"]),
    "retired identity word": lambda d: d["incidents"][0].update(identity_status="confirmed"),
    "non-boolean truncated": lambda d: d["events"][0].update(truncated="yes"),
}


@pytest.mark.parametrize("name", JSON_SCHEMA_REJECTS)
def test_json_schema_rejects(name):
    doc = mutate(JSON_SCHEMA_REJECTS[name])
    with pytest.raises(jsonschema.ValidationError):
        VALIDATOR.validate(doc)
    with pytest.raises(ValidationError):
        ClipSet.model_validate(doc)


CROSS_REF_REJECTS = {
    "unknown camera": lambda d: d["events"][0].update(camera_ids=["Camera_0009"]),
    "zone not on camera": lambda d: d["events"][1].update(zone_id="nowhere"),
    "t_end past duration": lambda d: d["events"][2].update(t_end=61.0),
    "zero-length interval": lambda d: d["events"][0].update(t_end=3.0),
    "incident unknown event": lambda d: d["incidents"][0].update(event_ids=["ev_zone", "ev_missing"]),
    "duplicate event id": lambda d: d["events"][1].update(event_id="ev_appear"),
}


@pytest.mark.parametrize("name", CROSS_REF_REJECTS)
def test_pydantic_rejects_cross_reference_errors(name):
    with pytest.raises(ValidationError):
        ClipSet.model_validate(mutate(CROSS_REF_REJECTS[name]))


def test_scene_view_excludes_labels():
    scene = ClipSet.model_validate(FIXTURE).scene()
    assert not hasattr(scene, "events") and not hasattr(scene, "incidents")


def test_identity_vocabulary_is_one_set_of_words():
    """Labels and system share tentative | validated, so no scorer compares two vocabularies."""
    expected = {s.value for s in IdentityStatus}
    assert expected == {"tentative", "validated"}
    label_side = set(SCHEMA["$defs"]["incident"]["properties"]["identity_status"]["enum"])
    assert label_side == expected
    sql = (ROOT / "database/schema.sql").read_text(encoding="utf-8")
    checks = re.findall(r"identity_status\s+TEXT[^\n]*?CHECK \(identity_status IN \(([^)]*)\)\)", sql)
    assert checks, "no identity_status CHECK found in schema.sql"
    for body in checks:
        assert set(re.findall(r"'([a-z_]+)'", body)) == expected


def test_identity_field_has_one_name_on_both_sides():
    """The value is a status, not a confidence; label and system use the same field name."""
    from models.messages import IncidentRecord
    from models.schemas import LabelledIncident

    assert "identity_status" in IncidentRecord.model_fields
    assert "identity_status" in LabelledIncident.model_fields
    assert "identity_status" in SCHEMA["$defs"]["incident"]["required"]
    assert "identity_confidence" not in json.dumps(SCHEMA)


def test_validated_identity_accepted_confirmed_rejected():
    ok = mutate(lambda d: d["incidents"][0].update(identity_status="validated"))
    VALIDATOR.validate(ok)
    assert ClipSet.model_validate(ok).incidents[0].identity_status is IdentityStatus.VALIDATED


def test_truncated_flag_defaults_false_and_accepts_true():
    cs = ClipSet.model_validate(FIXTURE)
    assert all(e.truncated is False for e in cs.events)
    doc = mutate(lambda d: d["events"][0].update(truncated=True))
    VALIDATOR.validate(doc)
    assert ClipSet.model_validate(doc).events[0].truncated is True
