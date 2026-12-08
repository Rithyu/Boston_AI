"""One-to-one cross-camera correlation on the recorded wh026 run (Review Phase 2 Step 2, D-045/D-050).

Pipeline: the reference recording -> re-tracked with the current tracker config -> the real Trigger ->
OneToOneCorrelator with the calibration's ground overlap -> the strict incident scoring rule.

The labelled hand-off is a strict xfail: on the CPU reference run it scores 0/1 (D-050 records why).
It is not engineered into a pass; if a later change makes it pass, the strict xfail fails and the
result has to be looked at and re-recorded.
"""

from __future__ import annotations

from collections import Counter

import pytest

from agents.trigger_agent import TrackRuleTrigger, TriggerConfig, run_trigger
from config import Settings
from evaluation.scoring import score
from infrastructure.annotations import FileAnnotationSource
from infrastructure.camera_manager import CameraRegistry
from infrastructure.scenestate_store import read_run, replay_tracking
from models.events import IdentityStatus
from services.correlation import (
    HomographyGroundProjector,
    OneToOneCorrelator,
    TrackFacts,
    TransitionCorrelator,
    records_from_candidates,
)
from services.tracker import ByteTrackTracker

S = Settings()
RUN = S.reference_run_dir or S.scenestates_dir / "<no stepped_* run recorded>"
pytestmark = [pytest.mark.needs_data,
              pytest.mark.skipif(not RUN.exists(), reason=f"recorded SceneStates not at {RUN}")]


@pytest.fixture(scope="module")
def world():
    runs = replay_tracking(read_run(RUN), lambda cam: ByteTrackTracker(
        cam, config=S.tracker_config_resolved, image_size=(S.working_width, S.working_height)))
    src = FileAnnotationSource(S.clip_set_path, S.data_root)
    cands = run_trigger(TrackRuleTrigger(TriggerConfig.from_file(S.triggers_path), src.load_scene()), runs)
    registry = CameraRegistry.from_file(S.calibration_path)
    facts = TrackFacts.from_scene_states(runs)
    projector = HomographyGroundProjector(registry, (S.working_width, S.working_height))
    records = records_from_candidates(cands)
    corr = OneToOneCorrelator(facts, projector, registry.ground_overlap())
    return dict(src=src, cands=cands, records=records, corr=corr, incidents=corr.group(records),
                components=TransitionCorrelator(facts, projector).group(records))


def test_every_incident_is_tentative_and_one_departure_to_one_arrival(world):
    for m, inc in zip(world["corr"].matches(world["records"]), world["incidents"]):
        assert inc.identity_status is IdentityStatus.TENTATIVE and inc.same_object
        assert not (m.departure.cameras & m.arrival.cameras)
        assert len(inc.event_ids) == len(m.departure.records) + len(m.arrival.records) <= 2 * 4
        assert "identity tentative" in inc.rationale


def test_no_event_in_two_incidents_and_no_chaining(world):
    used = Counter(e for inc in world["incidents"] for e in inc.event_ids)
    assert all(n == 1 for n in used.values())
    ms = world["corr"].matches(world["records"])
    deps = [id(m.departure) for m in ms]
    arrs = [id(m.arrival) for m in ms]
    assert len(set(deps)) == len(deps) and len(set(arrs)) == len(arrs)


def test_links_fewer_events_than_connected_components(world):
    """D-037 over-linking: components chained up to 12 events into one incident on the Windows and Mac runs."""
    one = sum(len(i.event_ids) for i in world["incidents"])
    comp = sum(len(i.event_ids) for i in world["components"])
    assert max(len(i.event_ids) for i in world["incidents"]) <= max(len(i.event_ids) for i in world["components"])
    assert one <= comp


@pytest.mark.xfail(strict=True, reason="D-050: diagnosed 0/1. The correct arrival group includes a 0.6 s "
                                       "Camera_0000 fragment that is also in the departure, so the disjoint-camera "
                                       "rule rejects it and a later arrival wins. Track stability, not tuning.")
def test_labelled_hand_off_is_one_tentative_incident(world):
    src = world["src"]
    src.load_labels()  # evaluation only: runs the fps/video assertion
    report = score(src._load(), world["cands"], world["incidents"])
    print(report.text())
    assert report.incident_recall[0] == report.incident_recall[1] == 1
