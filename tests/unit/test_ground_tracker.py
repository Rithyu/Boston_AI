"""Floor-plane multi-camera tracking (D-066), on synthetic sightings: positions in metres on the floor."""

from __future__ import annotations

import pytest

from models.events import IdentityStatus
from services.ground_tracker import GroundTracker, GroundTrackerConfig, Sighting

A, B, C = "Camera_0000", "Camera_0001", "Camera_0002"


def see(t, cam, n, xy, label="person", reliable=True):  # type: ignore[no-untyped-def]
    return Sighting(float(t), cam, f"{cam}:{n}", label, (float(xy[0]), float(xy[1])), reliable)


def run(frames, cfg=None):  # type: ignore[no-untyped-def]
    gt = GroundTracker(cfg)
    for t, sights in frames:
        gt.update(float(t), sights)
    return gt


def test_two_cameras_seeing_one_person_give_one_global_id():
    gt = run([(t, [see(t, A, 1, (0.2 * t, 0)), see(t, B, 7, (0.2 * t + 0.3, 0.1))]) for t in range(5)])
    assert gt.of_local[f"{A}:1"] == gt.of_local[f"{B}:7"]
    assert len(gt.global_tracks()) == 1 and gt.global_tracks()[0].cameras == [A, B]


def test_a_person_walking_from_one_view_into_another_keeps_the_id():
    frames = [(t, [see(t, A, 1, (1.0 * t, 0))]) for t in range(4)]            # only camera A
    frames += [(4, [see(4, A, 1, (4.0, 0)), see(4, B, 3, (4.2, 0))])]          # both, for a moment
    frames += [(t, [see(t, B, 3, (1.0 * t, 0))]) for t in range(5, 9)]          # only camera B
    gt = run(frames)
    assert gt.of_local[f"{A}:1"] == gt.of_local[f"{B}:3"]


def test_a_new_fragment_on_the_same_camera_rejoins_its_person():
    frames = [(t, [see(t, A, 1, (0.5 * t, 0)), see(t, B, 2, (0.5 * t, 0.2))]) for t in range(4)]
    frames += [(t, [see(t, A, 5, (0.5 * t, 0)), see(t, B, 2, (0.5 * t, 0.2))]) for t in range(5, 8)]  # A re-ids
    gt = run(frames)
    assert gt.of_local[f"{A}:1"] == gt.of_local[f"{A}:5"] == gt.of_local[f"{B}:2"]
    assert gt.summary()["joined_fragments"] == 1


def test_two_people_side_by_side_on_one_camera_stay_two():
    frames = [(t, [see(t, A, 1, (0, 0)), see(t, A, 2, (0.4, 0)), see(t, B, 9, (0.2, 0))]) for t in range(6)]
    gt = run(frames)
    assert gt.of_local[f"{A}:1"] != gt.of_local[f"{A}:2"]  # one camera saw two people: never one global track
    for g in gt.global_tracks():
        cams = [m.camera_id for m in g.members.values()]
        assert len(cams) == len(set(cams))


def test_people_further_apart_than_the_gate_are_not_joined():
    cfg = GroundTrackerConfig()
    gt = run([(t, [see(t, A, 1, (0, 0)), see(t, B, 1, (cfg.merge_m + 0.2, 0))]) for t in range(5)])
    assert gt.of_local[f"{A}:1"] != gt.of_local[f"{B}:1"]


def test_a_cut_off_box_never_starts_or_joins_by_position():
    gt = run([(t, [see(t, A, 1, (0, 0)), see(t, B, 4, (0.1, 0), reliable=False)]) for t in range(3)])
    assert f"{B}:4" not in gt.of_local  # waits until its feet are in view
    gt.update(3.0, [see(3, A, 1, (0, 0)), see(3, B, 4, (0.1, 0))])
    assert gt.of_local[f"{B}:4"] == gt.of_local[f"{A}:1"]


def test_someone_unseen_longer_than_keep_s_is_a_new_global_track():
    cfg = GroundTrackerConfig()
    gt = run([(0, [see(0, A, 1, (0, 0))]), (cfg.keep_s + 1, [see(cfg.keep_s + 1, A, 2, (0, 0))])])
    assert gt.of_local[f"{A}:1"] != gt.of_local[f"{A}:2"]


def test_two_tracks_of_one_person_that_stand_together_long_enough_merge():
    cfg = GroundTrackerConfig()
    # A's and B's first sightings are too far apart to join (B's foot point is off at first), then agree
    frames = [(0, [see(0, A, 1, (0, 0)), see(0, B, 1, (cfg.merge_m + 0.5, 0))])]
    frames += [(t, [see(t, A, 1, (0, 0)), see(t, B, 1, (0.2, 0))]) for t in range(1, 5)]
    gt = run(frames, cfg)
    assert gt.of_local[f"{A}:1"] == gt.of_local[f"{B}:1"] and gt.merges == 1


def test_only_the_configured_classes_are_followed_and_identity_is_tentative():
    gt = run([(0, [see(0, A, 1, (0, 0)), see(0, A, 2, (1, 0), label="forklift")])])
    assert f"{A}:2" not in gt.of_local
    d = gt.global_tracks()[0].to_dict()
    assert d["identity_status"] == IdentityStatus.TENTATIVE.value and d["members"][0]["track_id"] == f"{A}:1"


def test_the_gates_are_the_recorded_values():
    cfg = GroundTrackerConfig()
    assert (cfg.merge_m, cfg.slack_m, cfg.speed_max_mps, cfg.keep_s, cfg.cohere_s) == (0.75, 0.75, 2.5, 6.0, 2.0)
    with pytest.raises(ValueError):
        GroundTrackerConfig(merge_m=0)


def test_a_hand_off_is_read_off_one_floor_plane_track():
    from models.events import EventType
    from services.correlation import records_from_candidates
    from services.ground_tracker import GroundTrackCorrelator
    from tests.unit.test_correlation import T0, cand

    # one person: seen by A and B, then by C only, then by D (= Camera_0003) only. Another person on C never moves.
    frames = [(T0 + t, [see(T0 + t, A, 1, (0, 0)), see(T0 + t, B, 1, (0.2, 0))]) for t in range(0, 4)]
    frames += [(T0 + t, [see(T0 + t, C, 4, (0.3 * (t - 3), 0))]) for t in range(4, 8)]
    frames += [(T0 + t, [see(T0 + t, C, 9, (40, 40))]) for t in range(0, 8)]
    gt = run(frames)
    recs = records_from_candidates([cand(A, 1, EventType.OBJECT_DISAPPEARANCE, 3.0),
                                    cand(B, 1, EventType.OBJECT_DISAPPEARANCE, 3.0),
                                    cand(C, 4, EventType.OBJECT_APPEARANCE, 4.0),
                                    cand(C, 9, EventType.OBJECT_APPEARANCE, 0.0)])
    incs = GroundTrackCorrelator(gt).group(recs)
    assert len(incs) == 1
    inc = incs[0]
    assert set(inc.camera_ids) == {A, B, C} and inc.identity_status is IdentityStatus.TENTATIVE and inc.same_object
    assert "floor-plane track" in inc.rationale and "identity tentative" in inc.rationale
