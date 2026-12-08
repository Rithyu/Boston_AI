"""Per-camera track rules (agents/trigger_agent.py) on synthetic tracks at 5 fps."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.trigger_agent import TrackRuleTrigger, TriggerConfig, point_in_polygon, run_trigger
from models.events import AgentName, EventType, EvidenceKind, TrackState
from models.messages import BoundingBox, EvidenceRef, FrameObservation, ObjectTrack, SceneState
from models.schemas import SceneConfig

T0 = 1_767_225_600.0
FPS = 5.0
CAM = "Camera_0003"
ZONE = [[520, 440], [880, 440], [1000, 720], [360, 720]]
ROOT = Path(__file__).resolve().parents[2]


def scene():
    return SceneConfig.model_validate({
        "clip_set_id": "t", "site": "s", "t0_unix": T0, "duration_s": 60.0,
        "cameras": [{"camera_id": CAM, "video": "data/proc/x/c.mp4", "fps": FPS, "world_xy": [0, 0],
                     "heading_deg": 0, "zones": [{"zone_id": "aisle_lane", "name": "lane", "polygon": ZONE}]}]})


def run(tracks_per_frame, n_frames, cfg=None, processed=lambda i: True):
    """tracks_per_frame(i) -> list of (local_id, label, (x_feet, y_feet, height)) for frame i.
    processed(i) False = the frame was dropped (realtime clock) and never reaches the Trigger."""
    first: dict[str, float] = {}
    states = []
    for i in range(n_frames):
        if not processed(i):
            continue
        ts = T0 + i / FPS
        ev = EvidenceRef(kind=EvidenceKind.FRAME, camera_id=CAM, uri="proc/x/c.mp4", frame_index=i,
                         t_start_unix=ts, t_end_unix=ts)
        obs = FrameObservation(camera_id=CAM, timestamp_unix=ts, source_agent=AgentName.PERCEPTION, frame_index=i,
                               width=1280, height=720, ingest_wall_unix=ts, detections=[], evidence=ev)
        tracks = []
        for lid, label, (x, y, h) in tracks_per_frame(i):
            tid = f"{CAM}:{lid}"
            first.setdefault(tid, ts)
            tracks.append(ObjectTrack(camera_id=CAM, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                      track_id=tid, label=label, confidence=0.8, state=TrackState.ACTIVE,
                                      first_seen_unix=first[tid], hits=1,
                                      bbox=BoundingBox(x1=x - 20, y1=y - h, x2=x + 20, y2=y)))
        states.append(SceneState(camera_id=CAM, timestamp_unix=ts, source_agent=AgentName.PERCEPTION,
                                 frame=obs, tracks=tracks))
    trig = TrackRuleTrigger(cfg or TriggerConfig.from_file(ROOT / "config/triggers.yaml"), scene())
    return run_trigger(trig, {CAM: states})


def of(cands, typ):
    return [c for c in cands if c.event_type is typ]


def rel(t):
    return round(t - T0, 3)


FAR = (1150.0, 300.0, 120.0)  # outside the zone


# ---------------------------------------------------------------- appearance

def test_new_track_appears_with_a_window_from_first_sight():
    cands = run(lambda i: [(7, "person", FAR)] if i >= 10 else [], 40)
    (a,) = of(cands, EventType.OBJECT_APPEARANCE)
    assert (rel(a.t_start_unix), rel(a.t_end_unix)) == (2.0, 4.0) and rel(a.timestamp_unix) == 4.0
    assert a.camera_ids == [CAM] and a.object_ids == [f"{CAM}:7"]


def test_preexisting_track_is_not_an_appearance_and_flicker_is_ignored():
    cands = run(lambda i: [(1, "person", FAR)] + ([(9, "suitcase", (100, 600, 50))] if i in (20, 21) else []), 50)
    assert of(cands, EventType.OBJECT_APPEARANCE) == []


# ---------------------------------------------------------------- disappearance

def test_disappearance_after_the_tracker_buffer_spans_from_last_sight():
    cands = run(lambda i: [(1, "person", FAR)] if i <= 50 else [], 100)  # last seen 10.0 s
    (d,) = of(cands, EventType.OBJECT_DISAPPEARANCE)
    assert (rel(d.t_start_unix), rel(d.t_end_unix)) == (10.0, 12.0)
    assert rel(d.timestamp_unix) == pytest.approx(16.0)  # emitted once unmatched for 6 s


def test_disappearance_counts_processed_frames_not_seconds():
    """D-045: with every other frame dropped after last sight, 30 processed frames take 12 s, not 6 s."""
    cands = run(lambda i: [(1, "person", FAR)] if i <= 50 else [], 140, processed=lambda i: i <= 50 or i % 2 == 0)
    (d,) = of(cands, EventType.OBJECT_DISAPPEARANCE)
    assert (rel(d.t_start_unix), rel(d.t_end_unix)) == (10.0, 12.0)  # the interval is unchanged
    assert rel(d.timestamp_unix) == pytest.approx(22.0)  # frame 110 is the 30th processed frame after 50
    assert d.supporting_values["unseen_frames"] == 30


def test_short_occlusion_does_not_disappear():
    cands = run(lambda i: [] if 20 <= i < 35 else [(1, "person", FAR)], 80)  # 3 s gap, same id returns
    assert of(cands, EventType.OBJECT_DISAPPEARANCE) == []


# ---------------------------------------------------------------- zones

def walk_in(i):  # outside through frame 9 (feet y <= 436), inside from frame 10 (y >= 470)
    return [(3, "person", (700.0, 400.0 + 4 * i if i < 10 else 470.0 + 5 * (i - 10), 150.0))]


def test_zone_entry_after_confirmation_spans_from_last_outside_frame():
    (z,) = of(run(walk_in, 40), EventType.ZONE_ENTRY)
    assert z.zone_id == "aisle_lane"
    assert (rel(z.t_start_unix), rel(z.t_end_unix)) == (1.8, 3.8)  # frame 9 was the last outside


def test_track_born_inside_has_not_entered_and_one_frame_jitter_is_ignored():
    inside = (700.0, 600.0, 150.0)
    assert of(run(lambda i: [(4, "person", inside)], 30), EventType.ZONE_ENTRY) == []
    jitter = lambda i: [(5, "person", (700.0, 450.0 if i == 10 else 430.0, 150.0))]  # noqa: E731
    assert of(run(jitter, 30), EventType.ZONE_ENTRY) == []


def test_zone_exit_is_the_mirror_of_entry():
    out = lambda i: [(6, "person", (700.0, 600.0 if i < 10 else 300.0, 150.0))]  # noqa: E731
    cands = run(out, 30)
    assert len(of(cands, EventType.ZONE_EXIT)) == 1 and of(cands, EventType.ZONE_ENTRY) == []


def test_point_in_polygon():
    assert point_in_polygon(700, 600, ZONE) and not point_in_polygon(700, 400, ZONE)


# ---------------------------------------------------------------- stationary

def walk_stand_walk(i):  # walks frames 0-19, stands frames 20-59 (4.0-11.8 s), walks again
    if i < 20:
        x = 100 + 15 * i
    elif i < 60:
        x = 100 + 15 * 20
    else:
        x = 400 + 15 * (i - 60)
    return [(8, "person", (float(x), 300.0, 150.0))]


def test_stationary_is_backdated_to_motion_stop_and_emitted_at_dwell_end():
    (s,) = of(run(walk_stand_walk, 80), EventType.STATIONARY_OBJECT)
    sv = s.supporting_values
    # Backdating is exact up to eps / walking speed: approach frames already within eps of the standing
    # position are indistinguishable from standing. Here eps = 0.2 * 150 = 30 px at 75 px/s = 0.4 s early.
    assert 4.0 - 0.4 - 0.01 <= rel(s.t_start_unix) <= 4.0
    # Symmetric at the end: the first walking frames stay within eps of the window mean, so the
    # episode ends a few frames late (3 frames x 15 px before a point leaves the 30 px radius).
    assert 11.8 <= rel(s.t_end_unix) <= 11.8 + 0.6 + 0.01
    assert rel(s.timestamp_unix) > rel(s.t_end_unix)  # emitted when motion resumed, never in the future
    assert rel(sv["alert_unix"]) == pytest.approx(rel(s.t_start_unix) + 5.0, abs=0.21)  # alert = stop + T
    assert sv["start_observed"] == 1.0


def test_start_truncated_falls_back_to_first_observation_and_is_flagged():
    """Motion stopped before the stream began: unobservable, so t_start = first observation."""
    standing = lambda i: [(1, "person", (500.0, 300.0, 150.0))] if i < 60 else []  # noqa: E731
    (s,) = of(run(standing, 100), EventType.STATIONARY_OBJECT)
    assert rel(s.t_start_unix) == 0.0 and s.supporting_values["start_observed"] == 0.0
    assert rel(s.t_end_unix) == pytest.approx(11.8)  # closed when the track was gone


def test_episode_open_at_stream_end_is_closed_there():
    (s,) = of(run(lambda i: [(2, "person", (500.0, 300.0, 150.0))] if i >= 10 else [], 60), EventType.STATIONARY_OBJECT)
    assert rel(s.t_start_unix) == 2.0 and rel(s.t_end_unix) == pytest.approx(11.8)
    assert s.supporting_values["start_observed"] == 0.0  # new track already still: stop not observed


def test_slow_drift_within_eps_stays_one_episode_and_short_stops_do_not_fire():
    drift = lambda i: [(3, "person", (500.0 + 0.5 * i, 300.0, 150.0))]  # noqa: E731  # 0.5 px/frame
    assert len(of(run(drift, 150), EventType.STATIONARY_OBJECT)) == 1
    short = lambda i: [(4, "person", (float(100 + 15 * i if i < 10 or i >= 30 else 250), 300.0, 150.0))]  # noqa: E731
    assert of(run(short, 50), EventType.STATIONARY_OBJECT) == []  # 4 s stop < T = 5 s


def test_class_filter_restricts_a_rule():
    cfg = TriggerConfig.from_file(ROOT / "config/triggers.yaml")
    cfg = cfg.model_copy(update={"stationary": cfg.stationary.model_copy(update={"class_filter": ["person"]})})
    carton = lambda i: [(5, "suitcase", (500.0, 600.0, 80.0))]  # noqa: E731
    assert of(run(carton, 60, cfg), EventType.STATIONARY_OBJECT) == []
    assert len(of(run(carton, 60), EventType.STATIONARY_OBJECT)) == 1  # default: any class


def test_every_candidate_has_exactly_one_camera():
    cands = run(lambda i: walk_in(i) + walk_stand_walk(i), 80)
    assert cands and all(c.camera_ids == [CAM] for c in cands)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("stationary:\n  dwell: 5\n", encoding="utf-8")
    with pytest.raises(Exception):
        TriggerConfig.from_file(p)
