"""Track-id churn from recorded SceneStates.

Appearance and disappearance rules fire on track lifecycle events (a track id
is born, a track id stops being matched). Every extra id for the same physical
object is therefore a spurious appearance and a spurious disappearance. This
module counts ids per camera so that can be judged against the number of
distinct people actually visible (an annotator count, supplied by the caller).

There are no ground-truth tracks for Warehouse_026, so this is a churn count,
not tracking accuracy: it cannot detect two people merged into one id.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from models.messages import SceneState


@dataclass(frozen=True)
class TrackLife:
    track_id: str
    label: str  # most frequent label over the track's life
    first_unix: float
    last_unix: float
    frames_seen: int

    def span_s(self, fps: float) -> float:
        return self.last_unix - self.first_unix + 1.0 / fps


@dataclass(frozen=True)
class CameraChurn:
    camera_id: str
    frames: int
    unique_tracks: int
    tracks_by_label: dict[str, int]
    person_tracks: int
    person_tracks_short: int  # person tracks whose span is below short_s
    person_span_median_s: float | None
    max_concurrent_persons: int
    people_visible: int | None  # annotator count, if supplied
    person_ids_per_person: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def track_lives(states: Iterable[SceneState]) -> list[TrackLife]:
    labels: dict[str, Counter[str]] = defaultdict(Counter)
    first: dict[str, float] = {}
    last: dict[str, float] = {}
    seen: Counter[str] = Counter()
    for s in states:
        for t in s.tracks:
            labels[t.track_id][t.label] += 1
            first.setdefault(t.track_id, s.timestamp_unix)
            last[t.track_id] = s.timestamp_unix
            seen[t.track_id] += 1
    return [TrackLife(tid, labels[tid].most_common(1)[0][0], first[tid], last[tid], seen[tid]) for tid in first]


def camera_churn(camera_id: str, states: list[SceneState], *, fps: float, short_s: float = 1.0,
                 people_visible: int | None = None, person_label: str = "person") -> CameraChurn:
    lives = track_lives(states)
    persons = [lf for lf in lives if lf.label == person_label]
    spans = [lf.span_s(fps) for lf in persons]
    concurrent = max((sum(1 for t in s.tracks if t.label == person_label) for s in states), default=0)
    return CameraChurn(
        camera_id=camera_id, frames=len(states), unique_tracks=len(lives),
        tracks_by_label=dict(sorted(Counter(lf.label for lf in lives).items())),
        person_tracks=len(persons), person_tracks_short=sum(1 for x in spans if x < short_s),
        person_span_median_s=round(statistics.median(spans), 2) if spans else None,
        max_concurrent_persons=concurrent, people_visible=people_visible,
        person_ids_per_person=round(len(persons) / people_visible, 2) if people_visible else None,
    )


def churn_report(runs: Mapping[str, list[SceneState]], *, fps: float, short_s: float = 1.0,
                 people_visible: Mapping[str, int] | None = None) -> list[CameraChurn]:
    pv = people_visible or {}
    return [camera_churn(c, runs[c], fps=fps, short_s=short_s, people_visible=pv.get(c)) for c in sorted(runs)]


def table(rows: list[CameraChurn]) -> str:
    head = ("camera", "frames", "ids(all)", "person ids", "person ids <1s", "median person span s",
            "max concurrent", "people visible", "ids/person")
    lines = [" | ".join(head), " | ".join("---" for _ in head)]
    for r in rows:
        lines.append(" | ".join(str(v) for v in (
            r.camera_id, r.frames, r.unique_tracks, r.person_tracks, r.person_tracks_short, r.person_span_median_s,
            r.max_concurrent_persons, r.people_visible if r.people_visible is not None else "-",
            r.person_ids_per_person if r.person_ids_per_person is not None else "-")))
    return "\n".join(lines)


# Distinct people visible per camera over the 60 s wh026 clip, counted by the annotator from the
# 1 Hz frames (data/proc/labelframes). Includes the forklift operator, who is a COCO person.
# Camera_0002 is uncertain by one: a figure at the far end from ~46 s may be a person already counted.
WH026_PEOPLE_VISIBLE: dict[str, int] = {"Camera_0000": 4, "Camera_0001": 3, "Camera_0002": 5, "Camera_0003": 5}
