"""Floor-plane multi-camera tracking (Review Phase 2 Step 7, D-066).

Per-camera trackers give ids like "Camera_0000:18" that mean nothing to another camera, and they fragment: one
walk can become two or three ids on one camera (D-035, D-050e). All four Warehouse_026 cameras look at one floor,
and every pair overlaps (D-050a), so a person is usually seen by two or three cameras at once. This module puts
every person sighting on the floor through the calibration homography (the box's bottom-centre, as the
correlators do) and follows people there, giving each one a global id ("G3") that spans cameras and fragments.

No appearance is used. Two sightings belong together only because they stand on the same patch of floor at the
same moment, or because one could have walked to the other in the time between them. So identity across cameras
is TENTATIVE, always (CLAUDE.md); the global id is a floor-plane hypothesis, not a re-identification.

Assignment is per local track: a local track id belongs to at most one global track for its whole life, except
when it collides with another local track of the same camera in the same global track (two people cannot be one
camera's one person); then the shorter member leaves and is assigned afresh.

Gates (none was set against the answer key):
  merge_m       0.75 m  same moment, same person. Owner decision 2026-12-08 (D-066) from the measured cross-camera
                        agreement: of 1,366 person sightings (YOLOE, stepped), 1,127 had another camera's sighting
                        within 0.75 m, then counts fall from 187 (0.50-0.75 m) to 19 (0.75-1.00 m). The borrowed
                        3 m event-grouping value joined different people working about 1 m apart.
  slack_m       0.75 m  projection allowance on a re-acquisition: the same measured agreement (owner, D-066)
  speed_max_mps 2.5     fastest plausible walk (OneToOneConfig.speed_max_mps, D-037)
  keep_s        6.0 s   how long an unseen person is remembered: the tracker's own buffer, 30 frames at 5 fps (D-045)
  cohere_s      2.0 s   two global tracks within merge_m of each other this long are one person
                        (the simultaneity window, triggers.yaml event_window_s, OneToOneConfig.window_s)

Two global tracks merge only if no camera ever held a local track of each at the same time: two people side by
side are seen as two tracks by the camera that sees both, so they never merge.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from models.events import IdentityStatus, TrackState
from models.messages import SceneState


class GroundTrackerConfig(BaseModel):
    """Every value is reused from an earlier decision (module docstring); none was set against the answer key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    merge_m: float = Field(default=0.75, gt=0, description="same moment, same person (measured, owner, D-066)")
    slack_m: float = Field(default=0.75, ge=0, description="projection allowance on re-acquisition (same, D-066)")
    speed_max_mps: float = Field(default=2.5, gt=0, description="fastest plausible walk (OneToOneConfig.speed_max_mps)")
    keep_s: float = Field(default=6.0, gt=0, description="tracker buffer: 30 frames at the working 5 fps (D-045)")
    cohere_s: float = Field(default=2.0, gt=0, description="co-located this long = one person (event_window_s)")
    labels: tuple[str, ...] = Field(default=("person",), description="classes followed on the floor")
    bottom_margin_px: float = Field(default=2.0, ge=0, description="a box this close to the image bottom is cut off")


@dataclass(frozen=True)
class Sighting:
    """One active per-camera track at one instant, put on the floor."""

    t: float
    camera_id: str
    track_id: str
    label: str
    xy: tuple[float, float]
    reliable: bool  # False when the box is cut off by the bottom of the image: its foot point is not the feet


@dataclass
class Member:
    track_id: str
    camera_id: str
    first_t: float
    last_t: float


@dataclass
class GlobalTrack:
    gid: str
    label: str
    members: dict[str, Member] = field(default_factory=dict)
    last_t: float = -math.inf
    last_xy: tuple[float, float] | None = None
    path: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x, y): mean of reliable sightings

    @property
    def cameras(self) -> list[str]:
        return sorted({m.camera_id for m in self.members.values()})

    def to_dict(self, t0: float = 0.0) -> dict[str, object]:
        return {"gid": self.gid, "label": self.label, "identity_status": IdentityStatus.TENTATIVE.value,
                "cameras": self.cameras,
                "first_t": round(min(m.first_t for m in self.members.values()) - t0, 3) if self.members else None,
                "last_t": round(self.last_t - t0, 3) if self.members else None,
                "members": [{"track_id": m.track_id, "camera_id": m.camera_id, "first_t": round(m.first_t - t0, 3),
                             "last_t": round(m.last_t - t0, 3)}
                            for m in sorted(self.members.values(), key=lambda m: (m.first_t, m.track_id))],
                "path": [[round(t - t0, 3), round(x, 3), round(y, 3)] for t, x, y in self.path]}


class GroundTracker:
    """Incremental: call update() once per synchronised instant, in time order."""

    def __init__(self, config: GroundTrackerConfig | None = None):
        self.cfg = config or GroundTrackerConfig()
        self.tracks: dict[str, GlobalTrack] = {}
        self.of_local: dict[str, str] = {}  # local track id -> global id
        self._n = 0
        self.splits = 0  # same-camera collisions resolved by moving the shorter member out
        self.merges = 0  # global tracks found to be one person (co-located for cohere_s) and joined
        self._co: dict[tuple[str, str], float] = {}  # pair of global ids -> time they started standing together

    # ------------------------------------------------------------------ helpers
    def _new(self, label: str) -> GlobalTrack:
        self._n += 1
        g = GlobalTrack(gid=f"G{self._n}", label=label)
        self.tracks[g.gid] = g
        return g

    def _alive(self, g: GlobalTrack, t: float) -> bool:
        return t - g.last_t <= self.cfg.keep_s + 1e-9

    def _attach(self, g: GlobalTrack, s: Sighting) -> None:
        m = g.members.get(s.track_id)
        if m is None:
            g.members[s.track_id] = Member(s.track_id, s.camera_id, s.t, s.t)
        else:
            m.last_t = s.t
        self.of_local[s.track_id] = g.gid

    def _detach(self, g: GlobalTrack, track_id: str) -> None:
        g.members.pop(track_id, None)
        self.of_local.pop(track_id, None)
        self.splits += 1

    # ------------------------------------------------------------------ the step
    def update(self, t: float, sightings: Sequence[Sighting]) -> dict[str, str]:
        """Assign this instant's sightings; returns local track id -> global id for every assigned sighting."""
        import lap
        import numpy as np

        sights = [s for s in sightings if s.label in self.cfg.labels]
        here: dict[str, list[Sighting]] = defaultdict(list)  # gid -> sightings assigned at t
        pending: list[Sighting] = []

        # 1. a local track keeps its global id (sticky), unless its global track already has this camera here
        for s in sorted(sights, key=lambda s: (s.camera_id, s.track_id)):
            gid = self.of_local.get(s.track_id)
            if gid is None:
                pending.append(s)
                continue
            g = self.tracks[gid]
            clash = next((o for o in here[gid] if o.camera_id == s.camera_id), None)
            if clash is not None:  # two local tracks of one camera in one person: the shorter member leaves
                mine, theirs = g.members[s.track_id], g.members[clash.track_id]
                loser = s if (mine.last_t - mine.first_t, s.track_id) < (theirs.last_t - theirs.first_t,
                                                                          clash.track_id) else clash
                self._detach(g, loser.track_id)
                if loser is clash:
                    here[gid].remove(clash)
                    here[gid].append(s)
                    self._attach(g, s)
                pending.append(loser)
                continue
            here[gid].append(s)
            self._attach(g, s)

        def position(gid: str) -> tuple[float, float] | None:
            pts = [s.xy for s in here.get(gid, []) if s.reliable] or [s.xy for s in here.get(gid, [])]
            if pts:
                return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            return self.tracks[gid].last_xy

        # 2. new local tracks, one camera at a time: join a global track that is here (same spot, same moment) or
        #    was here recently (reachable at walking speed), else start one. Unreliable foot points never start one
        #    and never join by position; they wait until the box is whole.
        by_cam: dict[str, list[Sighting]] = defaultdict(list)
        for s in pending:
            if s.reliable:
                by_cam[s.camera_id].append(s)
        for cam in sorted(by_cam):
            rows = sorted(by_cam[cam], key=lambda s: s.track_id)
            cols = [g for g in self.tracks.values()
                    if (g.gid in here or self._alive(g, t)) and g.label in {s.label for s in rows}
                    and not any(o.camera_id == cam for o in here.get(g.gid, []))]
            chosen: dict[int, GlobalTrack] = {}
            if cols:
                big = 1e6
                cost = np.full((len(rows), len(cols)), big)
                for i, s in enumerate(rows):
                    for j, g in enumerate(cols):
                        p = position(g.gid)
                        if p is None or g.label != s.label:
                            continue
                        d = math.dist(s.xy, p)
                        gate = (self.cfg.merge_m if here.get(g.gid)
                                else self.cfg.speed_max_mps * max(t - g.last_t, 0.0) + self.cfg.slack_m)
                        if d <= gate:
                            cost[i, j] = d
                _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=big / 2)
                chosen = {i: cols[int(j)] for i, j in enumerate(x) if j >= 0 and cost[i, int(j)] < big}
            for i, s in enumerate(rows):
                g = chosen.get(i) or self._new(s.label)
                here[g.gid].append(s)
                self._attach(g, s)

        # 3. move every global track seen now
        for gid, ss in here.items():
            if not ss:
                continue
            g = self.tracks[gid]
            g.last_t = t
            p = position(gid)
            if p is not None and any(s.reliable for s in ss):
                g.last_xy = p
                g.path.append((t, p[0], p[1]))
        self._merge(t, here)
        return {s.track_id: self.of_local[s.track_id] for ss in here.values() for s in ss}

    @staticmethod
    def _compatible(a: GlobalTrack, b: GlobalTrack) -> bool:
        """No camera held a member of each at overlapping times."""
        for ma in a.members.values():
            for mb in b.members.values():
                if ma.camera_id == mb.camera_id and ma.first_t <= mb.last_t and mb.first_t <= ma.last_t:
                    return False
        return True

    def _merge(self, t: float, here: Mapping[str, list[Sighting]]) -> None:
        now = sorted((gid for gid, ss in here.items() if ss and gid in self.tracks), key=lambda g: int(g[1:]))
        seen: set[tuple[str, str]] = set()
        for i, ga in enumerate(now):
            for gb in now[i + 1:]:
                a, b = self.tracks.get(ga), self.tracks.get(gb)
                if a is None or b is None or a.label != b.label or a.last_xy is None or b.last_xy is None:
                    continue
                pair = (ga, gb)
                if math.dist(a.last_xy, b.last_xy) > self.cfg.merge_m or not self._compatible(a, b):
                    continue
                seen.add(pair)
                start = self._co.setdefault(pair, t)
                if t - start + 1e-9 >= self.cfg.cohere_s:
                    self._join(a, b)
        self._co = {p: s for p, s in self._co.items() if p in seen and all(g in self.tracks for g in p)}

    def _join(self, keep: GlobalTrack, gone: GlobalTrack) -> None:
        """gone (the younger id) becomes part of keep; their floor paths are averaged where both have a point."""
        for tid, m in gone.members.items():
            keep.members[tid] = m
            self.of_local[tid] = keep.gid
        pts: dict[float, list[tuple[float, float]]] = defaultdict(list)
        for t, x, y in (*keep.path, *gone.path):
            pts[t].append((x, y))
        keep.path = [(t, sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v)) for t, v in sorted(pts.items())]
        if gone.last_t >= keep.last_t:
            keep.last_t, keep.last_xy = gone.last_t, gone.last_xy
        del self.tracks[gone.gid]
        self.merges += 1

    # ------------------------------------------------------------------ results
    def global_tracks(self) -> list[GlobalTrack]:
        return [g for g in self.tracks.values() if g.members]

    def summary(self) -> dict[str, object]:
        gs = self.global_tracks()
        return {"global_tracks": len(gs), "local_tracks": len(self.of_local),
                "multi_camera": sum(1 for g in gs if len(g.cameras) > 1),
                "joined_fragments": sum(len(g.members) - len({m.camera_id for m in g.members.values()})
                                        for g in gs),
                "splits": self.splits, "merges": self.merges}


# ---------------------------------------------------------------------- inputs

def sightings_at(states: Iterable[SceneState], projector, labels: Iterable[str], image_size: tuple[int, int],
                 bottom_margin_px: float = 2.0) -> list[Sighting]:
    """Active tracks of the given classes in these SceneStates (one instant), put on the floor."""
    wanted, out = set(labels), []
    for st in states:
        for tr in st.tracks:
            if tr.state is not TrackState.ACTIVE or tr.label not in wanted:
                continue
            xy = projector.to_world(tr.camera_id, tr.bbox)
            if xy is None:
                continue
            out.append(Sighting(st.timestamp_unix, tr.camera_id, tr.track_id, tr.label, xy,
                                tr.bbox.y2 < image_size[1] - bottom_margin_px))
    return out


def track_scene(runs: Mapping[str, Sequence[SceneState]], projector, image_size: tuple[int, int],
                config: GroundTrackerConfig | None = None) -> GroundTracker:
    """Run the tracker over recorded SceneStates (camera -> states), instant by instant."""
    gt = GroundTracker(config)
    by_t: dict[float, list[SceneState]] = defaultdict(list)
    for states in runs.values():
        for st in states:
            by_t[round(st.timestamp_unix, 6)].append(st)
    for t in sorted(by_t):
        gt.update(t, sightings_at(by_t[t], projector, gt.cfg.labels, image_size, gt.cfg.bottom_margin_px))
    return gt


# ---------------------------------------------------------------------- hand-offs from global tracks

class GroundTrackCorrelator:
    """Cross-camera incidents read off the floor-plane tracks (D-066), the alternative to OneToOneCorrelator.

    For each global track, its per-camera disappearance events within window_s of each other form one departure
    (at most one event per camera), its appearance events likewise one arrival. A departure and the next arrival
    of the same global track on a disjoint camera set, starting no more than window_s before the departure, are
    one hand-off incident. The link is the floor-plane track itself, so identity stays TENTATIVE."""

    def __init__(self, tracker: GroundTracker, window_s: float = 2.0):
        """window_s: the simultaneity window (triggers.yaml event_window_s, OneToOneConfig.window_s)."""
        self.gt, self.window_s = tracker, window_s

    def _clusters(self, recs: list) -> list[list]:  # type: ignore[type-arg]
        out: list[list] = []  # type: ignore[type-arg]
        for r in sorted(recs, key=lambda r: (r.candidate.t_start_unix, r.camera_id, r.event_id)):
            for c in out:
                if (all(m.camera_id != r.camera_id for m in c)
                        and r.candidate.t_start_unix - c[0].candidate.t_start_unix <= self.window_s):
                    c.append(r)
                    break
            else:
                out.append([r])
        return out

    def group(self, records: Sequence) -> list:  # type: ignore[type-arg]
        from models.events import EventType

        by_gid: dict[str, dict[str, list]] = defaultdict(lambda: {"dep": [], "arr": []})  # type: ignore[type-arg]
        for r in records:
            c = r.candidate
            if not c.object_ids or c.event_type not in (EventType.OBJECT_DISAPPEARANCE, EventType.OBJECT_APPEARANCE):
                continue
            gid = self.gt.of_local.get(c.object_ids[0])
            if gid is not None:
                by_gid[gid]["dep" if c.event_type is EventType.OBJECT_DISAPPEARANCE else "arr"].append(r)
        incidents = []
        for gid in sorted(by_gid, key=lambda g: int(g[1:])):
            deps, arrs = self._clusters(by_gid[gid]["dep"]), self._clusters(by_gid[gid]["arr"])
            used: set[int] = set()
            for d in deps:
                d_t = max(r.candidate.t_start_unix for r in d)
                d_cams = {r.camera_id for r in d}
                for j, a in enumerate(arrs):
                    a_t = min(r.candidate.t_start_unix for r in a)
                    if j in used or a_t < d_t - self.window_s or d_cams & {r.camera_id for r in a}:
                        continue
                    used.add(j)
                    incidents.append(self._incident(gid, d, a, a_t - d_t))
                    break
        return incidents

    def _incident(self, gid: str, dep: list, arr: list, gap: float):  # type: ignore[no-untyped-def,type-arg]
        from models.events import AgentName
        from models.messages import IncidentRecord

        g = self.gt.tracks[gid]
        members = sorted((*dep, *arr), key=lambda r: (r.candidate.t_start_unix, r.camera_id))
        views = lambda xs: f"{len(xs)} view{'s' if len(xs) != 1 else ''}"  # noqa: E731
        why = (f"{g.label}: departure from {', '.join(sorted({r.camera_id for r in dep}))} ({views(dep)}) -> arrival "
               f"on {', '.join(sorted({r.camera_id for r in arr}))} ({views(arr)}); gap {gap:+.1f} s; one floor-plane "
               f"track {gid} across {', '.join(g.cameras)}, identity tentative (no appearance re-id)")
        return IncidentRecord(
            camera_id=members[0].camera_id, timestamp_unix=max(r.candidate.timestamp_unix for r in members),
            source_agent=AgentName.CORRELATION, event_ids=[r.event_id for r in members],
            camera_ids=list(dict.fromkeys(r.camera_id for r in members)), same_object=True,
            identity_status=IdentityStatus.TENTATIVE, rationale=why[:1000])
