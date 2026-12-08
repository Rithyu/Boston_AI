"""Cross-camera correlation, Phase 2 implementation of services/correlation_service.py (D-037).

The only component that makes cross-camera claims. It links a disappearance in
camera A to an appearance in camera B != A. A link needs all of:

  * different cameras
  * **class agreement**: the same majority label on both tracks. This is a
    correctness rule for any deployment (a forklift vanishing on one camera never
    links to a person appearing on another, whatever the timing says), it costs
    nothing because the class is already known, and it is not a person-only rule.
    On wh026 it yields person-only behaviour because the answer key's one incident
    is a person (worker_A); that is the evaluation scope, stated separately.
  * timing: the appearance's first sighting lies within [-max_lead_s, +max_gap_s]
    of the disappearance's last sighting (views overlap, so B may pick a person up
    before A loses them)
  * plausible ground geometry: world distance <= max_speed * max(gap, 0) + slack

Linked events are grouped into connected components; each component is one
IncidentRecord. Every incident is TENTATIVE (rule 6) and claims same_object.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from models.events import AgentName, EventStatus, EventType, IdentityStatus
from models.messages import BoundingBox, EventCandidate, EventRecord, IncidentRecord, ObjectTrack, SceneState
from services.correlation_service import GroundProjector, IncidentCorrelator


class HomographyGroundProjector(GroundProjector):
    """Bottom-centre of a working-resolution box -> calibration world plane (rescaled per D-016)."""

    def __init__(self, registry, image_size: tuple[int, int] = (1280, 720)):
        self._reg = registry
        self._size = image_size

    def to_world(self, camera_id: str, bbox: BoundingBox) -> tuple[float, float] | None:
        try:
            cam = self._reg[camera_id]
        except KeyError:
            return None
        u, v = bbox.bottom_center
        return cam.image_to_world(u, v, self._size)


class TrackFacts:
    """Per-track snapshots: what each track looked like and when (the role Memory's TrackFacts plays).

    Built offline from recorded SceneStates. A track's class is its majority label, the definition the
    Trigger uses too.
    """

    def __init__(self, snapshots: Mapping[str, list[tuple[float, ObjectTrack]]]):
        self._snap = {k: sorted(v, key=lambda x: x[0]) for k, v in snapshots.items() if v}
        self._label = {k: Counter(t.label for _, t in v).most_common(1)[0][0] for k, v in self._snap.items()}

    @classmethod
    def from_scene_states(cls, runs: Mapping[str, Iterable[SceneState]]) -> TrackFacts:
        snaps: dict[str, list[tuple[float, ObjectTrack]]] = defaultdict(list)
        for states in runs.values():
            for s in states:
                for t in s.tracks:
                    snaps[t.track_id].append((s.timestamp_unix, t))
        return cls(snaps)

    def label(self, track_id: str) -> str | None:
        return self._label.get(track_id)

    def at(self, track_id: str, t: float) -> ObjectTrack | None:
        snaps = self._snap.get(track_id)
        return min(snaps, key=lambda x: abs(x[0] - t))[1] if snaps else None


class CorrelationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_gap_s: float = Field(default=5.0, gt=0, description="appearance may follow the disappearance by up to this")
    max_lead_s: float = Field(default=2.0, ge=0, description="appearance may precede it by this (overlapping views)")
    max_speed_mps: float = Field(default=2.5, gt=0, description="brisk walk, calibration units per second")
    slack_m: float = Field(default=3.0, ge=0, description="allowance for ground-projection error")


@dataclass(frozen=True)
class Link:
    disappearance_id: str
    appearance_id: str
    label: str
    gap_s: float
    distance: float


class TransitionCorrelator(IncidentCorrelator):
    def __init__(self, facts: TrackFacts, projector: GroundProjector, config: CorrelationConfig | None = None):
        self.facts = facts
        self.projector = projector
        self.cfg = config or CorrelationConfig()

    def _ground(self, rec: EventRecord, t: float) -> tuple[float, float] | None:
        snap = self.facts.at(rec.candidate.object_ids[0], t)
        return self.projector.to_world(rec.camera_id, snap.bbox) if snap else None

    def link(self, d: EventRecord, a: EventRecord) -> Link | None:
        cd, ca = d.candidate, a.candidate
        if cd.event_type is not EventType.OBJECT_DISAPPEARANCE or ca.event_type is not EventType.OBJECT_APPEARANCE:
            return None
        if not cd.object_ids or not ca.object_ids or cd.camera_id == ca.camera_id:
            return None
        label = self.facts.label(cd.object_ids[0])
        if label is None or label != self.facts.label(ca.object_ids[0]):
            return None  # class agreement
        gap = ca.t_start_unix - cd.t_start_unix  # first seen in B minus last seen in A
        if not -self.cfg.max_lead_s <= gap <= self.cfg.max_gap_s:
            return None
        pd, pa = self._ground(d, cd.t_start_unix), self._ground(a, ca.t_start_unix)
        if pd is None or pa is None:
            return None  # geometry cannot be checked, so the link is not established
        dist = math.dist(pd, pa)
        if dist > self.cfg.max_speed_mps * max(gap, 0.0) + self.cfg.slack_m:
            return None
        return Link(d.event_id, a.event_id, label, round(gap, 3), round(dist, 3))

    def links(self, records: Sequence[EventRecord]) -> list[Link]:
        ds = [r for r in records if r.candidate.event_type is EventType.OBJECT_DISAPPEARANCE]
        aps = [r for r in records if r.candidate.event_type is EventType.OBJECT_APPEARANCE]
        return [lk for d in ds for a in aps if (lk := self.link(d, a)) is not None]

    def group(self, records: Sequence[EventRecord]) -> list[IncidentRecord]:
        """Offline batch: one incident per connected component of links."""
        by_id = {r.event_id: r for r in records}
        lks = self.links(records)
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x

        for lk in lks:
            parent[find(lk.disappearance_id)] = find(lk.appearance_id)
        comps: dict[str, list[str]] = defaultdict(list)
        for eid in sorted(parent):
            comps[find(eid)].append(eid)
        out = []
        for members in sorted(comps.values(), key=lambda m: min(by_id[e].candidate.t_start_unix for e in m)):
            mine = [lk for lk in lks if lk.disappearance_id in members]
            out.append(self._incident([by_id[e] for e in members], mine))
        return out

    def correlate(self, new_event: EventRecord, recent: Sequence[EventRecord]) -> IncidentRecord | None:
        """Incremental form: an incident linking new_event with every recent event it links to."""
        lks = [lk for r in recent for lk in (self.link(new_event, r), self.link(r, new_event)) if lk is not None]
        if not lks:
            return None
        ids = {new_event.event_id} | {lk.disappearance_id for lk in lks} | {lk.appearance_id for lk in lks}
        by_id = {r.event_id: r for r in [*recent, new_event]}
        return self._incident([by_id[e] for e in sorted(ids)], lks)

    def _incident(self, members: list[EventRecord], lks: list[Link]) -> IncidentRecord:
        members = sorted(members, key=lambda r: (r.candidate.t_start_unix, r.camera_id))
        parts = [f"{lk.label}: gap {lk.gap_s:+.1f} s, ground distance {lk.distance:.1f}" for lk in lks]
        return IncidentRecord(
            camera_id=members[0].camera_id, timestamp_unix=max(r.candidate.timestamp_unix for r in members),
            source_agent=AgentName.CORRELATION, event_ids=[r.event_id for r in members],
            camera_ids=list(dict.fromkeys(r.camera_id for r in members)), same_object=True,
            identity_status=IdentityStatus.TENTATIVE,
            rationale=("class-agreeing disappearance->appearance links across cameras; " + "; ".join(parts))[:1000])


def records_from_candidates(cands: Iterable[EventCandidate]) -> list[EventRecord]:
    """Offline stand-in for Memory: each saved candidate as a RECORDED EventRecord."""
    return [EventRecord(camera_id=c.camera_id, timestamp_unix=c.timestamp_unix, source_agent=AgentName.MEMORY,
                        event_id=c.message_id, status=EventStatus.RECORDED, candidate=c) for c in cands]


# =============================================================================== one-to-one (D-045, D-050)

class OneToOneConfig(BaseModel):
    """Every value is reused from an earlier decision (D-045); none was set against the answer key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_s: float = Field(default=2.0, gt=0, description="simultaneity window (triggers.yaml event_window_s)")
    group_m: float = Field(default=3.0, ge=0, description="grouping distance on the ground (D-037 slack_m)")
    slack_m: float = Field(default=3.0, ge=0, description="ground-projection allowance in transit checks (D-037)")
    speed_min_mps: float = Field(default=0.5, gt=0, description="slowest plausible walk (PHASES Phase 6)")
    speed_max_mps: float = Field(default=2.5, gt=0, description="fastest plausible walk (D-037)")
    speed_nominal_mps: float = Field(default=1.4, gt=0, description="assignment cost reference (PHASES Phase 6)")


@dataclass(frozen=True)
class Transition:
    """One departure (grouped disappearances) or arrival (grouped appearances): at most one event per camera."""

    kind: str                      # "departure" | "arrival"
    records: tuple[EventRecord, ...]
    label: str
    t: float                       # departure: latest last sighting; arrival: earliest first sighting
    point: tuple[float, float] | None

    @property
    def cameras(self) -> frozenset[str]:
        return frozenset(r.camera_id for r in self.records)


@dataclass(frozen=True)
class Match:
    departure: Transition
    arrival: Transition
    gap_s: float
    distance: float
    cost: float


class OneToOneCorrelator(IncidentCorrelator):
    """Group simultaneous co-located same-class transitions, then match departures to arrivals one-to-one.

    1. Grouping: disappearances (and, separately, appearances) of the same class on cameras that see a common
       patch of floor, within window_s of each other and group_m on the ground of every member, form one
       transition, at most one event per camera. Greedy in time order; ties broken by distance, then id.
    2. Matching: a departure and an arrival on disjoint camera sets and of the same class can match if the
       arrival is not more than window_s before the departure and the implied walk is plausible:
       speed_min * gap - slack <= distance <= speed_max * max(gap, 0) + slack. Among plausible pairs, a minimum
       cost assignment (cost = |gap - distance / speed_nominal|, seconds off a nominal walk) picks each
       departure and each arrival at most once, so incidents cannot chain.
    3. Each match is one incident: its events in time order, identity TENTATIVE, same_object true.
    """

    def __init__(self, facts: TrackFacts, projector: GroundProjector, overlaps, config: OneToOneConfig | None = None):  # type: ignore[no-untyped-def]
        """overlaps: CameraRegistry.ground_overlap() (anything with overlaps(a, b) -> bool)."""
        self.facts, self.projector, self.overlaps = facts, projector, overlaps
        self.cfg = config or OneToOneConfig()

    def _point(self, rec: EventRecord) -> tuple[float, float] | None:
        c = rec.candidate
        snap = self.facts.at(c.object_ids[0], c.t_start_unix) if c.object_ids else None
        return self.projector.to_world(rec.camera_id, snap.bbox) if snap else None

    def transitions(self, records: Sequence[EventRecord]) -> list[Transition]:
        out: list[Transition] = []
        for etype, kind in ((EventType.OBJECT_DISAPPEARANCE, "departure"), (EventType.OBJECT_APPEARANCE, "arrival")):
            evs = sorted((r for r in records if r.candidate.event_type is etype and r.candidate.object_ids),
                         key=lambda r: (r.candidate.t_start_unix, r.camera_id, r.event_id))
            groups: list[list[tuple[EventRecord, tuple[float, float] | None, str]]] = []
            for r in evs:
                label, pt = self.facts.label(r.candidate.object_ids[0]), self._point(r)
                if label is None:
                    continue
                best, best_key = None, None
                if pt is not None:
                    for g in groups:
                        if g[0][2] != label or any(m.camera_id == r.camera_id for m, _, _ in g):
                            continue
                        ok = all(q is not None and self.overlaps.overlaps(m.camera_id, r.camera_id)
                                 and abs(m.candidate.t_start_unix - r.candidate.t_start_unix) <= self.cfg.window_s
                                 and math.dist(q, pt) <= self.cfg.group_m for m, q, _ in g)
                        if ok:
                            key = (max(math.dist(q, pt) for _, q, _ in g), g[0][0].event_id)  # type: ignore[arg-type]
                            if best_key is None or key < best_key:
                                best, best_key = g, key
                if best is None:
                    groups.append([(r, pt, label)])
                else:
                    best.append((r, pt, label))
            for g in groups:
                pts = [q for _, q, _ in g if q is not None]
                ts = [m.candidate.t_start_unix for m, _, _ in g]
                out.append(Transition(kind, tuple(m for m, _, _ in g), g[0][2],
                                      max(ts) if kind == "departure" else min(ts),
                                      (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
                                      if pts else None))
        return out

    def plausible(self, d: Transition, a: Transition) -> Match | None:
        c = self.cfg
        if d.label != a.label or d.cameras & a.cameras or d.point is None or a.point is None:
            return None
        gap = a.t - d.t
        if gap < -c.window_s:
            return None
        dist = math.dist(d.point, a.point)
        if not c.speed_min_mps * gap - c.slack_m <= dist <= c.speed_max_mps * max(gap, 0.0) + c.slack_m:
            return None
        return Match(d, a, round(gap, 3), round(dist, 3), abs(gap - dist / c.speed_nominal_mps))

    def matches(self, records: Sequence[EventRecord]) -> list[Match]:
        import lap
        import numpy as np

        trs = self.transitions(records)
        deps = [t for t in trs if t.kind == "departure"]
        arrs = [t for t in trs if t.kind == "arrival"]
        cand = {(i, j): m for i, d in enumerate(deps) for j, a in enumerate(arrs) if (m := self.plausible(d, a))}
        if not cand:
            return []
        big = 1e6  # marks "not plausible"; any plausible cost is far below it
        cost = np.full((len(deps), len(arrs)), big)
        for (i, j), m in cand.items():
            cost[i, j] = m.cost
        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=big / 2)
        out = [cand[(i, int(j))] for i, j in enumerate(x) if j >= 0 and (i, int(j)) in cand]
        return sorted(out, key=lambda m: (m.departure.t, m.arrival.t))

    def group(self, records: Sequence[EventRecord]) -> list[IncidentRecord]:
        return [self._incident(m) for m in self.matches(records)]

    def correlate(self, new_event: EventRecord, recent: Sequence[EventRecord]) -> IncidentRecord | None:
        """Incremental form: the incident containing new_event when it and the recent events are matched together."""
        for m in self.matches([*recent, new_event]):
            if any(r.event_id == new_event.event_id for r in (*m.departure.records, *m.arrival.records)):
                return self._incident(m)
        return None

    def _incident(self, m: Match) -> IncidentRecord:
        members = sorted((*m.departure.records, *m.arrival.records), key=lambda r: (r.candidate.t_start_unix, r.camera_id))
        speed = f"{m.distance / m.gap_s:.1f} m/s" if m.gap_s > 0 else "simultaneous"
        why = (f"{m.departure.label}: departure from {', '.join(sorted(m.departure.cameras))} "
               f"({len(m.departure.records)} view{'s' if len(m.departure.records) != 1 else ''}) -> arrival on "
               f"{', '.join(sorted(m.arrival.cameras))} ({len(m.arrival.records)} view"
               f"{'s' if len(m.arrival.records) != 1 else ''}); gap {m.gap_s:+.1f} s, ground distance "
               f"{m.distance:.1f}, implied {speed}; one-to-one match, identity tentative (no appearance re-id)")
        return IncidentRecord(
            camera_id=members[0].camera_id, timestamp_unix=max(r.candidate.timestamp_unix for r in members),
            source_agent=AgentName.CORRELATION, event_ids=[r.event_id for r in members],
            camera_ids=list(dict.fromkeys(r.camera_id for r in members)), same_object=True,
            identity_status=IdentityStatus.TENTATIVE, rationale=why[:1000])
