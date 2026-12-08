"""Per-camera track rules: appearance, disappearance, zone entry/exit, stationary.

Every rule sees one camera's tracks and emits EventCandidates with exactly one
camera_id (D-030). Parameters come from config/triggers.yaml (D-036). Rules are
pure and synchronous (fast loop, rule 2): state in, candidates out.

A candidate cannot describe the future (t_end <= timestamp). Rules therefore
emit an event once its interval has fully happened:

  * appearance     [first seen, first seen + W], emitted at first seen + W if the
                   track was matched in >= min_frames frames by then
  * disappearance  [last seen, last seen + W], emitted once the track has gone
                   unmatched for gone_after_frames of its camera's processed frames
                   (the tracker's own buffer, D-045). Counted in frames, not seconds,
                   so frames the realtime clock drops do not count as unmatched.
  * zone entry/exit [last frame on the old side, + W], emitted after the new side
                   held for confirm_frames frames and W has elapsed
  * stationary     [motion stopped, dwell end], emitted at dwell end (motion
                   resumes, track gone, or stream end); the alert time travels in
                   supporting_values["alert_unix"] (D-032). If the track was
                   already still at its first observation, motion stopping was
                   not observed, t_start is that first observation and
                   supporting_values["start_observed"] = 0.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agents.base import TriggerAgent, TriggerRule
from models.events import AgentName, AgentState, EventType, LoopSide
from models.messages import GLOBAL_CAMERA_ID, AgentStatus, EventCandidate, EvidenceRef, ObjectTrack, SceneState
from models.schemas import SceneConfig

_EPS = 1e-6


# --------------------------------------------------------------------------- configuration

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AppearanceCfg(_Strict):
    enabled: bool = True
    priority: int = Field(default=5, ge=0, le=9)
    class_filter: list[str] = Field(default_factory=list)
    min_frames: int = Field(default=3, ge=1)


class DisappearanceCfg(_Strict):
    enabled: bool = True
    priority: int = Field(default=5, ge=0, le=9)
    class_filter: list[str] = Field(default_factory=list)
    min_frames: int = Field(default=3, ge=1)
    gone_after_frames: int = Field(default=30, ge=1, description="processed frames of this camera unmatched (D-045)")


class ZoneCfg(_Strict):
    enabled: bool = True
    priority: int = Field(default=5, ge=0, le=9)
    class_filter: list[str] = Field(default_factory=list)
    confirm_frames: int = Field(default=2, ge=1)


class StationaryCfg(_Strict):
    enabled: bool = True
    priority: int = Field(default=5, ge=0, le=9)
    class_filter: list[str] = Field(default_factory=list)
    dwell_s: float = Field(default=5.0, gt=0)
    eps_frac: float = Field(default=0.2, gt=0)


class TriggerConfig(_Strict):
    event_window_s: float = Field(default=2.0, gt=0)
    appearance: AppearanceCfg = AppearanceCfg()
    disappearance: DisappearanceCfg = DisappearanceCfg()
    zone: ZoneCfg = ZoneCfg()
    stationary: StationaryCfg = StationaryCfg()

    @classmethod
    def from_file(cls, path: Path) -> TriggerConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def _allowed(label: str, class_filter: Sequence[str]) -> bool:
    return not class_filter or label in class_filter


def point_in_polygon(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    """Even-odd ray casting. Points on an edge may fall either way; zone rules absorb that with confirm_frames."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xc:
                inside = not inside
    return inside


# --------------------------------------------------------------------------- per-track state

@dataclass
class _Obs:
    t: float
    x: float  # bottom-centre
    y: float
    h: float  # box height
    ev: EvidenceRef


@dataclass
class _ZoneState:
    side: str | None = None  # "in" / "out", confirmed
    last_side_t: float | None = None
    last_side_ev: EvidenceRef | None = None
    run: int = 0  # consecutive frames on the other side
    cross_t: float | None = None
    cross_ev: EvidenceRef | None = None


@dataclass
class _Episode:
    start_t: float
    start_ev: EvidenceRef
    alert_t: float
    start_observed: bool
    last_still_t: float
    last_ev: EvidenceRef
    eps_px: float


@dataclass
class _Track:
    track_id: str
    first: _Obs
    last: _Obs
    preexisting: bool
    labels: Counter[str] = field(default_factory=Counter)
    confs: list[float] = field(default_factory=list)
    frames: int = 0
    frames_in_window: int = 0
    last_frame_no: int = 0  # the camera's processed-frame count when this track was last matched
    appearance_done: bool = False
    disappearance_done: bool = False
    zones: dict[str, _ZoneState] = field(default_factory=dict)
    window: deque[_Obs] = field(default_factory=deque)
    episode: _Episode | None = None

    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0]

    @property
    def confidence(self) -> float:
        return max(0.0, min(1.0, statistics.fmean(self.confs)))


@dataclass
class _Pending:
    emit_after: float
    kwargs: dict


@dataclass
class _Camera:
    first_t: float
    zones: dict[str, list[list[float]]]
    tracks: dict[str, _Track] = field(default_factory=dict)
    pending: list[_Pending] = field(default_factory=list)
    period: float | None = None  # smallest frame gap seen
    last_t: float | None = None
    frames: int = 0  # SceneStates processed for this camera (dropped frames are never processed)


# --------------------------------------------------------------------------- the agent

class TrackRuleTrigger(TriggerAgent):
    """All four track rules in one agent, with per-camera state."""

    def __init__(self, config: TriggerConfig, scene: SceneConfig):
        self.cfg = config
        self._zones = {c.camera_id: {z.zone_id: [list(p) for p in z.polygon] for z in c.zones} for c in scene.cameras}
        self._cams: dict[str, _Camera] = {}
        self._counts: Counter[str] = Counter()
        self._states = 0

    # -- TriggerAgent interface
    @property
    def rules(self) -> Sequence[TriggerRule]:
        return ()  # the rules are implemented inline; their parameters are in self.cfg

    def status(self) -> AgentStatus:
        return AgentStatus(
            camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.TRIGGER,
            agent=AgentName.TRIGGER, loop=LoopSide.FAST,
            state=AgentState.RUNNING if self._states else AgentState.STARTING,
            counters={"scene_states": self._states, **{f"emitted_{k}": v for k, v in self._counts.items()}},
        )

    def on_tick(self, now_scene_unix: float) -> list[EventCandidate]:
        return []  # every rule advances on its own camera's SceneStates

    def on_scene_state(self, state: SceneState) -> list[EventCandidate]:
        self._states += 1
        cam = self._cams.get(state.camera_id)
        if cam is None:
            cam = self._cams[state.camera_id] = _Camera(first_t=state.timestamp_unix,
                                                        zones=self._zones.get(state.camera_id, {}))
        ts = state.timestamp_unix
        if cam.last_t is not None and ts > cam.last_t:
            gap = ts - cam.last_t
            cam.period = gap if cam.period is None else min(cam.period, gap)
        cam.last_t = ts
        cam.frames += 1
        ev = state.frame.evidence
        out: list[EventCandidate] = []
        for t in state.tracks:
            out += self._observe(cam, t, ts, ev)
        out += self._sweep(cam, ts, ev)
        out += self._flush_pending(cam, ts)
        for c in out:
            self._counts[c.event_type.value] += 1
        return out

    def on_end_of_stream(self, end_scene_unix: float) -> list[EventCandidate]:
        out: list[EventCandidate] = []
        for cam_id in sorted(self._cams):
            cam = self._cams[cam_id]
            end = cam.last_t if cam.last_t is not None else end_scene_unix
            for tr in cam.tracks.values():
                out += self._appearance_due(cam, tr, end, force=True)
                if tr.episode is not None:
                    out.append(self._close_episode(cam, tr, end, why="stream ended"))
            for p in cam.pending:
                kw = dict(p.kwargs)
                kw["t_end"] = min(kw["t_end"], end)
                out.append(self._make(cam, emit_t=end, **kw))
            cam.pending.clear()
        for c in out:
            self._counts[c.event_type.value] += 1
        return out

    # -- per observation
    def _observe(self, cam: _Camera, t: ObjectTrack, ts: float, ev: EvidenceRef) -> list[EventCandidate]:
        x, y = t.bbox.bottom_center
        obs = _Obs(ts, x, y, t.bbox.y2 - t.bbox.y1, ev)
        tr = cam.tracks.get(t.track_id)
        if tr is None:
            tr = cam.tracks[t.track_id] = _Track(t.track_id, obs, obs, preexisting=abs(ts - cam.first_t) < _EPS)
        tr.last = obs
        tr.last_frame_no = cam.frames
        tr.labels[t.label] += 1
        tr.confs.append(t.confidence)
        tr.frames += 1
        if ts <= tr.first.t + self.cfg.event_window_s + _EPS:
            tr.frames_in_window += 1
        out: list[EventCandidate] = []
        out += self._zone_step(cam, tr, obs)
        out += self._stationary_step(cam, tr, obs)
        return out

    # -- appearance and disappearance: lifecycle sweeps over all tracks of this camera
    def _sweep(self, cam: _Camera, ts: float, ev: EvidenceRef) -> list[EventCandidate]:
        out: list[EventCandidate] = []
        dc = self.cfg.disappearance
        for tr in cam.tracks.values():
            out += self._appearance_due(cam, tr, ts)
            unseen = ts - tr.last.t
            unseen_frames = cam.frames - tr.last_frame_no
            if unseen_frames >= dc.gone_after_frames:
                if tr.episode is not None:
                    out.append(self._close_episode(cam, tr, ts, why=f"track unmatched for {unseen:.1f} s"))
                if (dc.enabled and not tr.disappearance_done and tr.frames >= dc.min_frames
                        and _allowed(tr.label, dc.class_filter)):
                    tr.disappearance_done = True
                    w = self.cfg.event_window_s
                    out.append(self._make(
                        cam, emit_t=ts, event_type=EventType.OBJECT_DISAPPEARANCE, rule="track.disappearance",
                        reason=(f"{tr.label} track {tr.track_id} last matched at {self._rel(tr.last.t):.1f} s, "
                                f"unmatched for {unseen_frames} processed frames, {unseen:.1f} s "
                                f"(>= {dc.gone_after_frames} frames)"),
                        t_start=tr.last.t, t_end=tr.last.t + w, tr=tr, evidence=[tr.last.ev],
                        values={"unseen_s": unseen, "unseen_frames": float(unseen_frames),
                                "frames": float(tr.frames)}))
        return out

    def _appearance_due(self, cam: _Camera, tr: _Track, ts: float, force: bool = False) -> list[EventCandidate]:
        ac = self.cfg.appearance
        w = self.cfg.event_window_s
        if tr.appearance_done or tr.preexisting:
            return []
        due = tr.first.t + w
        if ts + _EPS < due and not force:
            return []
        tr.appearance_done = True
        if not ac.enabled or tr.frames_in_window < ac.min_frames or not _allowed(tr.label, ac.class_filter):
            return []
        return [self._make(
            cam, emit_t=ts, event_type=EventType.OBJECT_APPEARANCE, rule="track.appearance",
            reason=(f"new {tr.label} track {tr.track_id} first seen at {self._rel(tr.first.t):.1f} s, "
                    f"matched in {tr.frames_in_window} frames within {w:g} s"),
            t_start=tr.first.t, t_end=min(due, ts), tr=tr, evidence=[tr.first.ev],
            values={"frames_in_window": float(tr.frames_in_window)})]

    # -- zones
    def _zone_step(self, cam: _Camera, tr: _Track, obs: _Obs) -> list[EventCandidate]:
        zc = self.cfg.zone
        if not zc.enabled or not cam.zones or not _allowed(tr.label, zc.class_filter):
            return []
        out: list[EventCandidate] = []
        for zid, poly in cam.zones.items():
            z = tr.zones.setdefault(zid, _ZoneState())
            cur = "in" if point_in_polygon(obs.x, obs.y, poly) else "out"
            if z.side is None:
                z.side, z.last_side_t, z.last_side_ev = cur, obs.t, obs.ev  # initial side: no event
                continue
            if cur == z.side:
                z.run, z.last_side_t, z.last_side_ev = 0, obs.t, obs.ev
                continue
            z.run += 1
            if z.run == 1:
                z.cross_t, z.cross_ev = z.last_side_t, z.last_side_ev
            if z.run >= zc.confirm_frames:
                entry = cur == "in"
                w = self.cfg.event_window_s
                kw = dict(event_type=EventType.ZONE_ENTRY if entry else EventType.ZONE_EXIT,
                          rule="zone.entry" if entry else "zone.exit",
                          reason=(f"{tr.label} track {tr.track_id} bottom-centre {'entered' if entry else 'left'} "
                                  f"{zid}: last on the other side at {self._rel(z.cross_t):.1f} s, "
                                  f"held for {z.run} frames"),
                          t_start=z.cross_t, t_end=z.cross_t + w, tr=tr, evidence=[z.cross_ev, obs.ev], zone_id=zid,
                          values={"confirm_frames": float(z.run)})
                cam.pending.append(_Pending(z.cross_t + w, kw))
                z.side, z.run, z.last_side_t, z.last_side_ev = cur, 0, obs.t, obs.ev
        return out

    def _flush_pending(self, cam: _Camera, ts: float) -> list[EventCandidate]:
        due = [p for p in cam.pending if ts + _EPS >= p.emit_after]
        cam.pending = [p for p in cam.pending if not ts + _EPS >= p.emit_after]
        return [self._make(cam, emit_t=ts, **p.kwargs) for p in due]

    # -- stationary
    def _stationary_step(self, cam: _Camera, tr: _Track, obs: _Obs) -> list[EventCandidate]:
        sc = self.cfg.stationary
        if not sc.enabled or not _allowed(tr.label, sc.class_filter):
            return []
        tr.window.append(obs)
        while tr.window and tr.window[0].t < obs.t - sc.dwell_s - _EPS:
            tr.window.popleft()
        half = (cam.period or 0.0) / 2
        spans = len(tr.window) >= 3 and tr.window[0].t <= obs.t - sc.dwell_s + half + _EPS
        still = False
        eps_px = 0.0
        if spans:
            mx = statistics.fmean(o.x for o in tr.window)
            my = statistics.fmean(o.y for o in tr.window)
            eps_px = sc.eps_frac * statistics.median(o.h for o in tr.window)
            still = all(((o.x - mx) ** 2 + (o.y - my) ** 2) ** 0.5 <= eps_px for o in tr.window)
        if still:
            if tr.episode is None:
                start = tr.window[0]
                tr.episode = _Episode(start_t=start.t, start_ev=start.ev, alert_t=obs.t,
                                      start_observed=start.t > tr.first.t + _EPS, last_still_t=obs.t,
                                      last_ev=obs.ev, eps_px=eps_px)
            else:
                tr.episode.last_still_t, tr.episode.last_ev = obs.t, obs.ev
            return []
        if tr.episode is not None and spans:
            return [self._close_episode(cam, tr, obs.t, why="motion resumed")]
        return []

    def _close_episode(self, cam: _Camera, tr: _Track, emit_t: float, why: str) -> EventCandidate:
        ep = tr.episode
        assert ep is not None
        tr.episode = None
        tr.window.clear()
        start_note = ("motion stopped" if ep.start_observed
                      else "already still at the track's first observation (motion stop not observed)")
        return self._make(
            cam, emit_t=emit_t, event_type=EventType.STATIONARY_OBJECT, rule="track.stationary",
            reason=(f"{tr.label} track {tr.track_id} still from {self._rel(ep.start_t):.1f} s ({start_note}) "
                    f"to {self._rel(ep.last_still_t):.1f} s; alert at {self._rel(ep.alert_t):.1f} s; ended: {why}"),
            t_start=ep.start_t, t_end=ep.last_still_t, tr=tr, evidence=[ep.start_ev, ep.last_ev],
            values={"alert_unix": ep.alert_t, "dwell_s": ep.last_still_t - ep.start_t,
                    "start_observed": 1.0 if ep.start_observed else 0.0, "eps_px": ep.eps_px,
                    "threshold_s": self.cfg.stationary.dwell_s})

    # -- construction
    def _rel(self, t: float) -> float:
        first = min((c.first_t for c in self._cams.values()), default=t)
        return t - first

    def _make(self, cam: _Camera, *, emit_t: float, event_type: EventType, rule: str, reason: str,
              t_start: float, t_end: float, tr: _Track, evidence: Iterable[EvidenceRef],
              values: dict[str, float], zone_id: str | None = None) -> EventCandidate:
        cam_id = tr.track_id.split(":", 1)[0]
        evs = list({e.evidence_id: e for e in evidence if e is not None}.values())
        cfg = {EventType.OBJECT_APPEARANCE: self.cfg.appearance, EventType.OBJECT_DISAPPEARANCE: self.cfg.disappearance,
               EventType.ZONE_ENTRY: self.cfg.zone, EventType.ZONE_EXIT: self.cfg.zone,
               EventType.STATIONARY_OBJECT: self.cfg.stationary}[event_type]
        return EventCandidate(
            camera_id=cam_id, timestamp_unix=max(emit_t, t_end), source_agent=AgentName.TRIGGER,
            event_type=event_type, trigger_rule=rule, reason=reason[:500], t_start_unix=t_start, t_end_unix=t_end,
            camera_ids=[cam_id], object_ids=[tr.track_id], zone_id=zone_id, evidence=evs,
            trigger_confidence=tr.confidence, priority=cfg.priority, supporting_values=values,
        )


def run_trigger(trigger: TrackRuleTrigger, runs: dict[str, Sequence[SceneState]]) -> list[EventCandidate]:
    """Offline driver: feed every camera's SceneStates in scene-time order, then end the stream."""
    merged = sorted((s for states in runs.values() for s in states), key=lambda s: (s.timestamp_unix, s.camera_id))
    out: list[EventCandidate] = []
    for s in merged:
        out += trigger.on_scene_state(s)
    end = max((s.timestamp_unix for s in merged), default=0.0)
    out += trigger.on_end_of_stream(end)
    return out
