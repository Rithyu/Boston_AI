"""Score predictions against the labelled answer key (docs/TESTING.md section 3).

Inputs are the Trigger's saved output (D-034): EventCandidates, and the
correlation service's IncidentRecords whose `event_ids` are candidate
`message_id`s. Labels come from a ClipSet (`FileAnnotationSource.load_labels`).

Everything is reported per event type as counts. There is no pooled figure
across types anywhere in the report: in particular, stationary detection delay
has a structural floor of the dwell threshold T, so it is never combined with
other types (D-032).

Rules implemented here, all from TESTING.md:
  * hit = same type, camera sets intersect, tIoU >= 0.3; single-frame
    predictions widened to one frame period of their primary camera
  * one-to-one greedy matching by tIoU desc, |delay| asc, (label id, prediction id)
  * delay = p.t_start - g.t_start, except stationary_object, where it is
    alert time - g.t_start (D-032). A stationary candidate is emitted when the
    dwell ends (it cannot describe the future), so its alert time, when the
    threshold elapsed, travels in supporting_values["alert_unix"]; without
    that key the candidate's own timestamp is the alert time
  * recall per type as observations across distinct subjects
  * precision only where the key is exhaustive (zone_entry in aisle_lane)
  * incidents: strict rule (>= 2 shared cameras, every shared camera tIoU >= 0.3,
    same_object agrees), per-camera breakdown, rule-6 check
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from models.events import EventType, IdentityStatus
from models.messages import EventCandidate, IncidentRecord
from models.schemas import ClipSet, LabelledEvent, LabelledIncident

TIOU_MIN = 0.3
EXCLUDED_TYPES = frozenset({EventType.PERIODIC_KEYFRAME})
ALERT_DELAY_TYPES = frozenset({EventType.STATIONARY_OBJECT})
ALERT_KEY = "alert_unix"  # supporting_values key: scene time the alert fired, when that precedes emission
# (event type, zone_id) pairs whose labels are exhaustive, so unmatched predictions are false positives.
EXHAUSTIVE_DEFAULT = frozenset({(EventType.ZONE_ENTRY, "aisle_lane")})

CANDIDATES_FILE = "candidates.jsonl"
INCIDENTS_FILE = "incidents.jsonl"


# --------------------------------------------------------------------------- inputs

@dataclass(frozen=True)
class Pred:
    pred_id: str
    type: EventType
    camera_ids: tuple[str, ...]
    start: float  # seconds after t0
    end: float
    alert: float  # scene time the alert fired, seconds after t0 (supporting_values[ALERT_KEY], else timestamp)
    zone_id: str | None


def preds_from_candidates(cands: Iterable[EventCandidate], t0_unix: float) -> list[Pred]:
    return [Pred(c.message_id, c.event_type, tuple(c.camera_ids), c.t_start_unix - t0_unix, c.t_end_unix - t0_unix,
                 c.supporting_values.get(ALERT_KEY, c.timestamp_unix) - t0_unix, c.zone_id) for c in cands]


def load_predictions(pred_dir: Path) -> tuple[list[EventCandidate], list[IncidentRecord]]:
    pred_dir = Path(pred_dir)

    def lines(name: str) -> list[str]:
        p = pred_dir / name
        return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln] if p.exists() else []

    if not (pred_dir / CANDIDATES_FILE).exists():
        raise FileNotFoundError(f"{pred_dir / CANDIDATES_FILE} not found")
    cands = [EventCandidate.model_validate_json(ln) for ln in lines(CANDIDATES_FILE)]
    incs = [IncidentRecord.model_validate_json(ln) for ln in lines(INCIDENTS_FILE)]
    return cands, incs


# --------------------------------------------------------------------------- interval maths

def tiou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _pred_interval(p: Pred, fps: Mapping[str, float]) -> tuple[float, float]:
    if p.end == p.start:
        return (p.start, p.start + 1.0 / fps[p.camera_ids[0]])
    return (p.start, p.end)


def _delay(p: Pred, g: LabelledEvent) -> float:
    return (p.alert if p.type in ALERT_DELAY_TYPES else p.start) - g.t_start


# --------------------------------------------------------------------------- report types

@dataclass
class DelayStats:
    n: int
    median_s: float | None  # None = not measured (n = 0)
    p99_s: float | None
    definition: str

    @staticmethod
    def of(values: Sequence[float], definition: str) -> DelayStats:
        if not values:
            return DelayStats(0, None, None, definition)
        arr = np.asarray(values, float)
        return DelayStats(len(values), round(float(np.percentile(arr, 50, method="linear")), 3),
                          round(float(np.percentile(arr, 99, method="linear")), 3), definition)


@dataclass
class Match:
    label_id: str
    pred_id: str
    tiou: float
    delay_s: float


@dataclass
class TypeReport:
    type: str
    exhaustive: bool
    observations_labelled: int
    observations_matched: int
    subjects_labelled: int
    subjects_matched: int
    missed_label_ids: list[str]
    predictions: int
    unmatched_predictions: int
    unmatched_called: str  # "false_positives" (exhaustive) or "detections_not_in_answer_key"
    precision: tuple[int, int] | None  # (matched, predicted), exhaustive types only
    delay: DelayStats
    start_offset: DelayStats | None  # stationary only: p.t_start - g.t_start, how well the start was backdated
    matches: list[Match] = field(default_factory=list)


@dataclass
class CameraBreakdown:
    camera_id: str
    label_event_id: str | None
    pred_event_id: str | None  # None = "not linked"
    tiou: float | None
    passed: bool | None  # None when not a shared camera


@dataclass
class IncidentReport:
    label_incident_id: str
    matched_pred_incident_id: str | None
    examined_pred_incident_id: str | None  # the one the breakdown describes (matched, else closest)
    shared_cameras: int
    same_object_agrees: bool | None
    breakdown: list[CameraBreakdown]


@dataclass
class ScoreReport:
    per_type: list[TypeReport]
    unlabelled_type_predictions: dict[str, int]  # types with no labels at all: counts only
    incidents: list[IncidentReport]
    incident_recall: tuple[int, int]
    unmatched_pred_incidents: int
    rule6_violations: list[str]  # predicted incident ids whose identity_status is not tentative
    excluded_predictions: int  # periodic_keyframe

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def text(self) -> str:
        out = ["Per event type (counts, never pooled):"]
        for t in self.per_type:
            prec = f"precision {t.precision[0]}/{t.precision[1]}" if t.precision else "precision not valid (non-exhaustive key)"
            d = t.delay
            delay = (f"delay[{d.definition}] median {d.median_s} s, p99 {d.p99_s} s, n={d.n}" if d.n
                     else f"delay[{d.definition}] not measured (n=0)")
            out.append(
                f"  {t.type}: recall {t.observations_matched}/{t.observations_labelled} observations, "
                f"{t.subjects_matched}/{t.subjects_labelled} subjects; {prec}; "
                f"{t.unmatched_predictions} {t.unmatched_called.replace('_', ' ')} (of {t.predictions} predictions); {delay}")
            if t.start_offset is not None:
                so = t.start_offset
                out.append(f"      start offset (p.t_start - g.t_start): median {so.median_s} s, n={so.n}")
            if t.missed_label_ids:
                out.append(f"      missed: {', '.join(t.missed_label_ids)}")
        if self.unlabelled_type_predictions:
            out.append("  types with no labels (counts only): " +
                       ", ".join(f"{k} {v}" for k, v in sorted(self.unlabelled_type_predictions.items())))
        k, n = self.incident_recall
        out.append(f"Incidents: recall {k}/{n}; {self.unmatched_pred_incidents} predicted incidents not in the answer key")
        for inc in self.incidents:
            out.append(f"  {inc.label_incident_id}: matched={inc.matched_pred_incident_id or 'no'}; "
                       f"examined={inc.examined_pred_incident_id or 'none'}; shared cameras {inc.shared_cameras}; "
                       f"same_object agrees={inc.same_object_agrees}")
            for b in inc.breakdown:
                tio = "-" if b.tiou is None else f"{b.tiou:.2f}"
                status = {True: "pass", False: "FAIL", None: "-"}[b.passed]
                out.append(f"      {b.camera_id}: label {b.label_event_id} <- {b.pred_event_id or 'not linked'} "
                           f"tIoU {tio} {status}")
        out.append("Rule-6 violations: " + (f"FAILURE {len(self.rule6_violations)}: {', '.join(self.rule6_violations)}"
                                           if self.rule6_violations else "0"))
        return "\n".join(out)


# --------------------------------------------------------------------------- event matching

def _subject(g: LabelledEvent) -> tuple[str, ...]:
    return tuple(sorted(g.object_ids)) or (g.event_id,)


def match_events(labels: Sequence[LabelledEvent], preds: Sequence[Pred], fps: Mapping[str, float]) -> list[Match]:
    pairs = []
    for g in labels:
        gi = (g.t_start, g.t_end)
        for p in preds:
            if p.type is not g.type or not set(p.camera_ids) & set(g.camera_ids):
                continue
            iou = tiou(_pred_interval(p, fps), gi)
            if iou >= TIOU_MIN:
                d = _delay(p, g)
                pairs.append((-iou, abs(d), g.event_id, p.pred_id, iou, d))
    pairs.sort(key=lambda x: x[:4])
    used_g: set[str] = set()
    used_p: set[str] = set()
    out: list[Match] = []
    for _, _, gid, pid, iou, d in pairs:
        if gid in used_g or pid in used_p:
            continue
        used_g.add(gid)
        used_p.add(pid)
        out.append(Match(gid, pid, round(iou, 4), round(d, 3)))
    return out


# --------------------------------------------------------------------------- incidents

def _windows_by_camera(events: Iterable[tuple[str, tuple[str, ...], tuple[float, float]]]
                       ) -> dict[str, list[tuple[str, tuple[float, float]]]]:
    out: dict[str, list[tuple[str, tuple[float, float]]]] = defaultdict(list)
    for eid, cams, win in events:
        for c in cams:
            out[c].append((eid, win))
    return out


def _evaluate_incident(label_cams: dict[str, tuple[str, tuple[float, float]]],
                       pred_cams: dict[str, list[tuple[str, tuple[float, float]]]],
                       label_same: bool, pred_same: bool) -> tuple[bool, int, float, list[CameraBreakdown]]:
    shared = sorted(set(label_cams) & set(pred_cams))
    rows: list[CameraBreakdown] = []
    ious: list[float] = []
    ok_all = True
    for cam in sorted(label_cams):
        lid, lwin = label_cams[cam]
        if cam not in pred_cams:
            rows.append(CameraBreakdown(cam, lid, None, None, None))
            continue
        # best-overlapping linked prediction on this camera (approved tie-break)
        best_id, best = max(((pid, tiou(pwin, lwin)) for pid, pwin in pred_cams[cam]), key=lambda x: (x[1], x[0]))
        passed = best >= TIOU_MIN
        ok_all &= passed
        ious.append(best)
        rows.append(CameraBreakdown(cam, lid, best_id, round(best, 4), passed))
    for cam in sorted(set(pred_cams) - set(label_cams)):  # linked cameras the label does not have
        rows.append(CameraBreakdown(cam, None, pred_cams[cam][0][0], None, None))
    matched = len(shared) >= 2 and ok_all and label_same == pred_same
    return matched, len(shared), (sum(ious) / len(ious) if ious else 0.0), rows


def score_incidents(label_incs: Sequence[LabelledIncident], labels: Sequence[LabelledEvent],
                    pred_incs: Sequence[IncidentRecord], preds: Mapping[str, Pred], fps: Mapping[str, float]
                    ) -> tuple[list[IncidentReport], int]:
    by_label = {g.event_id: g for g in labels}
    used: set[str] = set()
    reports: list[IncidentReport] = []
    for li in sorted(label_incs, key=lambda x: x.incident_id):
        lc: dict[str, tuple[str, tuple[float, float]]] = {}
        for eid in li.event_ids:
            g = by_label[eid]
            for c in g.camera_ids:
                if c in lc:
                    raise ValueError(f"{li.incident_id}: two labelled events on {c}; the rule needs one per camera")
                lc[c] = (eid, (g.t_start, g.t_end))
        evaluated = []
        for pi in pred_incs:
            missing = [e for e in pi.event_ids if e not in preds]
            if missing:
                raise ValueError(f"predicted incident {pi.incident_id} links unknown events {missing}")
            pc = _windows_by_camera((preds[e].pred_id, preds[e].camera_ids, _pred_interval(preds[e], fps))
                                    for e in pi.event_ids)
            m, n_shared, mean_iou, rows = _evaluate_incident(lc, pc, li.same_object, pi.same_object)
            evaluated.append((m, n_shared, mean_iou, pi, rows))
        rank = lambda x: (-x[1], -x[2], x[3].incident_id)  # noqa: E731
        passing = sorted((e for e in evaluated if e[0] and e[3].incident_id not in used), key=rank)
        if passing:
            _, n_shared, _, pi, rows = passing[0]
            used.add(pi.incident_id)
            reports.append(IncidentReport(li.incident_id, pi.incident_id, pi.incident_id, n_shared,
                                          li.same_object == pi.same_object, rows))
        else:
            closest = sorted(evaluated, key=rank)
            if closest:
                _, n_shared, _, pi, rows = closest[0]
                reports.append(IncidentReport(li.incident_id, None, pi.incident_id, n_shared,
                                              li.same_object == pi.same_object, rows))
            else:
                reports.append(IncidentReport(li.incident_id, None, None, 0, None,
                                              [CameraBreakdown(c, lc[c][0], None, None, None) for c in sorted(lc)]))
    return reports, len(pred_incs) - len(used)


# --------------------------------------------------------------------------- top level

def score(clip: ClipSet, candidates: Sequence[EventCandidate], pred_incidents: Sequence[IncidentRecord] = (), *,
          exhaustive: frozenset[tuple[EventType, str]] = EXHAUSTIVE_DEFAULT) -> ScoreReport:
    fps = {c.camera_id: c.fps for c in clip.cameras}
    all_preds = preds_from_candidates(candidates, clip.t0_unix)
    excluded = [p for p in all_preds if p.type in EXCLUDED_TYPES]
    preds = [p for p in all_preds if p.type not in EXCLUDED_TYPES]
    labels = list(clip.events)
    matches = match_events(labels, preds, fps)
    m_by_label = {m.label_id: m for m in matches}
    m_by_pred = {m.pred_id: m for m in matches}
    exhaustive_types = {t for t, _ in exhaustive}

    per_type: list[TypeReport] = []
    labelled_types = sorted({g.type for g in labels}, key=lambda t: t.value)
    for et in labelled_types:
        gs = [g for g in labels if g.type is et]
        ps = [p for p in preds if p.type is et]
        subjects: dict[tuple[str, ...], bool] = {}
        for g in gs:
            subjects[_subject(g)] = subjects.get(_subject(g), False) or g.event_id in m_by_label
        is_exh = et in exhaustive_types
        zones = {z for t, z in exhaustive if t is et}
        scoped = [p for p in ps if p.zone_id in zones] if is_exh else []
        type_matches = [m_by_label[g.event_id] for g in gs if g.event_id in m_by_label]
        start_offset = None
        if et in ALERT_DELAY_TYPES:
            by_id = {p.pred_id: p for p in ps}
            gl = {g.event_id: g for g in gs}
            start_offset = DelayStats.of([by_id[m.pred_id].start - gl[m.label_id].t_start for m in type_matches],
                                         "p.t_start - g.t_start")
        per_type.append(TypeReport(
            type=et.value, exhaustive=is_exh,
            observations_labelled=len(gs), observations_matched=len(type_matches),
            subjects_labelled=len(subjects), subjects_matched=sum(subjects.values()),
            missed_label_ids=sorted(g.event_id for g in gs if g.event_id not in m_by_label),
            predictions=len(ps), unmatched_predictions=sum(1 for p in ps if p.pred_id not in m_by_pred),
            unmatched_called="false_positives" if is_exh else "detections_not_in_answer_key",
            precision=(sum(1 for p in scoped if p.pred_id in m_by_pred), len(scoped)) if is_exh else None,
            delay=DelayStats.of([m.delay_s for m in type_matches],
                                "alert - g.t_start" if et in ALERT_DELAY_TYPES else "p.t_start - g.t_start"),
            start_offset=start_offset,
            matches=sorted(type_matches, key=lambda m: m.label_id),
        ))

    unlabelled: dict[str, int] = defaultdict(int)
    for p in preds:
        if p.type not in labelled_types:
            unlabelled[p.type.value] += 1

    pred_by_id = {p.pred_id: p for p in all_preds}
    inc_reports, unmatched_incs = score_incidents(clip.incidents, labels, pred_incidents, pred_by_id, fps)
    rule6 = sorted(pi.incident_id for pi in pred_incidents if pi.identity_status is not IdentityStatus.TENTATIVE)
    return ScoreReport(
        per_type=per_type, unlabelled_type_predictions=dict(unlabelled), incidents=inc_reports,
        incident_recall=(sum(1 for r in inc_reports if r.matched_pred_incident_id), len(inc_reports)),
        unmatched_pred_incidents=unmatched_incs, rule6_violations=rule6, excluded_predictions=len(excluded),
    )


def write_report(report: ScoreReport, path: Path, provenance: Mapping[str, object]) -> None:
    payload = {"score": report.to_dict(), "provenance": dict(provenance)}
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

