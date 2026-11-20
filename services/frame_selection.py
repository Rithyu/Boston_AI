"""Choose at most N keyframes from an EventCandidate's time window (PHASES Phase 4 step 5).

Never a whole clip: the result is at most N FRAME refs, each one frame of the source video.

Strategies (VS_VLM_FRAME_STRATEGY):
  evidence_plus_uniform (default)  the Trigger's own evidence frames first (they are the moments its rule
                                   fired on: the crossing frame, the dwell start and end, the first or last
                                   sighting), then, until N, the frame of [t_start, t_end] farthest from
                                   every frame already chosen (farthest-point fill: the frames spread over
                                   the whole window, ends included); returned in time order
  uniform                          N frames evenly spaced over [t_start, t_end], endpoints included

N is VS_VLM_MAX_FRAMES_PER_EVENT (default 4, Phase 0). A window shorter than N frame intervals yields
fewer, distinct frames. Frame indices come from an anchor: a FRAME ref of the same camera, whose
(frame_index, t) pair fixes the mapping t -> index at the camera's fps.
"""

from __future__ import annotations

from typing import Literal

from models.events import EvidenceKind
from models.messages import EventCandidate, EvidenceRef

Strategy = Literal["evidence_plus_uniform", "uniform"]


def _uniform_times(t0: float, t1: float, n: int) -> list[float]:
    if n <= 1 or t1 <= t0:
        return [t0]
    return [t0 + (t1 - t0) * i / (n - 1) for i in range(n)]


def select_keyframes(candidate: EventCandidate, *, n: int, fps: dict[str, float],
                     strategy: Strategy = "evidence_plus_uniform") -> list[EvidenceRef]:
    """At most n FRAME refs from the candidate's primary camera, in time order."""
    if n < 1:
        raise ValueError("n must be >= 1")
    cam = candidate.camera_id
    anchors = [e for e in candidate.evidence if e.camera_id == cam and e.kind is EvidenceKind.FRAME]
    if not anchors:
        raise ValueError(f"candidate {candidate.message_id} has no FRAME evidence on {cam} to anchor frame indices")
    if cam not in fps or fps[cam] <= 0:
        raise ValueError(f"no fps for {cam}")
    a, rate = anchors[0], fps[cam]

    a0 = a.frame_index
    assert a0 is not None

    def ref_idx(idx: int) -> EvidenceRef:
        ts = a.t_start_unix + (idx - a0) / rate
        return EvidenceRef(kind=EvidenceKind.FRAME, camera_id=cam, uri=a.uri, frame_index=idx,
                           t_start_unix=ts, t_end_unix=ts)

    def ref_at(t: float) -> EvidenceRef:
        return ref_idx(max(0, a0 + round((t - a.t_start_unix) * rate)))

    chosen: dict[int, EvidenceRef] = {}
    if strategy == "evidence_plus_uniform":
        for e in anchors:
            if len(chosen) < n and e.uri == a.uri:
                chosen.setdefault(e.frame_index, e)  # type: ignore[arg-type]
        # fill the rest with the window frame farthest from those already chosen (ties: the earlier frame),
        # so the frames spread over the whole window, ends included, around the evidence frames
        lo, hi = ref_at(candidate.t_start_unix).frame_index, ref_at(candidate.t_end_unix).frame_index
        pool = [i for i in range(lo, hi + 1) if i not in chosen]  # type: ignore[arg-type]
        while len(chosen) < n and pool:
            best = max(pool, key=lambda i: (min(abs(i - k) for k in chosen), -i))
            chosen[best] = ref_idx(best)
            pool.remove(best)
    elif strategy == "uniform":
        for t in _uniform_times(candidate.t_start_unix, candidate.t_end_unix, n):
            r = ref_at(t)
            chosen.setdefault(r.frame_index, r)  # type: ignore[arg-type]
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return [chosen[k] for k in sorted(chosen)][:n]
