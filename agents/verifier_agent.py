"""TrackFactVerifier: checks each Reasoner claim against the tracks Memory recorded.

Pure, deterministic, no model call. It reads only the structured fields of a
claim (camera_id, t_unix, object_label, track_id, count) and, for the identity
rule only, the claim text. The reasoning is referenced by id and never copied
or changed (VerificationResult carries reasoning_result_id, not text).

Per claim (D-051):
  camera     a claim about a camera outside the evidence is unsupported
  time       a t_unix outside the evidence window is unsupported
  track_id   a track id that is not on record in the window is unsupported;
             a label that disagrees with that track's label is unsupported
  label      normalised (lower case, plural, small synonym map: worker/man/
             woman/people... -> person). A class the detector has is
             supported when a track of it exists on the claim's camera in
             the window, unsupported when none does. A class the detector
             does not have (e.g. "forklift": not a COCO class) is uncertain:
             the absence of a track is not evidence of absence
  count      compared with the largest number of tracks of that label seen
             at one instant on that camera (M) and the distinct track ids
             (D): count == M supported; count > D unsupported (more objects
             than were ever tracked); anything else uncertain
  identity   "same person / same worker / re-identified ..." is unsupported:
             tracks are per camera and no appearance re-identification is
             done, so any match across cameras stays tentative
  inference  checked the same way but never "supported" (capped at uncertain)

Overall verdict (VerifierAgent docstring): any unsupported claim makes the
result unsupported; else, if every checkable observation is supported and
there is at least one, supported; else uncertain. Checkable means the claim
names a label, a track id or a count.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping

from agents.base import VerifierAgent
from agents.stub_agents import _status
from models.events import AgentName, ClaimKind, LoopSide, VerificationVerdict
from models.messages import (
    AgentStatus,
    Claim,
    ClaimCheck,
    ObjectTrack,
    ReasoningResult,
    TrackFacts,
    VerificationResult,
)

S, U, Q = VerificationVerdict.SUPPORTED, VerificationVerdict.UNSUPPORTED, VerificationVerdict.UNCERTAIN

# Words a model uses for a COCO "person". Kept small on purpose (plan Step 2); extend only with a test.
SYNONYMS: Mapping[str, str] = {
    w: "person" for w in ("person", "persons", "people", "worker", "workers", "man", "men", "woman", "women",
                          "human", "humans", "employee", "employees", "pedestrian", "pedestrians")
}

# Claims that one tracked object is the same individual as another. Text is read only for this rule.
_IDENTITY = re.compile(
    r"\b(same|identical)\s+(person|worker|man|woman|individual|object|people|one)\b"
    r"|\bre-?identif\w*|\bidentity\b|\bwho\s+(was|had\s+been)\s+(seen|on)\s+(on|in)\s+camera\b",
    re.IGNORECASE)

_T_EPS = 1e-6
_MAX_REFS = 200


def normalise_label(label: str, vocabulary: frozenset[str]) -> str:
    """Lower case, trimmed, synonym-mapped, and de-pluralised when the singular is a detector class."""
    w = " ".join(label.lower().split())
    if w in SYNONYMS:
        return SYNONYMS[w]
    if w in vocabulary:
        return w
    for cut in ("es", "s"):
        if w.endswith(cut) and w[: -len(cut)] in vocabulary:
            return w[: -len(cut)]
    return w


def is_identity_claim(text: str) -> bool:
    return bool(_IDENTITY.search(text))


class TrackFactVerifier(VerifierAgent):
    def __init__(self, detector_labels: Iterable[str]):
        """detector_labels: every class the detector can output (services.detector.coco_labels() for yolo11n)."""
        self.vocabulary = frozenset(" ".join(x.lower().split()) for x in detector_labels)
        if not self.vocabulary:
            raise ValueError("detector_labels is empty: the Verifier could not tell absence from blindness")
        self.verified = 0
        self.by_verdict: dict[str, int] = {v.value: 0 for v in VerificationVerdict}
        self.claims_checked = 0

    # ------------------------------------------------------------------ public

    def verify(self, result: ReasoningResult, facts: TrackFacts) -> VerificationResult:
        checks = [self._check(i, c, facts) for i, c in enumerate(result.claims)]
        verdict = self._overall(result.claims, checks)
        self.verified += 1
        self.claims_checked += len(checks)
        self.by_verdict[verdict.value] += 1
        consulted = sorted({t.track_id for t in facts.tracks})
        return VerificationResult(
            camera_id=result.camera_id, timestamp_unix=result.timestamp_unix, source_agent=AgentName.VERIFIER,
            reasoning_result_id=result.message_id, event_id=result.event_id, verdict=verdict, checks=checks,
            checked_against=(consulted + sorted(facts.evidence_ids))[:_MAX_REFS])

    def status(self) -> AgentStatus:
        return _status(AgentName.VERIFIER, LoopSide.SLOW, self.verified, verified=self.verified,
                       claims_checked=self.claims_checked, **self.by_verdict)

    # ----------------------------------------------------------------- private

    @staticmethod
    def _overall(claims: list[Claim], checks: list[ClaimCheck]) -> VerificationVerdict:
        if any(c.verdict is U for c in checks):
            return U
        checkable = [k for c, k in zip(claims, checks) if c.kind is ClaimKind.OBSERVATION
                     and (c.object_label is not None or c.track_id is not None or c.count is not None)]
        if checkable and all(k.verdict is S for k in checkable):
            return S
        return Q

    def _check(self, index: int, claim: Claim, facts: TrackFacts) -> ClaimCheck:
        parts: list[tuple[VerificationVerdict, str]] = []
        refs: set[str] = set()

        if is_identity_claim(claim.text):
            parts.append((U, "possible match, identity tentative: tracks are per camera and no appearance "
                             "re-identification is done"))

        if claim.camera_id is not None and claim.camera_id not in facts.camera_ids:
            parts.append((U, f"{claim.camera_id} is not among the evidence cameras ({', '.join(facts.camera_ids)})"))
        if claim.t_unix is not None and not (facts.t_start_unix - _T_EPS <= claim.t_unix <= facts.t_end_unix + _T_EPS):
            parts.append((U, f"time {claim.t_unix:.2f} is outside the evidence window "
                             f"{facts.t_start_unix:.2f}-{facts.t_end_unix:.2f}"))

        cams = [claim.camera_id] if claim.camera_id in facts.camera_ids else list(facts.camera_ids)
        scope = [t for t in facts.tracks if t.camera_id in cams]
        where = f"{'/'.join(cams)} {facts.t_start_unix:.2f}-{facts.t_end_unix:.2f}"
        label = normalise_label(claim.object_label, self.vocabulary) if claim.object_label else None

        if claim.track_id is not None:
            hits = [t for t in scope if t.track_id == claim.track_id]
            refs.add(claim.track_id)
            if not hits:
                parts.append((U, f"no track {claim.track_id} recorded on {where}"))
            elif label is not None and label in self.vocabulary and hits[0].label != label:
                parts.append((U, f"track {claim.track_id} is a {hits[0].label}, not a {label}"))
            else:
                parts.append((S, f"track {claim.track_id} ({hits[0].label}) recorded on {where}"))

        if label is not None:
            parts.extend(self._label_and_count(claim, label, scope, where, refs))
        elif claim.count is not None:
            parts.append((Q, "a count without an object label is not checked"))

        if not parts:
            parts.append((Q, "nothing checkable: the claim names no label, track or count"))

        verdicts = {v for v, _ in parts}
        verdict = U if U in verdicts else (Q if Q in verdicts else S)
        basis = "; ".join(b for _, b in parts)
        if claim.kind is ClaimKind.INFERENCE and verdict is S:
            verdict, basis = Q, f"inference, never marked supported; {basis}"
        return ClaimCheck(claim_index=index, verdict=verdict, basis=basis[:4000], checked_refs=sorted(refs)[:_MAX_REFS])

    def _label_and_count(self, claim: Claim, label: str, scope: list[ObjectTrack], where: str,
                         refs: set[str]) -> list[tuple[VerificationVerdict, str]]:
        if label not in self.vocabulary:
            return [(Q, f"the detector has no class '{label}', so the absence of a track is not evidence")]
        same = [t for t in scope if t.label == label]
        ids = sorted({t.track_id for t in same})
        refs.update(ids)
        out: list[tuple[VerificationVerdict, str]] = []
        if claim.count == 0:
            return [(S, f"no {label} track recorded on {where}")] if not ids else \
                   [(Q, f"claim says no {label}, but {len(ids)} {label} track(s) were recorded on {where}")]
        if not ids:
            return [(U, f"no {label} track recorded on {where}")]
        out.append((S, f"{len(ids)} {label} track(s) recorded on {where}"))
        if claim.count is not None:
            per_instant: dict[tuple[str, float], set[str]] = defaultdict(set)
            for t in same:
                per_instant[(t.camera_id, round(t.timestamp_unix, 3))].add(t.track_id)
            most = max(len(v) for v in per_instant.values())
            if claim.count == most:
                out.append((S, f"count {claim.count} equals the most {label} tracks seen at one instant ({most})"))
            elif claim.count > len(ids):
                out.append((U, f"count {claim.count} is more than the {len(ids)} {label} track(s) ever recorded"))
            else:
                out.append((Q, f"count {claim.count}: at most {most} {label} track(s) at one instant, "
                               f"{len(ids)} distinct"))
        return out
