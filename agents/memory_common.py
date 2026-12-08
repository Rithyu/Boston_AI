"""Event status derivation shared by every MemoryAgent (InMemoryMemory, SqliteMemory).

One function, so the in-memory stand-in and the SQLite store cannot disagree on what an event's status is.
"""

from __future__ import annotations

from collections.abc import Sequence

from models.events import AgentName, EventStatus, RouteChoice
from models.messages import EventCandidate, EventRecord, ReasoningResult, RoutingDecision, VerificationResult


def derive_record(candidate: EventCandidate, decisions: Sequence[RoutingDecision],
                  attempts: Sequence[ReasoningResult], verification: VerificationResult | None,
                  incident_id: str | None = None) -> EventRecord:
    """The EventRecord for one candidate given everything recorded about it, in arrival order.

    Current routing = the latest decision. Current reasoning = the latest success, else the latest failure.
    A verification counts only if it refers to that reasoning (out-of-order arrival is tolerated)."""
    routing = decisions[-1] if decisions else None
    ok = [r for r in attempts if r.error is None]
    reasoning = ok[-1] if ok else (attempts[-1] if attempts else None)
    if verification is not None and (reasoning is None or verification.reasoning_result_id != reasoning.message_id):
        verification = None  # not yet consistent: the reasoning it refers to has not arrived
    if verification is not None:
        status = EventStatus.VERIFIED
    elif reasoning is not None and reasoning.error is None:
        status = EventStatus.REASONED
    elif routing is not None and routing.route is not RouteChoice.SKIP and reasoning is not None \
            and routing.emitted_at_perf > reasoning.emitted_at_perf:
        status = EventStatus.ROUTED  # a fallback request is in flight after a failed attempt
    elif reasoning is not None:
        status = EventStatus.FAILED  # every attempt failed (reasoning_unavailable)
    elif routing is not None:
        status = EventStatus.SKIPPED if routing.route is RouteChoice.SKIP else EventStatus.ROUTED
    else:
        status = EventStatus.RECORDED
    return EventRecord(camera_id=candidate.camera_id, timestamp_unix=candidate.timestamp_unix,
                       source_agent=AgentName.MEMORY, event_id=candidate.message_id, status=status,
                       candidate=candidate, routing=routing, reasoning=reasoning, verification=verification,
                       incident_id=incident_id)
