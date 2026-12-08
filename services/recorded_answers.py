"""Recorded model answers for replay (D-063): read them back from a run database.

A stored ReasoningResult keeps the model's raw answer and its measured latency, but not the prompt it answered. The
prompt is rebuilt by the same code that built it then: the stored EventCandidate and RoutingDecision go through
TriageRouter.build_request and the Reasoner's user_prompt, with the router settings from that run's own stored config.
The result is keyed by services.vlm_service.prompt_key, which RecordedVLMBackend matches in the replay.

Only answered model calls are recorded (error IS NULL; the stub reasoner's placeholders are not model answers). A call that failed then has no answer to give now; in a replay it
is reported as not recorded, never as a made-up answer.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from agents.reasoner_agent import SYSTEM_PROMPT, TEXT_SYSTEM_PROMPT, user_prompt
from agents.router_agent import RouterConfig, TriageRouter
from database.sqlite_repository import open_read_only
from models.events import BackendKind, RouteChoice
from models.messages import EventCandidate
from services.vlm_service import RecordedAnswer, prompt_key


def recorded_answers(db_path: str | Path, run_ids: list[str] | None = None) -> list[RecordedAnswer]:
    """Every answered model call in `db_path` (all runs, or `run_ids`), oldest run first."""
    repo = open_read_only(db_path)
    try:
        runs = [r for r in repo.runs() if run_ids is None or r["run_id"] in run_ids]
        out: list[RecordedAnswer] = []
        for run in runs:
            out += _run_answers(repo, run)
        return out
    finally:
        repo.close()


def _run_answers(repo, run: dict) -> list[RecordedAnswer]:  # type: ignore[no-untyped-def]
    run_id = run["run_id"]
    cfg = json.loads(run["config_json"] or "{}")
    rows = repo.con.execute(
        "SELECT r.event_id, r.backend, e.candidate_json FROM reasoning_results r JOIN events e ON e.event_id = r.event_id "
        "WHERE e.run_id = ? AND r.error IS NULL AND r.model <> 'stub' ORDER BY r.created_wall", (run_id,)).fetchall()
    if not rows:
        return []
    cams = {EventCandidate.model_validate_json(c).camera_id for _, _, c in rows}
    router = TriageRouter(RouterConfig.from_settings(SimpleNamespace(**cfg), {c: float(cfg["working_fps"]) for c in cams}))
    out, seen = [], set()
    for event_id, backend, cand_json in rows:
        if event_id in seen:  # one event's attempts are read together below
            continue
        seen.add(event_id)
        cand = EventCandidate.model_validate_json(cand_json)
        decisions = [d for d in repo.routing_history(event_id) if d.route in (RouteChoice.LOCAL, RouteChoice.CLOUD)]
        for result in repo.reasoning_attempts(event_id):
            if result.error is not None or result.model == "stub":  # the stub reasoner is not a model
                continue
            sent = [d for d in decisions if d.route.value == result.backend.value]
            if not sent:
                continue
            # Text-mode prompts only for a local model run without JSON (D-041); the cloud backend is always JSON.
            json_mode = bool(cfg.get("vlm_local_json", True)) if result.backend is BackendKind.LOCAL else True
            request = router.build_request(cand, sent[-1], time.time())
            if request is None:
                continue
            system = SYSTEM_PROMPT if json_mode else TEXT_SYSTEM_PROMPT
            out.append(RecordedAnswer(key=prompt_key(system, user_prompt(request, with_facts=json_mode)),
                                      text=result.raw_text, model=result.model, latency_ms=result.latency_ms,
                                      input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                                      json_mode=json_mode, backend=result.backend, run_id=run_id,
                                      event_id=event_id))
    return out
