"""VLMReasoner: interprets selected keyframes with a VLM and returns structured claims (Phase 4).

  request -> load at most N keyframes (EvidenceStore; never a whole clip) -> one VLMBackend call
          -> strict JSON parse -> observation claims and inference claims, kept apart -> ReasoningResult

Never raises on backend failure (agents/base.py). A failed call returns a ReasoningResult with
`error="<code>: <detail>"` (codes: unavailable, timeout, rate_limited, bad_response, deadline, evidence,
no_backend) and uncertainty=insufficient_evidence; the Router reads the code to fall back.
A cloud call is retried `cloud_retries` times (PHASES step 7: once) before failing.

Output the model did not structure (not JSON, wrong shape) is not discarded: its text becomes the
description, there are no claims, uncertainty is `uncertain` and confidence is None. raw_text is
always the model's text verbatim.

Backend availability: the last call's outcome, refreshed by `watch_health()` every status interval,
which calls each backend's cheap health() probe. The Router reads it through RoutingContext.
"""

from __future__ import annotations

import asyncio
import json
import re
import time

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.base import ReasonerAgent
from infrastructure.evidence_store import EvidenceStore
from models.events import AgentName, AgentState, BackendKind, ClaimKind, LoopSide, UncertaintyLevel
from models.messages import GLOBAL_CAMERA_ID, AgentStatus, Claim, ReasoningRequest, ReasoningResult
from services.vlm_service import VLMBackend, VLMError, VLMRequest, VLMUnavailable

SYSTEM_PROMPT = (
    "You describe keyframes from one fixed warehouse CCTV camera, in time order. Report only what the frames "
    "show. Keep what you directly see (observations) apart from what you conclude beyond it (inferences). If the "
    "frames do not show enough to answer, say so. Answer with one JSON object and nothing else:\n"
    '{"description": "<one or two sentences>", '
    '"observations": [{"text": "<what is visible>", "object_label": "<person|forklift|pallet|box|...|null>", '
    '"count": <integer or null>}], '
    '"inferences": [{"text": "<interpretation>"}], '
    '"confidence": <number from 0 to 1>, '
    '"uncertainty": "<confident|uncertain|insufficient_evidence>"}'
)


TEXT_SYSTEM_PROMPT = (
    "You describe keyframes from one fixed warehouse CCTV camera. Say only what the image shows: who or what is "
    "visible and what they are doing. Do not guess beyond the image. If it does not show enough, say so. "
    "Two or three sentences."
)


class _Item(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _bare_string(cls, v):  # type: ignore[no-untyped-def]
        """qwen2.5vl:3b writes items as plain strings (D-053): the string is the text, nothing else is filled in."""
        return {"text": v} if isinstance(v, str) else v


class _Obs(_Item):
    object_label: str | None = None
    count: int | None = Field(default=None, ge=0)

    @field_validator("count", mode="before")
    @classmethod
    def _whole_number(cls, v):  # type: ignore[no-untyped-def]
        """gemma3:4b wrote "count": "multiple" (D-055). Anything that is not a whole number >= 0 (a word, a
        fraction, a negative) becomes no count; the observation itself is kept. Digits in a string are read."""
        if isinstance(v, bool):
            return None
        if isinstance(v, str):
            v = v.strip()
            return int(v) if v.isdigit() else None
        if isinstance(v, float):
            return int(v) if v.is_integer() and v >= 0 else None
        if isinstance(v, int):
            return v if v >= 0 else None
        return None

    @field_validator("object_label")
    @classmethod
    def _null_word(cls, v: str | None) -> str | None:
        """qwen2.5vl:3b copied the prompt's '|null>' as the string "null" (D-053): that is no label."""
        return None if v is None or v.strip().lower() in ("", "null", "none") else v


class _Inf(_Item):
    pass


class _Answer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    description: str | None = None
    observations: list[_Obs] = Field(default_factory=list)
    inferences: list[_Inf] = Field(default_factory=list)
    confidence: float | None = None
    uncertainty: str | None = None


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_answer(text: str) -> _Answer | None:
    """The model's JSON answer, or None when it is not one. Tolerates code fences and leading prose."""
    s = _FENCE.sub("", text.strip())
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        data = json.loads(s[i:j + 1])
        return _Answer.model_validate(data) if isinstance(data, dict) else None
    except (ValueError, ValidationError):
        return None


def user_prompt(request: ReasoningRequest, with_facts: bool = True) -> str:
    """with_facts=False for text-mode models: moondream:1.8b echoed the tracking facts back verbatim instead of
    describing the frame (benchmark 2026-11-20, D-041), so they get the question only."""
    if not with_facts:
        return request.question
    lines = [request.question, "", "Known from tracking (deterministic, not from you):"]
    lines += [f"- {f}" for f in request.context_facts]
    lines.append(f"There are {len(request.evidence)} frames, in time order.")
    return "\n".join(lines)


class VLMReasoner(ReasonerAgent):
    def __init__(self, backends: dict[BackendKind, VLMBackend], evidence: EvidenceStore, *,
                 image_long_edge_px: int, timeouts_s: dict[BackendKind, float], cloud_retries: int = 1,
                 max_output_tokens: int = 512):
        self.backends = backends
        self.evidence = evidence
        self.image_long_edge_px = image_long_edge_px
        self.timeouts_s = timeouts_s
        self.cloud_retries = cloud_retries
        self.max_output_tokens = max_output_tokens
        self.available: dict[BackendKind, bool] = {k: k in backends for k in BackendKind}
        self.health_detail: dict[BackendKind, str] = {k: ("not probed" if k in backends else "not configured")
                                                      for k in BackendKind}
        self.calls = 0
        self.failures: dict[str, int] = {}

    # -- availability
    async def probe(self) -> None:
        for kind, b in self.backends.items():
            h = await b.health()
            self.available[kind], self.health_detail[kind] = h.available, h.detail

    async def watch_health(self, interval_s: float) -> None:
        while True:
            await self.probe()
            await asyncio.sleep(interval_s)

    # -- reason
    async def reason(self, request: ReasoningRequest) -> ReasoningResult:
        t = time.perf_counter()
        kind = request.backend
        backend = self.backends.get(kind)
        common = dict(camera_id=request.camera_id, timestamp_unix=request.timestamp_unix,
                      source_agent=AgentName.REASONER, request_id=request.message_id, event_id=request.event_id,
                      backend=kind, evidence=list(request.evidence))

        def failed(code: str, detail: str, model: str = "none") -> ReasoningResult:
            self.failures[code] = self.failures.get(code, 0) + 1
            return ReasoningResult(model=model, raw_text="", uncertainty=UncertaintyLevel.INSUFFICIENT_EVIDENCE,
                                   error=f"{code}: {detail}"[:2000], latency_ms=(time.perf_counter() - t) * 1000,
                                   **common)

        if backend is None:
            return failed("no_backend", f"no {kind.value} backend configured")
        remaining = request.deadline_unix - time.time()
        if remaining <= 0:
            return failed("deadline", f"request expired {-remaining:.1f} s before the call", backend.model_name)
        try:
            images = await self.evidence.load_jpegs(request.evidence, self.image_long_edge_px)
        except Exception as exc:  # noqa: BLE001 - any evidence failure is reported, not raised
            return failed("evidence", f"{type(exc).__name__}: {exc}", backend.model_name)
        json_mode = getattr(backend, "json_mode", True)
        vreq = VLMRequest(images_jpeg=images, system_prompt=SYSTEM_PROMPT if json_mode else TEXT_SYSTEM_PROMPT,
                          user_prompt=user_prompt(request, with_facts=json_mode), max_output_tokens=self.max_output_tokens,
                          timeout_s=max(0.001, min(self.timeouts_s.get(kind, remaining), remaining)),
                          want_json=json_mode)
        attempts = 1 + (self.cloud_retries if kind is BackendKind.CLOUD else 0)
        last: VLMError | None = None
        resp = None
        for _ in range(attempts):
            try:
                self.calls += 1
                resp = await backend.generate(vreq)
                break
            except VLMError as exc:
                last = exc
                if isinstance(exc, VLMUnavailable):
                    self.available[kind], self.health_detail[kind] = False, str(exc)[:200]
        if resp is None:
            assert last is not None
            return failed(last.code, f"{last} (after {attempts} attempt{'s' if attempts > 1 else ''})",
                          backend.model_name)
        self.available[kind] = True
        if not resp.text.strip():  # moondream sometimes stops after one token: no description is not a result
            return failed("bad_response", f"empty answer ({resp.output_tokens} output tokens)", resp.model)
        return self._result(resp, common, json_mode)

    def _result(self, resp, common, want_json: bool = True) -> ReasoningResult:  # type: ignore[no-untyped-def]
        ans = parse_answer(resp.text) if want_json else None  # plain-text answers are not parsed for claims
        cam = common["camera_id"]
        usage = dict(latency_ms=resp.latency_ms, input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                     cost_usd=resp.cost_usd)
        if ans is None:
            text = resp.text.strip()
            return ReasoningResult(model=resp.model, raw_text=resp.text[:20_000], description=text[:4000] or None,
                                   claims=[], uncertainty=UncertaintyLevel.UNCERTAIN, confidence=None, **usage, **common)
        claims = [Claim(kind=ClaimKind.OBSERVATION, text=o.text[:2000], camera_id=cam,
                        object_label=(o.object_label or None) and o.object_label.strip()[:64] or None, count=o.count)
                  for o in ans.observations]
        claims += [Claim(kind=ClaimKind.INFERENCE, text=i.text[:2000], camera_id=cam) for i in ans.inferences]
        claims = claims[:50]
        u = (ans.uncertainty or "").strip().lower()
        if u == UncertaintyLevel.INSUFFICIENT_EVIDENCE.value:
            level = UncertaintyLevel.INSUFFICIENT_EVIDENCE
        elif u == UncertaintyLevel.CONFIDENT.value and any(c.kind is ClaimKind.OBSERVATION for c in claims):
            level = UncertaintyLevel.CONFIDENT
        else:
            level = UncertaintyLevel.UNCERTAIN
        conf = ans.confidence if ans.confidence is not None and 0.0 <= ans.confidence <= 1.0 else None
        desc = (ans.description or "").strip()[:4000] or None
        return ReasoningResult(model=resp.model, raw_text=resp.text[:20_000], description=desc, claims=claims,
                               uncertainty=level, confidence=conf, **usage, **common)

    def status(self) -> AgentStatus:
        down = [k.value for k in self.backends if not self.available.get(k)]
        return AgentStatus(camera_id=GLOBAL_CAMERA_ID, timestamp_unix=time.time(), source_agent=AgentName.REASONER,
                           agent=AgentName.REASONER, loop=LoopSide.SLOW,
                           state=AgentState.DEGRADED if down else (AgentState.RUNNING if self.calls else AgentState.STARTING),
                           counters={"calls": self.calls, **{f"failed_{k}": v for k, v in self.failures.items()}},
                           detail="; ".join(f"{k.value}: {self.health_detail[k]}" for k in self.backends)[:500])
