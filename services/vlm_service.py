"""One abstract interface for local and cloud vision-language models.

Backends only move bytes and text. Prompt construction, JSON parsing into
Claims, and uncertainty handling live in the Reasoner, so both backends
are interpreted identically and switching backends cannot change how
answers are judged.

Implementations:
  MockVLMBackend  tests only: canned text, configurable latency and failure (no network)
  OllamaBackend   BackendKind.LOCAL  POST {VS_VLM_LOCAL_BASE_URL}/api/chat
  GeminiBackend   BackendKind.CLOUD  POST {base}/models/{model}:generateContent (D-021)
  RecordedVLMBackend  replay (D-063): answers a model gave in an earlier run, matched by the exact prompt,
                  returned after the recorded latency. No model is called; its model name says "recorded:".

Errors are raised as VLMError subclasses. The Reasoner converts them into
a ReasoningResult with `error` set, and the Router uses them to fall back.
API keys reach a backend only as SecretStr from config, and must never
appear in exceptions, logs or reprs (rule 9): error messages are built from
status codes and our own words, never from request headers, and any text
taken from a response is scrubbed of the key before use.

Every latency here is time.perf_counter() around the network call.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from models.events import BackendKind


class VLMError(Exception):
    """Base class. Messages must not contain request headers or keys."""

    code = "error"


class VLMUnavailable(VLMError):
    """Connection refused, DNS failure, 5xx, circuit open, or no key configured."""

    code = "unavailable"


class VLMTimeout(VLMError):
    code = "timeout"


class VLMRateLimited(VLMError):
    code = "rate_limited"


class VLMBadResponse(VLMError):
    """The backend answered, but the payload was unusable."""

    code = "bad_response"


class VLMNotRecorded(VLMError):
    """Replay only: the recording holds no answer for this exact prompt (the event was never answered then)."""

    code = "not_recorded"


class VLMRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    images_jpeg: list[bytes] = Field(min_length=1, max_length=8)
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    max_output_tokens: int = Field(default=512, ge=16, le=4096)
    timeout_s: float = Field(gt=0, le=600)
    want_json: bool = True


class VLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    model: str
    latency_ms: float = Field(ge=0, description="Measured around the network call by the backend")
    input_tokens: int | None = Field(default=None, ge=0, description="None when the backend does not report it")
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0, description="None unless computed from reported tokens and configured prices")


class BackendHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    available: bool
    detail: str = ""
    checked_at_unix: float


class VLMBackend(ABC):
    kind: BackendKind
    model_name: str

    @abstractmethod
    async def generate(self, request: VLMRequest) -> VLMResponse:
        """One call. Must honour request.timeout_s. Raises VLMError."""

    @abstractmethod
    async def health(self) -> BackendHealth:
        """Cheap liveness probe (no image inference). Must not raise."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release HTTP clients."""


# --------------------------------------------------------------------------- mock (tests)

DEFAULT_MOCK_JSON = json.dumps({
    "description": "A person walks along the aisle.",
    "observations": [{"text": "one person is visible", "object_label": "person", "count": 1}],
    "inferences": [{"text": "the person appears to be walking towards the shelves"}],
    "confidence": 0.8,
    "uncertainty": "confident",
})


class MockVLMBackend(VLMBackend):
    """Canned responses for tests. No network, no cost.

    latency_s: awaited per call; if it exceeds request.timeout_s the call raises VLMTimeout at the timeout,
               so a "backend that never returns" is latency_s=float("inf").
    fail:      a VLMError subclass raised on every call (or on the first `fail_times` calls).
    text:      the response text, or a function of the request.
    available: what health() reports.
    """

    def __init__(self, kind: BackendKind, model_name: str = "mock-vlm", *, latency_s: float = 0.0,
                 fail: type[VLMError] | None = None, fail_times: int | None = None,
                 text: str | Callable[[VLMRequest], str] = DEFAULT_MOCK_JSON,
                 input_tokens: int | None = None, output_tokens: int | None = None, available: bool = True):
        self.kind, self.model_name = kind, model_name
        self.latency_s, self.fail, self.fail_times = latency_s, fail, fail_times
        self.text, self.input_tokens, self.output_tokens = text, input_tokens, output_tokens
        self.available = available
        self.json_mode = True
        self.calls: list[VLMRequest] = []
        self.closed = False

    async def generate(self, request: VLMRequest) -> VLMResponse:
        t = time.perf_counter()
        self.calls.append(request)
        if self.latency_s > request.timeout_s:
            await asyncio.sleep(request.timeout_s)
            raise VLMTimeout(f"mock: no answer within {request.timeout_s:g} s")
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        if self.fail is not None and (self.fail_times is None or len(self.calls) <= self.fail_times):
            raise self.fail(f"mock: configured to fail ({self.fail.__name__})")
        text = self.text(request) if callable(self.text) else self.text
        return VLMResponse(text=text, model=self.model_name, latency_ms=(time.perf_counter() - t) * 1000,
                           input_tokens=self.input_tokens, output_tokens=self.output_tokens)

    async def health(self) -> BackendHealth:
        return BackendHealth(available=self.available, detail="mock", checked_at_unix=time.time())

    async def aclose(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- recorded answers (replay)

def prompt_key(system_prompt: str, user_prompt: str) -> str:
    """What a recorded answer is matched by: the exact prompt pair. The prompt's facts (event type, camera, trigger
    reason with its track, window, frame offsets, zone) come from the candidate alone, so the same recorded scene gives
    the same prompt in a replay, while the message ids (random) differ."""
    return hashlib.sha256(f"{system_prompt}\x00{user_prompt}".encode("utf-8")).hexdigest()


class RecordedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    text: str
    model: str
    latency_ms: float | None = Field(default=None, ge=0, description="None = the recording did not measure it")
    input_tokens: int | None = None
    output_tokens: int | None = None
    json_mode: bool
    backend: BackendKind
    run_id: str
    event_id: str


class RecordedVLMBackend(VLMBackend):
    """Replays answers recorded in an earlier run through the real Reasoner, after the recorded latency (divided by
    `speed`). A prompt with no recorded answer raises VLMNotRecorded at once: nothing is invented. A prompt that
    several recorded events share (text-mode prompts hold only the question, D-041) cannot say which answer is whose,
    so it is not replayed (counted in `ambiguous`). One event's repeated prompt returns its answers in recorded order.
    Tokens are passed on as recorded; cost is never claimed."""

    def __init__(self, kind: BackendKind, answers: list[RecordedAnswer], *, speed: float = 1.0, source: str = ""):
        if speed <= 0:
            raise ValueError("speed must be > 0")
        modes = {a.json_mode for a in answers}
        if len(modes) > 1:
            raise ValueError("recorded answers mix JSON and text prompts; replay one mode at a time")
        self.kind, self.speed, self.source = kind, speed, source
        self.json_mode = modes.pop() if modes else True  # the Reasoner builds the same prompt mode as the recording
        self.model_name = "recorded:" + "+".join(sorted({a.model for a in answers}) or ["none"])
        by_key: dict[str, list[RecordedAnswer]] = {}
        for a in answers:
            by_key.setdefault(a.key, []).append(a)
        self._answers = {k: v for k, v in by_key.items() if len({(a.run_id, a.event_id) for a in v}) == 1}
        self.ambiguous = sum(len(v) for k, v in by_key.items() if k not in self._answers)
        self.n_recorded = len(answers) - self.ambiguous
        self.hits = 0
        self.misses = 0

    async def generate(self, request: VLMRequest) -> VLMResponse:
        t = time.perf_counter()
        queue = self._answers.get(prompt_key(request.system_prompt, request.user_prompt))
        if not queue:
            self.misses += 1
            raise VLMNotRecorded("recording: no answer was recorded for this prompt")
        rec = queue.pop(0)
        wait = (rec.latency_ms or 0.0) / 1000 / self.speed
        if wait > request.timeout_s:
            await asyncio.sleep(request.timeout_s)
            raise VLMTimeout(f"recording: the recorded answer took {rec.latency_ms / 1000:.1f} s, "
                             f"over this run's {request.timeout_s:g} s")
        await asyncio.sleep(wait)
        self.hits += 1
        return VLMResponse(text=rec.text, model=f"recorded:{rec.model}", latency_ms=(time.perf_counter() - t) * 1000,
                           input_tokens=rec.input_tokens, output_tokens=rec.output_tokens)

    async def health(self) -> BackendHealth:
        n = self.n_recorded
        return BackendHealth(available=n > 0, detail=f"{n} recorded answer{'s' if n != 1 else ''}"
                             + (f" from {self.source}" if self.source else ""), checked_at_unix=time.time())

    async def aclose(self) -> None:
        return None


# --------------------------------------------------------------------------- HTTP helpers

def _b64(images: list[bytes]) -> list[str]:
    return [base64.b64encode(b).decode("ascii") for b in images]


def _map_http_error(exc: Exception, who: str, timeout_s: float) -> VLMError:
    if isinstance(exc, httpx.TimeoutException):
        return VLMTimeout(f"{who}: no answer within {timeout_s:g} s")
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError)):
        return VLMUnavailable(f"{who}: cannot connect ({type(exc).__name__})")
    return VLMUnavailable(f"{who}: transport error ({type(exc).__name__})")


def _map_status(status: int, who: str) -> VLMError:
    if status == 429:
        return VLMRateLimited(f"{who}: HTTP 429 rate limited")
    if status in (401, 403):
        return VLMUnavailable(f"{who}: HTTP {status} credentials rejected")
    if status == 404:
        return VLMUnavailable(f"{who}: HTTP 404 (model not found?)")
    if status >= 500:
        return VLMUnavailable(f"{who}: HTTP {status} server error")
    return VLMBadResponse(f"{who}: HTTP {status}")


# --------------------------------------------------------------------------- Ollama (local)

class OllamaBackend(VLMBackend):
    """Ollama /api/chat with base64 images. One call in flight at a time (ARCHITECTURE section 7: a local VLM
    competes with YOLO for the same cores)."""

    kind = BackendKind.LOCAL

    def __init__(self, base_url: str, model: str, *, num_thread: int | None = None, json_mode: bool = True,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.num_thread = num_thread
        self.json_mode = json_mode  # False: the model cannot follow the JSON schema; the Reasoner asks for text
        self._client = httpx.AsyncClient(base_url=self.base_url, transport=transport)
        self._one = asyncio.Lock()

    async def generate(self, request: VLMRequest) -> VLMResponse:
        options: dict[str, object] = {"num_predict": request.max_output_tokens}
        if self.num_thread is not None:
            options["num_thread"] = self.num_thread
        payload: dict[str, object] = {
            "model": self.model_name, "stream": False, "options": options,
            "messages": [{"role": "system", "content": request.system_prompt},
                         {"role": "user", "content": request.user_prompt, "images": _b64(request.images_jpeg)}],
        }
        if request.want_json:
            payload["format"] = "json"
        async with self._one:
            t = time.perf_counter()
            try:
                r = await self._client.post("/api/chat", json=payload, timeout=request.timeout_s)
            except httpx.HTTPError as exc:
                raise _map_http_error(exc, "ollama", request.timeout_s) from None
            latency_ms = (time.perf_counter() - t) * 1000
        if r.status_code != 200:
            err = _map_status(r.status_code, "ollama")
            try:  # Ollama's error text carries no secret and says why (e.g. "exceeds the available context size")
                detail = str(r.json().get("error", ""))[:300]
            except ValueError:
                detail = ""
            if r.status_code >= 500 and "prediction aborted" in detail:
                # The model ran and Ollama stopped it (e.g. "token repeat limit reached", gemma3:4b, D-055): the
                # server is up, so this is a bad answer, not an unavailable backend.
                raise VLMBadResponse(f"ollama: HTTP {r.status_code} {detail}")
            raise type(err)(f"{err}: {detail}" if detail else str(err))
        try:
            body = r.json()
            text = body["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise VLMBadResponse("ollama: response is not a chat message") from None
        return VLMResponse(text=text, model=str(body.get("model") or self.model_name), latency_ms=latency_ms,
                           input_tokens=body.get("prompt_eval_count"), output_tokens=body.get("eval_count"))

    async def health(self) -> BackendHealth:
        now = time.time()
        try:
            r = await self._client.get("/api/tags", timeout=5.0)
        except httpx.HTTPError as exc:
            return BackendHealth(available=False, detail=f"ollama unreachable ({type(exc).__name__})", checked_at_unix=now)
        if r.status_code != 200:
            return BackendHealth(available=False, detail=f"ollama HTTP {r.status_code}", checked_at_unix=now)
        try:
            names = {m.get("name") for m in r.json().get("models", [])} | {m.get("model") for m in r.json().get("models", [])}
        except (ValueError, AttributeError):
            return BackendHealth(available=False, detail="ollama: unreadable /api/tags", checked_at_unix=now)
        wanted = {self.model_name, f"{self.model_name}:latest"}
        if not names & wanted:
            return BackendHealth(available=False, detail=f"model {self.model_name} not pulled", checked_at_unix=now)
        return BackendHealth(available=True, detail=f"{self.model_name} ready", checked_at_unix=now)

    async def aclose(self) -> None:
        await self._client.aclose()


# --------------------------------------------------------------------------- Gemini (cloud, D-021)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiBackend(VLMBackend):
    """Google Gemini generateContent over REST. The key travels only in the x-goog-api-key header."""

    kind = BackendKind.CLOUD
    json_mode = True

    def __init__(self, model: str, api_key: SecretStr, *, price_in_per_mtok_usd: float | None = None,
                 price_out_per_mtok_usd: float | None = None, base_url: str = GEMINI_BASE_URL,
                 transport: httpx.AsyncBaseTransport | None = None):
        if not model:
            raise ValueError("GeminiBackend needs a model id (VS_VLM_CLOUD_MODEL)")
        self.model_name = model
        self._key = api_key
        self.price_in, self.price_out = price_in_per_mtok_usd, price_out_per_mtok_usd
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), transport=transport,
                                         headers={"x-goog-api-key": api_key.get_secret_value()})

    def __repr__(self) -> str:  # never show the client (its headers hold the key)
        return f"GeminiBackend(model={self.model_name!r}, api_key=SecretStr('**********'))"

    def _scrub(self, text: str) -> str:
        key = self._key.get_secret_value()
        return text.replace(key, "**********") if key else text

    async def generate(self, request: VLMRequest) -> VLMResponse:
        parts: list[dict[str, object]] = [{"inline_data": {"mime_type": "image/jpeg", "data": d}}
                                          for d in _b64(request.images_jpeg)]
        parts.append({"text": request.user_prompt})
        gen: dict[str, object] = {"maxOutputTokens": request.max_output_tokens}
        if request.want_json:
            gen["responseMimeType"] = "application/json"
        payload = {"systemInstruction": {"parts": [{"text": request.system_prompt}]},
                   "contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        t = time.perf_counter()
        try:
            r = await self._client.post(f"/models/{self.model_name}:generateContent", json=payload,
                                        timeout=request.timeout_s)
        except httpx.HTTPError as exc:
            raise _map_http_error(exc, "gemini", request.timeout_s) from None
        latency_ms = (time.perf_counter() - t) * 1000
        if r.status_code != 200:
            raise _map_status(r.status_code, "gemini")
        try:
            body = r.json()
            cand = body["candidates"][0]
            text = "".join(p.get("text", "") for p in cand["content"]["parts"])
        except (ValueError, KeyError, IndexError, TypeError):
            raise VLMBadResponse("gemini: no candidate text in the response") from None
        usage = body.get("usageMetadata") or {}
        tin, tout = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
        cost = None
        if tin is not None and tout is not None and self.price_in is not None and self.price_out is not None:
            cost = (tin * self.price_in + tout * self.price_out) / 1e6
        return VLMResponse(text=self._scrub(text), model=str(body.get("modelVersion") or self.model_name),
                           latency_ms=latency_ms, input_tokens=tin, output_tokens=tout, cost_usd=cost)

    async def health(self) -> BackendHealth:
        """Model metadata lookup: no inference, no cost."""
        now = time.time()
        try:
            r = await self._client.get(f"/models/{self.model_name}", timeout=5.0)
        except httpx.HTTPError as exc:
            return BackendHealth(available=False, detail=f"gemini unreachable ({type(exc).__name__})", checked_at_unix=now)
        if r.status_code != 200:
            return BackendHealth(available=False, detail=f"gemini HTTP {r.status_code}", checked_at_unix=now)
        return BackendHealth(available=True, detail=f"{self.model_name} reachable", checked_at_unix=now)

    async def aclose(self) -> None:
        await self._client.aclose()


# --------------------------------------------------------------------------- construction from config

def make_backends(settings) -> dict[BackendKind, VLMBackend]:  # type: ignore[no-untyped-def]
    """Local always (it may be down; health() says so). Cloud only when provider, model and key are all set."""
    out: dict[BackendKind, VLMBackend] = {
        BackendKind.LOCAL: OllamaBackend(settings.vlm_local_base_url, settings.vlm_local_model,
                                         num_thread=settings.vlm_local_num_thread, json_mode=settings.vlm_local_json)}
    if (settings.vlm_cloud_provider == "gemini" and settings.vlm_cloud_model
            and settings.vlm_cloud_api_key is not None):
        out[BackendKind.CLOUD] = GeminiBackend(
            settings.vlm_cloud_model, settings.vlm_cloud_api_key,
            price_in_per_mtok_usd=settings.vlm_cloud_price_in_per_mtok_usd,
            price_out_per_mtok_usd=settings.vlm_cloud_price_out_per_mtok_usd)
    return out
