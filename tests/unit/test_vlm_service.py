"""VLM backends behind one interface. No network: httpx.MockTransport stands in for Ollama and Gemini.
No test here makes a paid API call."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest
from pydantic import SecretStr

from models.events import BackendKind
from services.vlm_service import (
    GeminiBackend,
    MockVLMBackend,
    OllamaBackend,
    VLMBackend,
    VLMBadResponse,
    VLMRateLimited,
    VLMRequest,
    VLMTimeout,
    VLMUnavailable,
    make_backends,
)

KEY = "AIzaFAKE-test-key-0123456789"
IMG = b"\xff\xd8fake-jpeg\xff\xd9"


def req(**over) -> VLMRequest:
    d = dict(images_jpeg=[IMG, IMG], system_prompt="sys", user_prompt="what happens?", timeout_s=5.0)
    d.update(over)
    return VLMRequest(**d)


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ mock

def test_every_backend_is_a_vlmbackend():
    assert issubclass(MockVLMBackend, VLMBackend) and issubclass(OllamaBackend, VLMBackend)
    assert issubclass(GeminiBackend, VLMBackend)


def test_mock_returns_canned_text_with_measured_latency_and_records_calls():
    m = MockVLMBackend(BackendKind.LOCAL, latency_s=0.02, text="hello", input_tokens=10, output_tokens=3)
    r = run(m.generate(req()))
    assert r.text == "hello" and r.latency_ms >= 15 and r.input_tokens == 10 and len(m.calls) == 1


def test_mock_failure_modes():
    with pytest.raises(VLMUnavailable):
        run(MockVLMBackend(BackendKind.CLOUD, fail=VLMUnavailable).generate(req()))
    flaky = MockVLMBackend(BackendKind.CLOUD, fail=VLMRateLimited, fail_times=1)
    with pytest.raises(VLMRateLimited):
        run(flaky.generate(req()))
    assert run(flaky.generate(req())).text  # second call succeeds
    with pytest.raises(VLMTimeout):  # a backend that never answers hits the request timeout
        run(MockVLMBackend(BackendKind.LOCAL, latency_s=float("inf")).generate(req(timeout_s=0.05)))
    assert run(MockVLMBackend(BackendKind.LOCAL, available=False).health()).available is False


# ------------------------------------------------------------------ Ollama

def ollama(handler, **kw) -> OllamaBackend:
    return OllamaBackend("http://ollama.test:11434", "moondream:1.8b", transport=httpx.MockTransport(handler), **kw)


def test_ollama_sends_images_as_base64_json_mode_and_thread_cap():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"model": "moondream:1.8b", "message": {"role": "assistant", "content": "{}"},
                                         "prompt_eval_count": 700, "eval_count": 40})

    r = run(ollama(handler, num_thread=4).generate(req(max_output_tokens=200)))
    body = seen["body"]
    assert seen["path"] == "/api/chat" and body["model"] == "moondream:1.8b" and body["stream"] is False
    assert body["format"] == "json" and body["options"] == {"num_predict": 200, "num_thread": 4}
    user = body["messages"][1]
    assert user["images"] == [base64.b64encode(IMG).decode()] * 2 and user["content"] == "what happens?"
    assert r.input_tokens == 700 and r.output_tokens == 40 and r.cost_usd is None and r.latency_ms >= 0


@pytest.mark.parametrize("handler, exc", [
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused", request=r)), VLMUnavailable),
    (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=r)), VLMTimeout),
    (lambda r: httpx.Response(404, json={"error": "model not found"}), VLMUnavailable),
    (lambda r: httpx.Response(500), VLMUnavailable),
    (lambda r: httpx.Response(200, json={"unexpected": 1}), VLMBadResponse),
])
def test_ollama_errors_map_to_vlm_errors(handler, exc):
    with pytest.raises(exc):
        run(ollama(handler).generate(req()))


def test_ollama_health_requires_the_model_to_be_pulled():
    tags = {"models": [{"name": "llava:latest", "model": "llava:latest"}]}
    assert run(ollama(lambda r: httpx.Response(200, json=tags)).health()).available is False
    tags["models"].append({"name": "moondream:1.8b", "model": "moondream:1.8b"})
    assert run(ollama(lambda r: httpx.Response(200, json=tags)).health()).available is True

    def down(r):
        raise httpx.ConnectError("refused", request=r)
    assert run(ollama(down).health()).available is False  # never raises


# ------------------------------------------------------------------ Gemini

def gemini(handler, **kw) -> GeminiBackend:
    return GeminiBackend("gemini-test-flash", SecretStr(KEY), transport=httpx.MockTransport(handler), **kw)


def test_gemini_key_only_in_header_and_usage_and_cost_reported():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["req"] = request
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": '{"description": "x"}'}]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100}, "modelVersion": "gemini-test-flash"})

    r = run(gemini(handler, price_in_per_mtok_usd=0.10, price_out_per_mtok_usd=0.40).generate(req()))
    rq = seen["req"]
    assert rq.headers["x-goog-api-key"] == KEY
    assert KEY not in str(rq.url) and KEY.encode() not in rq.content
    body = json.loads(rq.content)
    parts = body["contents"][0]["parts"]
    assert [p["inline_data"]["mime_type"] for p in parts[:2]] == ["image/jpeg"] * 2 and parts[2]["text"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert rq.url.path.endswith("/models/gemini-test-flash:generateContent")
    assert r.input_tokens == 1000 and r.output_tokens == 100 and r.cost_usd == pytest.approx(0.00014)


def test_gemini_cost_is_none_without_configured_prices():
    ok = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}],
          "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1}}
    assert run(gemini(lambda r: httpx.Response(200, json=ok)).generate(req())).cost_usd is None


@pytest.mark.parametrize("status, exc", [(429, VLMRateLimited), (401, VLMUnavailable), (403, VLMUnavailable),
                                         (503, VLMUnavailable), (400, VLMBadResponse)])
def test_gemini_errors_never_contain_the_key(status, exc):
    with pytest.raises(exc) as info:
        run(gemini(lambda r: httpx.Response(status, json={"error": {"message": f"bad key {KEY}"}})).generate(req()))
    assert KEY not in str(info.value)


def test_gemini_offline_is_unavailable_and_repr_hides_the_key():
    def offline(r):
        raise httpx.ConnectError("getaddrinfo failed", request=r)
    b = gemini(offline)
    with pytest.raises(VLMUnavailable) as info:
        run(b.generate(req()))
    assert KEY not in str(info.value) and KEY not in repr(b)
    assert run(b.health()).available is False


def test_make_backends_builds_cloud_only_with_provider_model_and_key():
    from config import Settings

    # _env_file=None: the developer's real .env (which may hold a key) must not decide this test
    assert set(make_backends(Settings(_env_file=None, vlm_cloud_provider="none"))) == {BackendKind.LOCAL}
    assert set(make_backends(Settings(_env_file=None, vlm_cloud_provider="gemini", vlm_cloud_model="m"))) == {BackendKind.LOCAL}
    both = make_backends(Settings(_env_file=None, vlm_cloud_provider="gemini", vlm_cloud_model="m", vlm_cloud_api_key=KEY))
    assert set(both) == {BackendKind.LOCAL, BackendKind.CLOUD} and KEY not in repr(both)


def test_ollama_text_mode_sends_no_format_and_keeps_the_error_reason():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(400, json={"error": "request (2929 tokens) exceeds the available context size (2048 tokens)"})

    with pytest.raises(VLMBadResponse) as info:
        run(ollama(handler, json_mode=False).generate(req(want_json=False)))
    assert "format" not in seen["body"] and "exceeds the available context size" in str(info.value)


def test_gemini_reports_the_model_version_that_answered_not_the_alias():
    ok = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}], "modelVersion": "gemini-3.7-flash-001"}
    b = GeminiBackend("gemini-flash-latest", SecretStr(KEY), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ok)))
    assert run(b.generate(req())).model == "gemini-3.7-flash-001"


def test_ollama_aborted_prediction_is_a_bad_answer_not_a_down_backend():
    """gemma3:4b looped and Ollama aborted it with HTTP 500 (D-055). The server is up and answered, so this is
    bad_response; 'unavailable' made the Router skip the next event as reasoning_unavailable."""
    def aborted(request):
        return httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})

    with pytest.raises(VLMBadResponse, match="token repeat limit"):
        run(ollama(aborted).generate(req()))

    def crashed(request):
        return httpx.Response(500, json={"error": "llama runner process has terminated"})

    with pytest.raises(VLMUnavailable):  # any other 5xx still means the backend is down
        run(ollama(crashed).generate(req()))


# ------------------------------------------------------------------ recorded answers (replay, D-063)

def _rec(key="k", text="answer", event="e1", latency_ms=20.0, json_mode=True, run_id="r1", model="gemma3:4b"):
    from services.vlm_service import RecordedAnswer
    return RecordedAnswer(key=key, text=text, model=model, latency_ms=latency_ms, input_tokens=7, output_tokens=3,
                          json_mode=json_mode, backend=BackendKind.LOCAL, run_id=run_id, event_id=event)


def test_recorded_backend_replays_the_answer_after_the_recorded_latency_and_says_it_is_recorded():
    from services.vlm_service import RecordedVLMBackend, prompt_key
    r = req(system_prompt="sys", user_prompt="facts of e1")
    b = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=prompt_key("sys", "facts of e1"), latency_ms=60.0)])
    resp = run(b.generate(r))
    assert resp.text == "answer" and resp.model == "recorded:gemma3:4b" and b.model_name == "recorded:gemma3:4b"
    assert resp.latency_ms >= 55 and resp.cost_usd is None and resp.input_tokens == 7  # measured wait, no cost claimed
    assert (b.hits, b.misses) == (1, 0)


def test_recorded_backend_never_invents_an_answer_for_an_unrecorded_prompt():
    from services.vlm_service import RecordedVLMBackend, VLMNotRecorded, prompt_key
    b = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=prompt_key("sys", "facts of e1"))])
    with pytest.raises(VLMNotRecorded):
        run(b.generate(req(system_prompt="sys", user_prompt="facts of another event")))
    assert (b.hits, b.misses) == (0, 1) and VLMNotRecorded.code == "not_recorded"
    # used up: a recorded answer is replayed once per recorded call
    b2 = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=prompt_key("sys", "u"))])
    run(b2.generate(req(system_prompt="sys", user_prompt="u")))
    with pytest.raises(VLMNotRecorded):
        run(b2.generate(req(system_prompt="sys", user_prompt="u")))


def test_a_prompt_shared_by_several_recorded_events_is_not_replayed():
    from services.vlm_service import RecordedVLMBackend, VLMNotRecorded, prompt_key
    k = prompt_key("sys", "What happens?")  # text mode: the question only, the same for every event of a type
    b = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=k, event="e1", text="a"), _rec(key=k, event="e2", text="b"),
                                               _rec(key="other", event="e3")])
    assert b.ambiguous == 2 and b.n_recorded == 1
    with pytest.raises(VLMNotRecorded):
        run(b.generate(req(system_prompt="sys", user_prompt="What happens?")))


def test_recorded_latency_over_the_timeout_is_a_timeout_and_speed_divides_the_wait():
    from services.vlm_service import RecordedVLMBackend, prompt_key
    k = prompt_key("sys", "u")
    slow = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=k, latency_ms=5000.0)])
    with pytest.raises(VLMTimeout):
        run(slow.generate(req(system_prompt="sys", user_prompt="u", timeout_s=0.05)))
    fast = RecordedVLMBackend(BackendKind.LOCAL, [_rec(key=k, latency_ms=5000.0)], speed=100.0)
    assert run(fast.generate(req(system_prompt="sys", user_prompt="u"))).latency_ms < 1000


def test_recorded_backend_takes_the_recording_prompt_mode_and_rejects_a_mix():
    from services.vlm_service import RecordedVLMBackend
    assert RecordedVLMBackend(BackendKind.LOCAL, [_rec(json_mode=False)]).json_mode is False
    with pytest.raises(ValueError):
        RecordedVLMBackend(BackendKind.LOCAL, [_rec(json_mode=False), _rec(key="b", event="e2", json_mode=True)])
    h = run(RecordedVLMBackend(BackendKind.LOCAL, [], source="demo.db").health())
    assert h.available is False and "0 recorded answers" in h.detail
