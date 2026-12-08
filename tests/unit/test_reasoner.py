"""VLMReasoner on mock backends: parsing, observed vs inferred, retry, failure codes. No network, no cost."""

from __future__ import annotations

import asyncio
import json
import time

from agents.reasoner_agent import VLMReasoner, parse_answer
from infrastructure.evidence_store import EvidenceStore
from models.events import AgentName, BackendKind, ClaimKind, EvidenceKind, UncertaintyLevel
from models.messages import EvidenceRef, ReasoningRequest
from services.vlm_service import MockVLMBackend, VLMRateLimited, VLMTimeout, VLMUnavailable

T0 = 1_767_225_600.0
CAM = "Camera_0003"


class FakeEvidence(EvidenceStore):
    def __init__(self, fail=False):
        self.fail, self.loaded = fail, []

    async def load_jpegs(self, refs, max_side_px):
        if self.fail:
            raise FileNotFoundError("video missing")
        self.loaded.append((len(refs), max_side_px))
        return [b"jpeg"] * len(refs)

    async def persist(self, ref):
        return ref

    def exists(self, ref):
        return True


def request(backend=BackendKind.LOCAL, deadline_in=60.0, frames=3) -> ReasoningRequest:
    ev = [EvidenceRef(kind=EvidenceKind.FRAME, camera_id=CAM, uri="v.mp4", frame_index=i, t_start_unix=T0 + i / 5,
                      t_end_unix=T0 + i / 5) for i in range(frames)]
    return ReasoningRequest(camera_id=CAM, timestamp_unix=T0 + 2, source_agent=AgentName.ROUTER, event_id="e" * 32,
                            routing_decision_id="d" * 32, backend=backend, evidence=ev, prompt_id="event.describe.v1",
                            question="What happens?", context_facts=["event type: zone_entry"],
                            deadline_unix=time.time() + deadline_in)


def reasoner(local=None, cloud=None, evidence=None, retries=1) -> VLMReasoner:
    backends = {k: b for k, b in ((BackendKind.LOCAL, local), (BackendKind.CLOUD, cloud)) if b is not None}
    return VLMReasoner(backends, evidence or FakeEvidence(), image_long_edge_px=512,
                       timeouts_s={BackendKind.LOCAL: 5.0, BackendKind.CLOUD: 5.0}, cloud_retries=retries)


def go(coro):
    return asyncio.run(coro)


def test_json_answer_becomes_separate_observation_and_inference_claims():
    local = MockVLMBackend(BackendKind.LOCAL, model_name="moondream:1.8b", input_tokens=900, output_tokens=60)
    ev = FakeEvidence()
    r = go(reasoner(local=local, evidence=ev).reason(request()))
    assert r.error is None and r.description == "A person walks along the aisle." and r.confidence == 0.8
    obs = [c for c in r.claims if c.kind is ClaimKind.OBSERVATION]
    inf = [c for c in r.claims if c.kind is ClaimKind.INFERENCE]
    assert len(obs) == 1 and obs[0].object_label == "person" and obs[0].count == 1 and len(inf) == 1
    assert r.uncertainty is UncertaintyLevel.CONFIDENT and r.input_tokens == 900 and r.model == "moondream:1.8b"
    assert len(r.evidence) == 3 and ev.loaded == [(3, 512)]  # the selected frames only, downscaled
    sent = local.calls[0]
    assert len(sent.images_jpeg) == 3 and "zone_entry" in sent.user_prompt and sent.want_json
    assert json.loads(r.raw_text)  # raw text kept verbatim


def test_unstructured_output_is_kept_as_description_with_no_claims():
    r = go(reasoner(local=MockVLMBackend(BackendKind.LOCAL, text="A man stands near a shelf.")).reason(request()))
    assert r.error is None and r.description == "A man stands near a shelf." and r.claims == []
    assert r.uncertainty is UncertaintyLevel.UNCERTAIN and r.confidence is None


def test_confident_without_observations_is_downgraded_and_bad_confidence_is_dropped():
    text = json.dumps({"description": "d", "observations": [], "inferences": [{"text": "i"}],
                       "confidence": 7, "uncertainty": "confident"})
    r = go(reasoner(local=MockVLMBackend(BackendKind.LOCAL, text=text)).reason(request()))
    assert r.uncertainty is UncertaintyLevel.UNCERTAIN and r.confidence is None
    text2 = json.dumps({"description": "dark", "uncertainty": "insufficient_evidence", "confidence": 0.1})
    r2 = go(reasoner(local=MockVLMBackend(BackendKind.LOCAL, text=text2)).reason(request()))
    assert r2.uncertainty is UncertaintyLevel.INSUFFICIENT_EVIDENCE and r2.error is None


def test_parse_tolerates_fences_and_prose():
    assert parse_answer('```json\n{"description": "x"}\n```').description == "x"
    assert parse_answer('Sure! {"description": "y"} hope it helps').description == "y"
    assert parse_answer("no json here") is None and parse_answer("[1, 2]") is None


def test_cloud_is_retried_once_then_reports_the_error_code():
    cloud = MockVLMBackend(BackendKind.CLOUD, fail=VLMUnavailable)
    rs = reasoner(cloud=cloud)
    r = go(rs.reason(request(BackendKind.CLOUD)))
    assert len(cloud.calls) == 2 and r.error.startswith("unavailable:") and "after 2 attempts" in r.error
    assert r.uncertainty is UncertaintyLevel.INSUFFICIENT_EVIDENCE and not r.claims and r.latency_ms is not None
    assert rs.available[BackendKind.CLOUD] is False  # marked down; the Router stops choosing it
    flaky = MockVLMBackend(BackendKind.CLOUD, fail=VLMRateLimited, fail_times=1)
    assert go(reasoner(cloud=flaky).reason(request(BackendKind.CLOUD))).error is None and len(flaky.calls) == 2


def test_local_is_not_retried_and_a_timeout_is_reported():
    local = MockVLMBackend(BackendKind.LOCAL, fail=VLMTimeout)
    r = go(reasoner(local=local).reason(request()))
    assert len(local.calls) == 1 and r.error.startswith("timeout:")


def test_expired_request_and_missing_evidence_make_no_call():
    local = MockVLMBackend(BackendKind.LOCAL)
    r = go(reasoner(local=local).reason(request(deadline_in=-1)))
    assert r.error.startswith("deadline:") and local.calls == []
    r2 = go(reasoner(local=local, evidence=FakeEvidence(fail=True)).reason(request()))
    assert r2.error.startswith("evidence:") and local.calls == []
    r3 = go(reasoner(local=local).reason(request(BackendKind.CLOUD)))
    assert r3.error.startswith("no_backend:")


def test_health_probe_updates_availability():
    local = MockVLMBackend(BackendKind.LOCAL, available=False)
    rs = reasoner(local=local)
    go(rs.probe())
    assert rs.available[BackendKind.LOCAL] is False and rs.available[BackendKind.CLOUD] is False
    local.available = True
    go(rs.probe())
    assert rs.available[BackendKind.LOCAL] is True


def test_text_mode_backend_gets_the_plain_prompt_and_its_answer_is_a_description_without_claims():
    from agents.reasoner_agent import TEXT_SYSTEM_PROMPT

    local = MockVLMBackend(BackendKind.LOCAL, text='A man walks. {"description": "not parsed"}')
    local.json_mode = False
    r = go(reasoner(local=local).reason(request(frames=1)))
    sent = local.calls[0]
    assert sent.system_prompt == TEXT_SYSTEM_PROMPT and sent.want_json is False and len(sent.images_jpeg) == 1
    assert r.error is None and r.description.startswith("A man walks.") and r.claims == []
    assert r.uncertainty is UncertaintyLevel.UNCERTAIN and r.confidence is None


def test_text_mode_prompt_is_the_question_only():
    local = MockVLMBackend(BackendKind.LOCAL, text="A man walks.")
    local.json_mode = False
    go(reasoner(local=local).reason(request(frames=1)))
    assert local.calls[0].user_prompt == "What happens?"


def test_an_empty_answer_is_a_bad_response_not_a_description():
    r = go(reasoner(local=MockVLMBackend(BackendKind.LOCAL, text="  \n")).reason(request()))
    assert r.error.startswith("bad_response:") and r.description is None


def test_parse_answer_accepts_bare_strings_for_inferences_and_observations():
    """qwen2.5vl:3b (bench 2026-12-07, D-053) writes inferences as plain strings. The answer used to be dropped
    whole, observations included; a bare string now becomes the item's text and nothing else is invented."""
    raw = ('{"description": "A person is standing in an aisle.", '
           '"observations": [{"text": "A person is standing.", "object_label": "person", "count": 1}, "Boxes on shelves"], '
           '"inferences": ["The person is likely waiting."], "confidence": 0.9, "uncertainty": "uncertain"}')
    a = parse_answer(raw)
    assert a is not None
    assert [(o.text, o.object_label, o.count) for o in a.observations] == [
        ("A person is standing.", "person", 1), ("Boxes on shelves", None, None)]
    assert [i.text for i in a.inferences] == ["The person is likely waiting."]


def test_parse_answer_reads_a_null_string_label_as_no_label():
    """qwen2.5vl:3b copied the prompt's '<person|...|null>' as the string "null" (D-053); it is no label."""
    a = parse_answer('{"observations": [{"text": "shelves", "object_label": "null"}, '
                     '{"text": "x", "object_label": " None "}, {"text": "y", "object_label": "person"}]}')
    assert [o.object_label for o in a.observations] == [None, None, "person"]


def test_parse_answer_keeps_an_observation_whose_count_is_not_a_number():
    """gemma3:4b wrote "count": "multiple" (bench 2026-12-07, D-055); the whole answer was dropped. The observation
    is kept with no count: a word is not a number, and none is invented."""
    a = parse_answer('{"observations": [{"text": "boxes", "object_label": "box", "count": "multiple"}, '
                     '{"text": "two people", "object_label": "person", "count": 2}, '
                     '{"text": "a pallet", "object_label": "pallet", "count": "1"}, '
                     '{"text": "x", "object_label": "box", "count": -3}, {"text": "y", "object_label": "box", "count": 2.5}]}')
    assert a is not None
    assert [(o.object_label, o.count) for o in a.observations] == [
        ("box", None), ("person", 2), ("pallet", 1), ("box", None), ("box", None)]


def test_an_unrecorded_prompt_in_a_replay_is_a_failed_call_not_a_down_backend():
    from agents.reasoner_agent import SYSTEM_PROMPT, user_prompt
    from services.vlm_service import RecordedAnswer, RecordedVLMBackend, prompt_key

    req = request()
    rec = RecordedAnswer(key=prompt_key(SYSTEM_PROMPT, user_prompt(req)), text='{"description": "d", "observations": '
                         '[], "inferences": [], "uncertainty": "uncertain"}', model="gemma3:4b", latency_ms=1.0,
                         json_mode=True, backend=BackendKind.LOCAL, run_id="r", event_id="e")
    rs = reasoner(local=RecordedVLMBackend(BackendKind.LOCAL, [rec]))
    first = go(rs.reason(req))
    assert first.error is None and first.model == "recorded:gemma3:4b" and first.description == "d"
    again = go(rs.reason(req))  # its one recorded answer is used up
    assert again.error.startswith("not_recorded:") and rs.available[BackendKind.LOCAL] is True
