# Agents

Interfaces: `agents/base.py`. Six functional components, not six LLMs.
Only the Reasoner calls a model, and the chatbot (a service, not an
agent) may call one to phrase answers. Everything else is deterministic
Python. Each agent's logic is plain methods (message in, message out), so
it can be unit-tested without the bus. Wiring to channels lives in the runtime.

| Agent | Loop | Consumes | Produces | Model? |
|---|---|---|---|---|
| Perception | fast | DecodedFrame batch | SceneState (FrameObservation + ObjectTracks) | YOLO (own thread) |
| Trigger | fast | SceneState, clock ticks | EventCandidate | no |
| Router | slow | EventCandidate + RoutingContext | RoutingDecision, ReasoningRequest | no |
| Reasoner | slow | ReasoningRequest | ReasoningResult | VLM (local or cloud) |
| Verifier | slow | ReasoningResult + TrackFacts | VerificationResult | no |
| Memory | slow | SceneState, candidates, decisions, results, incidents | EventRecord, TrackFacts, summaries | no |

Fast-loop agents subclass `FastLoopAgent`, which rejects `async` methods
at class-creation time (rule 2).

## Perception (`PerceptionAgent`): implemented in Phase 1 as `agents/perception_agent.py:YoloPerceptionAgent`
- `YoloPerceptionAgent(detector: Detector, tracker_factory: Callable[[str], Tracker])`
- After each call, `last_timing: BatchTiming` holds the detect, per-camera track and build durations.
- `process_batch(frames: Sequence[DecodedFrame]) -> list[SceneState]`: sync, on the dedicated detector thread.
- `reset(camera_id: str | None = None) -> None`
- Depends on `services.detector.Detector` (batch inference) and one `services.tracker.Tracker` per camera.
- Track ids: `"<camera_id>:<int>"`. Emits a FRAME `EvidenceRef` per frame at zero cost.
- Tests: fake Detector/Tracker → SceneState shape; empty frames; id prefixing; frame-gap handling.

## Trigger (`TriggerAgent`, `TriggerRule`): track rules implemented in Phase 2 as `agents/trigger_agent.py:TrackRuleTrigger`
- `on_scene_state(state) -> list[EventCandidate]`, `on_tick(now_scene_unix) -> list[EventCandidate]`,
  and `on_end_of_stream(end_scene_unix)` for prerecorded streams (closes open stationary episodes).
- Parameters in `config/triggers.yaml` (D-036); every rule has `class_filter`, empty meaning any
  class (class-agnostic by design; bare person-stationary is too common to alert on in production, D-029).
- Implemented rules: track appearance and track disappearance (`object_disappearance`, D-030), zone
  entry/exit (point-in-polygon on the box bottom-centre), stationary (still window ≥ T s). Every
  candidate is emitted only once its interval has happened (no candidate describes the future).
  Stationary is emitted at dwell end, backdated to when motion stopped, with the alert time in
  `supporting_values.alert_unix`; if motion stopping was not observed, `t_start` falls back to the
  track's first observation (`start_observed = 0`). D-032 (resolved) also records the realtime
  open-span model for Phase 7.
- Not yet implemented: interaction (box proximity over time), visual change (frame-difference energy
  outside tracked boxes), periodic keyframe.
- **Every Trigger rule is per-camera.** A rule sees one camera's tracks and emits candidates with
  exactly one `camera_id`. No Trigger rule may read another camera's tracks or emit
  `cross_camera_movement`. Cross-camera claims belong to the correlation service (next section).
- Cooldown/de-duplication per (rule, object or zone). Each candidate carries `reason`,
  `trigger_rule`, `supporting_values` and ≥ 1 evidence ref.
- Budget: < 2 ms per SceneState target (to be measured).

## Router (`RouterAgent`)
- `decide(candidate, context) -> RoutingDecision`
- `build_request(candidate, decision, wall_now_unix) -> ReasoningRequest | None`
- `on_reasoner_saturated(candidate, decision) -> RoutingDecision` (Phase 3): the request queue refused
  the request; returns the SKIP decision to record, `reason_code=reasoner_saturated`
- `on_evicted(candidate, decision | None, context) -> RoutingDecision` (Phase 4): a queued candidate or
  request was pushed out by a more urgent one; returns the SKIP, `reason_code=evicted_lowest_priority`
- `on_backend_failure(failed, candidate, context) -> RoutingDecision`
- Phase 4: `agents/router_agent.py:TriageRouter(RouterConfig)`. Extra methods the orchestrator calls when
  present: `observe(result)` (measured latency per backend) and `on_result(result, candidate, context) ->
  RoutingDecision | None` (escalation; off unless `VS_ROUTER_ESCALATE_MAX_PRIORITY` is set).
- Triage first (D-040): stale → low_track_quality (G = 0.40 on trigger_confidence) → coalesced (W = 10 s,
  priority-aware); then backend: multi_object / local_unavailable / local_too_slow → CLOUD, else LOCAL,
  or no_backend. Fallback: cloud (retried once by the Reasoner) → local → SKIP reasoning_unavailable.
- `build_request` picks keyframes with `services/frame_selection.py:select_keyframes` (at most N = 4;
  the local backend gets 1, the Trigger's own first evidence frame, D-041). Never a clip.
- Phase 3 stand-in `StubRouter` is kept for the orchestration tests. Policy table in ARCHITECTURE.md §8.
  Tests: `test_router.py` (decision table, coalescing, fallback, escalation, keyframes),
  `integration/test_routing_flow.py` (cloud down for the full run, cloud failing mid-call, stalled local).

## Reasoner (`ReasonerAgent`)
- `async reason(request) -> ReasoningResult`. Never raises.
- Phase 3 stand-in: `StubReasoner`, a valid result with a fixed description and `uncertainty=uncertain`;
  configurable latency and failure for tests.
- Phase 4: `agents/reasoner_agent.py:VLMReasoner(backends, evidence_store, ...)`. One `VLMBackend`
  interface (`services/vlm_service.py`): `OllamaBackend` (local), `GeminiBackend` (cloud, D-021),
  `MockVLMBackend` (tests). Keyframes are decoded by `infrastructure/evidence_store.py:VideoEvidenceStore`
  on its own thread.
- JSON-mode backends get a schema asking for observations and inferences separately, a 0-1 confidence and
  an uncertainty level; they become `Claim`s of kind observation / inference. Text-mode backends
  (moondream, D-041) get the question only and return a description with no claims, `uncertain`.
  Output that is not the schema is kept as the description; raw text is always verbatim.
  The JSON parser also accepts items written as bare strings (the string is the text) and reads a
  "null" label as no label (qwen2.5vl:3b, D-053).
- Errors are `"<code>: <detail>"` (unavailable, timeout, rate_limited, bad_response, deadline, evidence,
  no_backend); an empty answer is `bad_response`. A cloud call is retried once.
- Availability: last call outcome plus `watch_health(interval)` probing each backend every status interval.
- Tests: `test_reasoner.py`, `test_vlm_service.py` (httpx MockTransport; no network, no paid call).

## Verifier (`VerifierAgent`)
- `verify(result, facts: TrackFacts) -> VerificationResult`. Pure.
- Built (Review Phase 2 Step 2): `agents/verifier_agent.py:TrackFactVerifier(detector_labels)`, rules in D-051.
  `StubVerifier` (always `uncertain`) stays for the Phase 3 stub tests.
- A class the detector does not have (e.g. forklift) is `uncertain`, never `unsupported`. A same-identity
  claim is `unsupported` (identity tentative).
- Observation claims: label present in window? count consistent? track id exists? time inside
  window? → supported / unsupported / uncertain (uncheckable). Inference claims: never "supported".
- Never edits reasoning. It only references `reasoning_result_id`.

## Memory (`MemoryAgent`)
- Phase 3 stand-in: `InMemoryMemory`, dicts with the real signatures. Short-term history bounded to
  `VS_MEMORY_SHORT_TERM_S` (30 s) per camera; the long-term dicts stand in for SQLite and grow for one run.
- Phase 4: an event can have several reasoning results (a failed cloud call, then the local fallback).
  Insert-only is per result; the event shows its latest successful result. `routing_history(event_id)` and
  `reasoning_attempts(event_id)` return everything recorded.
- Writes: `record_scene_states`, `record_candidate`, `record_routing`, `record_reasoning` (insert-only),
  `record_verification`, `record_incident`.
- Reads: `get_event`, `query_events(EventQuery)`, `track_facts(...)`, `short_term(camera_id)` (bounded deque),
  `scene_summary(camera_id, window_s)`.
- Backed by `database.repository.EventRepository` on one sqlite thread.

## Correlation service (`IncidentCorrelator`, `GroundProjector`; `services/correlation_service.py`)
- Not an agent. The only component that makes cross-camera claims, and it makes them as links
  between per-camera events, never as a multi-camera event from the Trigger (D-030).
- Cross-camera movement: an exit in camera A (`object_disappearance`) followed by an appearance in
  camera B (`object_appearance`), with plausible world-plane geometry via `GroundProjector`.
  Output is an `IncidentRecord` linking at least two events, identity always TENTATIVE (rule 6).
- `correlate(new_event, recent) -> IncidentRecord | None`, run on the slow loop over stored events.
- Phase 2 implementation: `services/correlation.py:TransitionCorrelator` (D-037). Links need **class agreement**
  (same majority label), timing within [-2 s, +5 s], and plausible ground distance. Track class and foot
  positions come from a `TrackFacts` lookup (offline: built from recorded SceneStates; live: Memory).
  Offline `group()` makes one incident per connected component of links.
- Scored at incident level only, per-camera breakdown reported (docs/TESTING.md section 3).

## Orchestration (Phase 3, `infrastructure/orchestrator.py`)
- `Pipeline(perception, trigger, router, reasoner, verifier, memory, bus, tracer, status_interval_s)`:
  wires the six agents onto `EventBus` (one `AsyncChannel` per topic and consumer, `CHANNELS` table).
  `await run(batches)` runs one stream, drains every queue, stops. `status()` returns every agent's
  current `AgentStatus` while it runs.
- `AgentRunner`: start, stop, health per agent; `AgentStatus` on the bus every `VS_STATUS_INTERVAL_S`;
  a raising handler marks the agent DEGRADED, publishes status at once, and the worker continues.
- `Tracer`: per-event ordered hops with per-hop latency from `perf_counter` stamps; bounded.
- Replay: `infrastructure/scenestate_store.py:ReplayPerception` is the real `YoloPerceptionAgent`
  with recorded detections; `recorded_batches(runs)` yields frames as VideoManager would.

## Non-agent components
- `infrastructure/`: CameraManager, VideoSource, PlaybackClock, AnnotationSource, EvidenceStore, event bus.
- `services/`: Detector, Tracker, VLMBackend, GroundProjector/IncidentCorrelator, ChatbotService.
