# Progress

Read this first when resuming. Update at the end of every phase.

## Correctness failures found only by measurement (keep this list)

Each passed every test written beforehand and showed up only when a real run was measured.
- **ByteTrack associated across classes** (Phase 2, D-035): worker_A's lost track was revived by the box she had
  been standing at, so she never disappeared; it would have silently broken the one labelled incident. Found
  while measuring track churn.
- **A shared track-id counter reset by every tracker construction** (Phase 2, D-035): a tracker made mid-run
  could reissue a live id. Found reading Ultralytics' source while measuring churn.
- **Arrival-order coalescing deleted every zone entry** (Phase 4, D-040): with one VLM call per track per window,
  a track's appearance candidate arrives first and takes the call, so all 3 zone entries (the only exhaustive,
  best-scoring type) lost theirs at W >= 5 s. Found by sweeping W on the recorded run; fixed by priority-aware
  coalescing.

## Results view (2026-11-20). Phase 5 paused for it

`python main.py dashboard` opens `dashboard/results_view.py` (read-only, not the Phase 7 dashboard). Every
figure is read from a file through `dashboard/sources.py`, with its source file and recorded condition beside it;
anything no file holds reads "not measured". Sections: header (phase statuses from this file, test count from the
newest `reports/pytest_*.xml`, commit from `.git`), the four annotated clips with the 12 events and 1 incident as
buttons that seek the players, contention (live stub vs live VLM), triage (priority tables, capacity arithmetic),
the scored run. Verified through Streamlit's agent API: every section renders, the person_B button opens
Camera_0003 at 9 s, the incident button seeks all four. The clips were checked in headless Edge (Chromium):
H.264 yuv420p, all four decode and seek; no re-encode was needed.
- `st.video` seeks in whole seconds, so a player opens at floor(t_start) (9.4 s -> 9 s); the page says so.
- Clicking the same event twice does not re-seek a player you scrubbed (the frontend seeks only when start_time
  changes); "Reset players to 0 s" clears it.
- Regenerate the test count with `pytest --junitxml=<reports>/pytest_<stamp>.xml` after code changes.
- Not built (Phase 7): Command Centre, AI Chat, Incident Explorer, Agent Activity.

## Phase 4 follow-up (2026-11-20). Status: done; key added, no live cloud inference yet

Phase 4 accepted. Headline: realtime triage with the real model gave priority 1 (zone) 3 of 3 answered and
priority 5 (transitions) 0 of 27.

### Done
- Git: `.gitignore` committed alone (`257488b`), then everything else (`aad9670`); `.env` is ignored and untracked
  (checked with `git status --ignored` and `git ls-files`). No key-like string in any committed file.
- Cloud model `gemini-flash-latest` (the alias); every run report logs `models_used` from the `modelVersion`
  the API returns (D-043). Escalation set to priority 1 (`none` turns it off).
- Findings recorded: cloud expected faster and better than local, premise inverted, escalation the wrong shape
  (D-043); a 1.8B local VLM gives unverifiable prose, moondream kept (D-041).
- `main.py live --slow vlm|stub`: live video, YOLO and the slow loop together (D-044). TESTING.md 4a amended:
  Ollama is part of the system under test; only the browser and IDE invalidate a run.
- 297 tests pass.

### Triage arithmetic (for the report)
- Candidates arrive at 1.52/s (91 in 60 s); gate and coalescing leave **0.63/s** that want a VLM call in the offline
  sweep (D-040), which assumed every request is served. In the realtime run the routing log holds 49 distinct events
  (0.82/s): a request refused by the full queue frees its track, so later candidates on it are not coalesced.
- Local serves about **0.14/s** without YOLO (6.4-8.1 s per call) and **0.09/s** with live YOLO (11.2 s p50,
  D-044). Free-tier cloud: about **0.17/s** (reported ~10 requests per minute; Google does not publish the limit,
  and it is not measured here).
- Both together: about **0.31/s** without contention, about 0.26/s with it: **half the stream or less.** So
  triage is not an optimisation; it is what makes the system work at all. Every figure here is an uncontrolled
  reading except the arrival counts, which are exact for this clip.

### Contention (D-044), one uncontrolled run each
- Live YOLO alone: detector p50 160 ms, 5 of 300 frames dropped per camera. With moondream: 280 ms p50, 1,559 ms
  p99, 139 of 300 dropped. Local calls 11.2 s p50. The event loop stays isolated (max 3.48 ms held up); the CPU
  does not.

### Open for the owner
- The Gemini key, in `.env` as `VS_VLM_CLOUD_PROVIDER=gemini` and `VS_VLM_CLOUD_API_KEY=...` (model defaults to
  the alias). Then one keyed run measures cloud latency and the wifi-off fallback.
- Thread caps for YOLO and Ollama (D-044): values must come from a sweep. Say if you want one.
- Controlled runs from a standalone terminal: `main.py live --slow stub`, then `main.py live --slow vlm`.

## Phase 4: VLM and routing (2026-11-20). Status: accepted

Plan source: `docs/PHASES.md`, Phase 4 section. Decisions D-040 (triage), D-041 (local model), D-042
(implementation), D-021 closed (Gemini), D-020 superseded (moondream).

### Before the phase
- `docs/PHASES.md` committed (`eaf1b52`, the repo's only commit; the rest of the project is uncommitted).
- Controlled measurement condition (TESTING.md 4a), recorded by `perceive`, `pipeline` and `vlm-bench`
  (`infrastructure/machine_condition.py`). Suspend hazard (4b) detected by `SuspendWatch`.
- D-031 amended (throughput premise); D-038 saturation framing corrected.

### Built (293 tests passed, 0 skipped, stable over two runs; no test makes a network or paid call)
- `services/vlm_service.py`: `MockVLMBackend`, `OllamaBackend`, `GeminiBackend`, `make_backends`.
- `services/frame_selection.py`: at most N keyframes, the Trigger's evidence frames, then farthest-point fill.
- `infrastructure/evidence_store.py:VideoEvidenceStore`: keyframe pixels on their own thread.
- `agents/router_agent.py:TriageRouter`: gate, priority-aware coalescing, backend choice, fallback, escalation (off).
- `agents/reasoner_agent.py:VLMReasoner`: JSON or text mode per backend, observation/inference claims,
  confidence, error codes, cloud retry once, health probes.
- Orchestrator: priority channels with recorded evictions, fallback resubmission, routing log, paced replay.
- Trigger: per-rule `priority` in `triggers.yaml` (zone 1, stationary 3, transitions 5).
- `main.py pipeline --vlm [--realtime]`, `main.py vlm-bench --run <dir> --n N`.

### Measured (all uncontrolled readings: browser and IDE open)
- moondream:1.8b cannot take 4 frames (2,048-token context) or follow the JSON schema. Owner chose one frame,
  plain text (D-041). Warm call p50 8.06 s (6.55-14.7 s, 7 calls) in the benchmark, 6.36 s (13 calls) in the
  realtime pipeline; `llama-server.exe` 2.9-3.3 GB; 2 of 10 benchmark answers empty.
- **Capacity: about 0.12-0.16 calls/s against 0.63/s left after triage.** The 1-3 s per call assumed in the
  saturation arithmetic was 2-15x optimistic here.
- Realtime replay of the 60 s run with the real model: 300 batches, perception held up at most 1.48 ms;
  91 candidates all recorded; 28 gated, 14 coalesced, 49 sent; 13 answered, 31 refused, 5 evicted.
  By priority: zone 3/3 answered, stationary 10 of 19, transitions 0 of 27.
- Description quality, 3 checked against their frames: 1 correct, 2 partly correct with one unsupported
  detail each. Not a quality measure.
- Evidence decoding 229 ms p50 per 4-frame request after batching reads (625 ms before).

### Where Phase 4 code meets earlier code
- `RouterAgent.on_evicted(candidate, decision | None, context) -> RoutingDecision` (new, abstract)
- `TriageRouter.observe(result) -> None`, `TriageRouter.on_result(result, candidate, context) -> RoutingDecision | None`
  (called by `Pipeline` when present)
- `VLMReasoner.available: dict[BackendKind, bool]`, `VLMReasoner.watch_health(interval_s)` (read by `Pipeline._context`)
- `AsyncChannel.priority_of`, `AsyncChannel.on_evict(item, reason)` (settable hooks)
- `ReasoningResult.confidence: Probability | None` (+ `reasoning_results.confidence`)
- `EventCandidate.priority` now set from `triggers.yaml`; `TriggerConfig.*.priority`
- `InMemoryMemory.routing_history(event_id)`, `.reasoning_attempts(event_id)`
- `Pipeline.routing_log: list[RoutingLogRow]`; `infrastructure/orchestrator.py:paced(batches, speed)`

### Does not work / not done
- **No live cloud call.** No Gemini key is configured, so the cloud path and the done-criterion "turn off wifi,
  the Router logs cloud failures and falls back" are shown only with mocks (`test_routing_flow.py`).
- Local results carry no claims (moondream, text mode), so the Verifier has nothing to check on them.
- Escalation is built but off: `VS_ROUTER_ESCALATE_MAX_PRIORITY` has no value.
- No controlled benchmark yet; every figure above was taken with the browser and IDE open.
- Detector contention with the VLM is unmeasured: the pipeline replays recorded detections, so YOLO did not
  run alongside Ollama.
- MORE_EVIDENCE route unused; the event-loop lag monitor is still not built.

### Open for the owner
- A Gemini key and model id in `.env` for one live cloud run (and the wifi-off check).
- A value for `VS_ROUTER_ESCALATE_MAX_PRIORITY`, or leave escalation off.
- A controlled `vlm-bench` run and a controlled realtime `pipeline --vlm --realtime`, from a standalone terminal.
- Whether the local capacity (about 0.14 calls/s) is acceptable for demos, or a larger model is worth its RAM.

### Next: Phase 5 (memory and chatbot), from `docs/PHASES.md`, when told

## Phase 3: Six-agent orchestration (2026-11-20). Status: complete

Plan source: `docs/PHASES.md`, Phase 3 section (moved from the workspace root's `phase_prompts.md` and
committed on 2026-11-20, `eaf1b52`: the repo's first commit; the rest of the project is still uncommitted).

### Before the phase: durations moved to perf_counter (D-039)
- Every duration is now a difference of `time.perf_counter()` stamps (`emitted_at_perf` on every message,
  `*_perf` on decoded frames). `time.time()` ticks at a nominal 15.625 ms here.
- Found on the way: `RealtimeClock.wait_until` could release frames up to one 15.6 ms tick early
  (asyncio sleeps on `time.monotonic()`); fixed. The Phase 1 latency test relaxed in Phase 2 is strict again.
- Phase 1 latency re-measured (10 fps set): stepped 7.2 fps/camera, e2e p50/p99 429/504 ms, proc 139/187 ms
  (CPU 24% loaded before the run); realtime 7.3 fps, e2e 189/251 ms, proc 137/168 ms, 186/600 dropped
  (5% load). D-031 lists the earlier figures that used the old clock, and one invalid run (laptop suspend).

### Built (236 tests passed, 0 skipped)
- `infrastructure/event_bus.py`: `AsyncChannel` (all five overflow policies, bounded, drops counted with
  reasons, `join()`), `EventBus` (per topic and consumer, per camera for frames, type-checked, bounded log).
- `infrastructure/orchestrator.py`: `AgentRunner` (lifecycle, 1 s status heartbeat, fault isolation),
  `Tracer` (per-event hops and per-hop latency), `Pipeline` (wiring, fast loop, drain).
- `agents/stub_agents.py`: `StubRouter`, `StubReasoner`, `StubVerifier`, `InMemoryMemory` on the real interfaces.
- `infrastructure/scenestate_store.py`: `ReplayPerception` (the real Perception agent on recorded
  detections), `recorded_batches`.
- `main.py pipeline --run <dir> [--reasoner-latency-s S] [--traces N]` prints the figures below and traces.

### Measured (recorded run `scenestates/stepped_20261119-232536`, stub slow loop)
- 300 batches x 4 cameras in 5.3 s wall. Perception held up after its own work: max 1.7 ms, mean 0.5 ms,
  against a 200 ms frame interval. 91 candidates, all routed, reasoned, verified and recorded; no channel
  above 4 items (capacities 8 to 1024).
- One event end to end (person_B entering `aisle_lane`): 7 hops (perception, trigger, router, memory,
  reasoner, verifier, memory), about 5 ms.
- With a 0.3 s stub reasoner: 74 of 91 requests refused by the 8-deep queue, each recorded as a
  `reasoner_saturated` SKIP; perception still held up at most 1.4 ms. Stepped replay is about 12x faster
  than realtime, so for a 0.3 s stub those refusals are a replay artefact.
- **Corrected framing (2026-11-20): saturation is real with a real model.** Arrival rate is set by the
  Trigger, not by replay speed: 91 candidates over 60 s of scene time is 1.5/s mean, 2.6/s in the busiest
  10 s (per-10 s counts 9, 20, 8, 14, 26, 14). A 0.3 s stub serves 3.3/s, so there is no realtime saturation.
  A VLM at 1-3 s per call serves 0.33-1.0/s, 1.5x to 4.6x below mean arrival, so 34-78% of candidates
  cannot get a call. The 1-3 s range is itself an assumption: CPU latency of the local model on this machine
  is unmeasured. Phase 4's Router therefore triages (D-040).
- **Composition, measured:** 38 of the 91 name non-person tracks (not ~58): 13 appearance, 17 disappearance,
  8 stationary. Removing all 38 leaves 53 (0.88/s mean, 1.5/s peak), still at a 1 s model's capacity, so
  quality gating alone is not enough. The 91 name only 40 distinct tracks, so per-track coalescing is the
  other lever; done in arrival order it deletes every zone entry, done by priority it keeps them (D-040).

### Where Phase 3 code meets Phase 1-2 code
- `PerceptionAgent.process_batch(frames: Sequence[DecodedFrame]) -> list[SceneState]`, called in the detector executor
- `TriggerAgent.on_scene_state(state: SceneState) -> list[EventCandidate]`;
  `TriggerAgent.on_end_of_stream(end_scene_unix: float) -> list[EventCandidate]` (new, default `[]`)
- `RouterAgent.on_reasoner_saturated(candidate: EventCandidate, decision: RoutingDecision) -> RoutingDecision` (new, abstract)
- `MemoryAgent.track_facts(camera_ids, t_start_unix, t_end_unix) -> TrackFacts`, called by the Verifier worker
- `EventBus.publish_nowait(topic, msg) -> bool`, `await EventBus.publish(topic, msg)`,
  `EventBus.channel(topic, consumer, camera_id=None) -> AsyncChannel`
- `DecodedFrame` gained required `decode_start_perf`, `ingest_perf`, `available_perf`; `Message` gained `emitted_at_perf`

### Does not work / not done
- Event-loop lag monitor (ARCHITECTURE section 2): not built.
- `InMemoryMemory`'s long-term dicts grow for the length of a run (SQLite replaces them in Phase 5).
- The stub Router's `complexity` input is a canned 0.0; real routing inputs arrive in Phase 4.

### Next: Phase 4 (VLM and routing), from `docs/PHASES.md`

## Phase 2: Trigger, scoring and correlation (2026-11-19/20). Status: steps 1-4 complete, awaiting review

### Built (213 tests passed, 0 skipped)
- SceneState recording (`main.py perceive --record`) and offline tracker replay from recorded detections
  (`infrastructure/scenestate_store.py`). Track churn (`main.py churn`, `evaluation/track_churn.py`).
- Scorer (`evaluation/scoring.py`, `main.py score`), built before the Trigger, test-first against TESTING.md.
- Track-rule Trigger (`agents/trigger_agent.py`, `config/triggers.yaml`, `main.py trigger --run <dir> --retrack`).
- Correlation (`services/correlation.py`, `main.py correlate --pred <dir>`): class-agreement links (D-037).
- Tracker adapter: class-aware association option and an id-safety fix (D-035).

### Two tracker defects, found by reading Ultralytics' source during churn tuning (D-035, both tested)
- **ByteTrack associates across classes.** worker_A's lost track was revived by the box she had been standing at,
  so she never disappeared from Camera_0001. This would have silently broken the one labelled incident in
  step 4. Fixed with class-aware association (one tracker per class).
- **A shared, class-level track-id counter is reset by every tracker construction**, so a tracker created
  mid-run can reissue an id still in use. This was already latent in the live pipeline and would have
  surfaced as impossible correlations. Fixed: the adapter restores the counter and keeps its own id space.

### Measured
- Recording `scenestates/stepped_20261119-232536`: 300 frames x 4 cameras at 5 fps. Its timing is invalid
  (tests ran alongside). Timed run: 195 s wall, detector batch p50 600 ms, CPU at 66% load from other
  applications; an uncontended 5 fps run has not been timed (D-031).
- Churn, person ids for people visible, Cameras 0000-0003: 6/4/10/6 for 4/3/5/5 at the starting settings;
  **5/4/8/4** after D-035. Person<->other id switches: 0.
- Scored run `candidates/stepped_20261119-232536_20261119-235933`:

| Type | Recall (observations, subjects) | Precision | Not in answer key |
|---|---|---|---|
| zone_entry | 3/3, 3/3 | **3/3** (0 false positives) | n/a (exhaustive) |
| stationary_object | 5/5, 2/2 | not valid | 19 |
| object_disappearance | 2/2, 1/1 | not valid | 34 |
| object_appearance | 1/2, 1/1 | not valid | 24 |
| incident | 0/1 | n/a | 4 |

- **zone_entry is the strongest result:** 3/3 recall and 3/3 precision. It is the only type whose key is
  exhaustive, so the only one where precision, and therefore a false-positive count, means anything.
- **The not-in-key transitions are correct behaviour, not noise.** 27 non-person tracks at 17 distinct
  locations gave 30 lifecycle events, 1.76 per static object: most are found once and lost once; six never
  transition; the pallet worker_A worked at gave 8 because she kept occluding it. The wrong class names are a
  symptom of low detector confidence on out-of-domain objects, not the cause. Finding: transition events
  need class or stability gating before they can drive correlation. The Trigger stays class-agnostic.
- **The one Trigger miss is a threshold we chose, not a model limitation.** The detector sees worker_A
  emerging in Camera_0002 at confidence 0.075-0.22 over 38.6-39.4 s, below the 0.25 thresholds. She crosses at
  39.6 s, and track confirmation adds 0.4 s. Tunable, but not changed on the strength of one example (D-036).
- **Correlation found the hand-off, and the strict rule shows why it does not count.** One incident links all
  four labelled worker_A observations. Cameras 0000, 0001 and 0003 pass (tIoU 0.67, 0.54, 0.82); Camera_0002
  fails (0.11), the same late appearance. Connected components over-link (person churn, an 11-event carton
  incident), which is the gating finding above, now visible downstream (D-037).
- Stationary delay 4.6-7.0 s at T = 5 s: the threshold plus labelling offset, no performance signal (D-032).

### Also fixed
- `test_fast_loop_report_is_measured` (Phase 1) asserted latencies > 0. With fake components a step fits inside
  one `time.time()` tick (~15.6 ms on Windows, Python 3.12), so 0.0 is a real measurement; the test now
  requires latencies to be measured (not None) and >= 0. Throughput figures still must be > 0.

### Open for the owner
- Stability gating on transitions and a less greedy incident grouping (D-037). Both change what correlation sees.
- Whether to revisit the 0.25 detector / new-track thresholds, which needs evidence beyond the one miss.

## Phase 1: Multi-camera ingestion and perception (2026-11-19). Status: complete, awaiting approval

### Built (each backed by tests; 136 passed, 0 skipped)
| File | What |
|---|---|
| `data/scripts/transcode.py` | ffmpeg: first 60 s, 1280x720, 10 fps, GOP 10 → `<data_root>/proc/wh026_first60s/`. Verifies decoded frame counts, writes manifest.json, SHA-256 checks originals before/after |
| `infrastructure/camera_manager.py` | `CameraRegistry`/`CameraCalibration`: id, fps, frame size, world position (−Rᵀt), heading, pitch, image→ground (rescales working res to calibration res) |
| `infrastructure/clock.py` | `SteppedClock`, `RealtimeClock`; `to_scene_unix(n, fps) = t0 + n/fps` |
| `infrastructure/video_manager.py` | `OpenCVVideoSource`; `VideoManager`: one asyncio task per camera, decode pool, cameras advance together |
| `services/detector.py` | `YoloDetector` (Ultralytics YOLO11n, batched predict) |
| `services/tracker.py` | `ByteTrackTracker`: one Ultralytics BYTETracker per camera (D-022) |
| `agents/perception_agent.py` | `YoloPerceptionAgent` → SceneState (timestamps, camera ids, boxes, labels, confidences, `<camera>:<n>` track ids) |
| `services/annotator.py` | annotated H.264 mp4 per camera |
| `infrastructure/fast_loop.py`, `infrastructure/metrics.py`, `main.py perceive` | measured run + JSON report under `<data_root>/proc/reports/` |

### Working set (verified)
4 × 1280x720, 10 fps, 600 frames (decoded count), 60.0 s. Originals unchanged (SHA-256).
Working frame n = source frame 3n (tested on synthetic video).

### Cameras (derived from calibration.json; units are the calibration's, plausibly metres)
| camera | world_xy | height | heading° | pitch° down |
|---|---|---|---|---|
| Camera_0000 | (0.00, 0.00) | 3.60 | 190.6 | 31.9 |
| Camera_0001 | (−13.69, −2.63) | 2.95 | 24.5 | 27.4 |
| Camera_0002 | (−7.00, 4.88) | 3.41 | 275.0 | 27.2 |
| Camera_0003 | (−6.52, −9.10) | 3.07 | 91.7 | 24.3 |

### Measured performance (2026-11-19, YOLO11n, imgsz 640, CPU, 8 torch threads, annotation off)
`torch.cuda.is_available()` = **False**. Reports: `data/proc/reports/perception_*_20261119-2152*.json`.

Stepped mode (no drops; 597 measured frames per camera, first 3 batches excluded):

| camera | decode FPS | inference FPS | e2e FPS | e2e p50 / p99 ms | proc p50 / p99 ms | dropped |
|---|---|---|---|---|---|---|
| Camera_0000 | 353.9 | 4.7 | 4.5 | 628.5 / 1012.9 | 205.9 / 357.0 | 0 |
| Camera_0001 | 258.0 | 4.7 | 4.5 | 628.2 / 1012.5 | 206.8 / 357.9 | 0 |
| Camera_0002 | 235.6 | 4.7 | 4.5 | 628.8 / 1012.7 | 207.8 / 358.9 | 0 |
| Camera_0003 | 241.8 | 4.7 | 4.5 | 630.7 / 1013.1 | 210.4 / 360.0 | 0 |

Detector batch of 4: p50 203.5 ms, p99 356.3 ms. Aggregate 18.6 img/s inference, 18.0 img/s end-to-end.
Stepped e2e latency includes the decoder's read-ahead queue (about 2 batches).

Realtime mode, 1× speed (216 measured frames per camera):

| camera | decode FPS | inference FPS | e2e FPS | e2e p50 / p99 ms | proc p50 / p99 ms | dropped of 600 |
|---|---|---|---|---|---|---|
| Camera_0000 | 187.4 | 3.8 | 3.7 | 316.4 / 526.5 | 258.0 / 445.2 | 381 |
| Camera_0001 | 189.5 | 3.8 | 3.7 | 317.3 / 528.3 | 259.5 / 448.2 | 381 |
| Camera_0002 | 185.7 | 3.8 | 3.7 | 319.4 / 531.1 | 260.9 / 449.5 | 381 |
| Camera_0003 | 192.2 | 3.8 | 3.7 | 322.2 / 534.1 | 263.5 / 451.6 | 381 |

Detector batch p50 255.2 ms (slower than stepped; probably decoders contending for CPU, not proven).

GPU, raw inference only (ONNX, batch 4 × 384x640, n=50 after 5 warm-up; not the pipeline):
ONNX Runtime CPU 180.9 / 255.8 ms p50/p99 = 21.3 img/s; **DirectML (Radeon 680M) 51.3 / 80.5 ms = 73.3 img/s**;
outputs agree (max abs diff 0.0027). Pipeline GPU numbers: **not measured** (not possible via Ultralytics, D-023).

### Observed by eye (one mosaic at t=30 s; not a measurement)
People in clear view are detected and tracked. Crouching or partly occluded workers are missed. COCO
mislabels cartons as "suitcase"/"laptop"; the forklift is not detected. Track ids reach #20 on Camera_0001
by 30 s, suggesting id churn. Tracking accuracy remains **unmeasured** (no ground truth).
Annotated videos: `<data_root>/proc/annotated/Camera_000N_annotated.mp4` (600 frames each).

### Does not work / not done
- CPU throughput is a measured hardware characterization, not a defect: 3.8-4.7 fps per camera across four streams (ARCHITECTURE.md section 7). Scoring samples at 5 fps in stepped mode (D-031).
- No GPU pipeline. No bus, Trigger, Memory or scorer (later phases).
- wh026.json does not exist yet.

### Open for the owner
D-007 (AGPL), D-017 (data location), D-021 (cloud provider), D-023 (build a DirectML detector?).

### Next (recommended): Phase 2
1. Decide D-023. If yes: ONNX+DirectML detector behind `Detector`, re-measure. If no: ONNX-CPU / imgsz 480 / detect at 5 fps.
2. Event bus implementation (channel table) and SceneState JSONL recording, so Trigger can be developed offline.
3. Scorer (`evaluation/scoring.py`) with unit tests.

## Phase 0: Engineering foundation (2026-11-19). Status: complete, awaiting approval

### Environment (verified 2026-11-19)
- Windows 11, Ryzen 7 7735U 8C/16T, 13.7 GB RAM, AMD Radeon 680M iGPU. **No CUDA GPU.**
- `.venv`: Python 3.12.10; torch 2.15.0+cpu, ultralytics 8.4.215, opencv 5.1.0, pydantic 2.14.4,
  pydantic-settings 2.16.3, jsonschema 4.26.0, numpy 2.5.5, streamlit 1.67.0, httpx 0.28.1, pytest 9.2.0.
- FFmpeg 8.1 on PATH. **Ollama not installed.**
- Dataset at `boston/data/raw/MTMC_Tracking_2026/test/Warehouse_026/` (outside the repo, D-017).
  4 × H.264 1920x1080, 30 fps, 1800 frames, 60.000 s. `calibration.json` (4 sensors, homography
  at 1920x1080), `vggt_reprojection_error.txt`.
- `data/annotations/wh026.json` does **not** exist yet (the owner labels it).

### What works (each backed by a passing test, 78 passed)
- All 14 message models validate and reject malformed payloads (`tests/unit/test_messages.py`).
- Annotation schema.json + Pydantic mirror, including cross-reference checks (`test_annotation_schema.py`).
- Bus channel table with the fast-producer-never-blocks rule enforced in code (`test_event_bus_spec.py`).
- Six abstract agent interfaces; fast-loop agents structurally cannot be async (`test_agent_interfaces.py`).
- SQLite schema: reasoning immutability, last-evidence protection, identity constraints (`test_sqlite_schema.py`).
- Env-var config with secrets never rendered (`test_config.py`).

### What does not exist yet
- No agent, detector, tracker, VLM, bus, clock, video or repository implementation. All are interfaces only.
- No scorer code (rule defined in TESTING.md).
- No working set in `proc/`, no `main.py`, no dashboard.

### Open questions for the owner
1. D-004: confirm the reading of "perception never awaits a model call".
2. D-007: is Ultralytics (AGPL-3.0) acceptable?
3. D-017: move `boston/data` into `vision_system/data`, or keep it outside with `VS_DATA_ROOT=../data`?
4. D-021: which cloud VLM provider?

### Next: Phase 1 (recommended)
Data and evaluation foundations, no agents:
1. `data/scripts/prepare_working_set.py`: ffmpeg transcode, ffprobe verification (600 frames/camera).
2. `data/scripts/derive_camera_poses.py`: world_xy/heading from extrinsics; homography sanity check.
3. `PrerecordedVideoSource`, `SteppedClock`, `RealtimeClock`, `CameraManager`, `JsonAnnotationSource`.
4. `evaluation/scoring.py` implementing TESTING.md §3, with unit tests on hand-built cases.
5. Integration test: 4 cameras stepped through 60 s with synchronised timestamps.
