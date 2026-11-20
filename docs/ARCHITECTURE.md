# Architecture

Status: Phase 0 design. Interfaces exist in code; implementations do not yet.
Data: NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, CC BY 4.0.

## 1. The constraint everything follows from

VLM calls are slow (seconds on this CPU-only laptop) and cloud calls cost
money. The system therefore has two loops that share nothing but bounded,
non-blocking hand-offs:

```
                FAST LOOP (every frame, never waits on a VLM)
 ┌──────────────┐  frames.<cam>   ┌────────────┐ scene_states.trigger ┌─────────┐
 │CameraManager │ ──LATEST_ONLY──▶│ Perception │ ───DROP_OLDEST──────▶│ Trigger │
 │4 reader thr. │  (cap 1/cam)    │YOLO+ByteTr.│                      │ rules   │
 └──────┬───────┘                 └─────┬──────┘                      └──┬───┬──┘
        │ PlaybackClock (t0_unix)       │ scene_states.memory            │   │
        │                               │ (DROP_OLDEST, 1024)            │   │ candidates.memory (DROP_OLDEST)
════════╪═══════════════════════════════╪════════════════════════════════╪═══╪══════ publish_nowait only
        │       SLOW LOOP (event-driven, may await I/O and models)       │   │
        │                               ▼                                │   ▼
        │                         ┌──────────┐◀── routing / reasoning / ─┼─┌──────────┐
        │                         │  Memory  │    verification records   │ │  Memory  │ (same agent)
        │                         │ SQLite   │                           │ └──────────┘
        │                         └────┬─────┘                           │
        │                              │ track_facts      candidates.router (DROP_LOWEST_PRIORITY, 64)
        │                              ▼                                 ▼
        │                        ┌──────────┐ reasoning_   ┌──────────┐ reasoning_ ┌────────┐
        │                        │ Verifier │◀─results─────│ Reasoner │◀─requests──│ Router │
        │                        └──────────┘              │local|cloud│ (cap 8,   └────────┘
        │                                                  └──────────┘  DROP_NEWEST)
        └── EvidenceStore.read_at() (random access on a separate decoder handle, slow loop only)
```

## 2. Process and thread model

One Python process, one asyncio event loop, plus dedicated threads:

| Thread / task | Work | Why |
|---|---|---|
| 4 × asyncio task (one per camera) + 4-thread decode pool | `VideoSource.read_next()` via `run_in_executor` (Phase 1: `infrastructure/video_manager.py`) | cv2 decode blocks; the task does the pacing and hand-off on the loop |
| 1 × detector executor | `PerceptionAgent.process_batch` (YOLO batch of ≤4 + ByteTrack) | CPU-bound; torch releases the GIL. **Used by nothing else**, so slow-loop work can never queue ahead of a frame |
| 1 × sqlite thread | all `EventRepository` calls | one connection, one owner |
| default executor | evidence JPEG encoding, file I/O | slow loop only |
| event loop | Trigger (inline, sub-ms), Router, Reasoner HTTP, Verifier, bus | async I/O |
| external process | Ollama server | separate CPU consumer (see §7) |

An event-loop lag monitor (planned, **not built yet**) would measure how late a periodic 50 ms
`sleep` wakes up. If a slow-loop coroutine blocks the loop, it shows up as
measured lag and degrades the agent's status.

## 3. Fast loop vs slow loop: the separation

**Fast loop** = VideoManager → Perception → Trigger (Phase 1 implements the
first two in `infrastructure/fast_loop.py`). One iteration ("tick"):

1. `async for batch in VideoManager.batches()` yields frame *n* of every
   camera together (stepped: every n; realtime: the newest n all cameras have).
2. `await loop.run_in_executor(detector_executor, perception.process_batch, frames)`.
   This is the only await in the tick, and it waits on our own detector
   thread, never on a VLM, the network or the database.
3. For each SceneState: `scene_states.trigger.publish_nowait`,
   `scene_states.memory.publish_nowait`.
4. Trigger consumes `scene_states.trigger` in its own worker task (Phase 3,
   `infrastructure/orchestrator.py`), calling `trigger.on_scene_state(s)`, a plain
   synchronous call; at stream end `trigger.on_end_of_stream(t)` closes open episodes.
5. Each candidate: `candidates.memory.publish_nowait`,
   `candidates.router.publish_nowait`.

**Guarantees, and how each is enforced in code rather than by convention:**

| Guarantee | Mechanism | Test |
|---|---|---|
| Fast agents cannot await | `FastLoopAgent.__init_subclass__` raises on any `async def` | `test_agent_interfaces.py` (Phase 0) |
| Fast producers cannot block | `ChannelSpec` refuses `BLOCK` for a fast producer; `publish_nowait` is a plain method | `test_event_bus_spec.py` (Phase 0) |
| Detector thread is never shared | dedicated `ThreadPoolExecutor(max_workers=1)` owned by the fast loop | Phase 2 |
| Fast agents don't import VLM code | AST import check on `agents/perception.py`, `agents/trigger.py` | Phase 2 |
| Throughput unaffected by a stalled VLM | integration test: Reasoner backend that never returns; fast-loop frames/s must match the no-VLM baseline within measured noise | Phase 4 |

**Slow loop** = Router, Reasoner, Verifier, Memory, correlation, chatbot.
It is allowed to await. Every queue between slow-loop stages is bounded:
slow→slow channels use `BLOCK`, which slows only slow stages. The single
exception is Router→Reasoner, which uses `DROP_LOWEST_PRIORITY` (Phase 4,
D-040; it was `DROP_NEWEST` in Phase 3). It serves the most urgent request
first, the oldest among equals. A request less urgent than everything queued
is refused, and the Router records a SKIP with `reason_code=reasoner_saturated`.
A queued request pushed out by a more urgent one is recorded as a SKIP with
`reason_code=evicted_lowest_priority`. Either way the Router knows at once and
stale work does not pile up. `candidates.router` behaves the same way, and its
evictions are recorded the same way.

**What crossing the boundary means.** A candidate is recorded in Memory
(`candidates.memory`) regardless of what happens to it on the router path.
If the slow loop is saturated, events are still recorded, with track-based
evidence and no VLM interpretation. They are never lost silently: drops are
counted per channel and surfaced in AgentStatus.

## 4. Event bus channels

`infrastructure/event_bus.py:CHANNELS` is the source of truth. This table
is checked against it by `tests/unit/test_event_bus_spec.py`.

| Channel | Type | Producer (loop) | Consumer | Capacity | Policy |
|---|---|---|---|---|---|
| `frames` | DecodedFrame (per camera) | video_manager (fast) | perception | 1 | latest_only |
| `scene_states.trigger` | SceneState | perception (fast) | trigger | 32 | drop_oldest |
| `scene_states.memory` | SceneState | perception (fast) | memory | 1024 | drop_oldest |
| `candidates.router` | EventCandidate | trigger (fast) | router | 64 | drop_lowest_priority |
| `candidates.memory` | EventCandidate | trigger (fast) | memory | 512 | drop_oldest |
| `routing_decisions` | RoutingDecision | router (slow) | memory | 256 | block |
| `reasoning_requests` | ReasoningRequest | router (slow) | reasoner | 8 | drop_lowest_priority |
| `reasoning_results` | ReasoningResult | reasoner (slow) | verifier, memory | 64 | block |
| `verification_results` | VerificationResult | verifier (slow) | memory | 64 | block |
| `incidents` | IncidentRecord | correlation (slow) | memory | 64 | block |
| `agent_status` | AgentStatus | all agents (fast) | dashboard | 64 | drop_oldest |

**Policies.**
- `latest_only`: a new frame overwrites an unconsumed one. In realtime mode
  this is the frame-drop policy. Perception always works on the newest
  frame and never builds a backlog. Overwrites are counted per camera
  (`frames_dropped_stale`).
- `drop_oldest`: keep the newest. Used where recency matters more than completeness.
- `drop_lowest_priority`: candidates carry `priority` 0–9. On overflow the
  least urgent queued candidate is evicted, or the new one if it is the least urgent.
- `drop_newest`: refuse the new item; `publish_nowait` returns False to the producer.
- `block`: producer awaits space. Slow→slow only.

**Sampling.** The working set is pre-sampled to 10 fps by ffmpeg (§5), so
there is no runtime sampling. If Perception cannot sustain 10 fps × 4 in
realtime mode, `latest_only` lowers the effective rate automatically, and
the rate actually achieved is measured and reported.

**Staleness.** The Router drops candidates older than
`VS_ROUTER_MAX_CANDIDATE_AGE_S` in scene time (SKIP, `reason_code=stale`).
The Reasoner discards requests past `deadline_unix` in wall time.

## 5. Video ingestion and the shared clock

Source facts (ffprobe, 2026-11-19): 4 × H.264, 1920x1080, 30/1 fps, 1800
frames, 60.000 s. The cameras are synchronised by construction.

**Working set.** `data/scripts/prepare_working_set.py` (Phase 1) runs ffmpeg
once per camera: `-t 60 -vf fps=10,scale=1280:720 -g 10`, writing to
`<data_root>/proc/wh026_first60s/Camera_000N.mp4`. Pre-transcoding avoids
decoding 30 fps at runtime only to discard two thirds of it. `-g 10`
places a keyframe every second, so random access for evidence is cheap. The
script verifies frame counts (expect 600 per camera) and records ffprobe
output next to the files.

**Clock.** One `PlaybackClock` with `t0_unix` from the clip-set file:

    timestamp_unix(camera, frame_index) = t0_unix + frame_index / fps

This is the only frame-to-time conversion (`PlaybackClock.to_scene_unix`).
Because every camera uses it, frame *i* of every camera has an identical
timestamp, which is what makes cross-camera reasoning and scoring well-defined.

- `stepped` (default, evaluation): the clock advances when Perception has
  finished frame *i* on all cameras. Nothing is dropped and runs are deterministic.
- `realtime`: the clock follows wall time × speed. Readers release frames
  on schedule, and `latest_only` drops whatever Perception cannot keep up with.

**Interfaces.** `VideoSource` (one camera; `OpenCVVideoSource` implemented),
`VideoManager` (one asyncio task per camera + the batcher),
`PlaybackClock` (`SteppedClock`, `RealtimeClock`), `CameraRegistry`
(`infrastructure/camera_manager.py`: calibration → id, world position,
heading, pitch, fps, frame size, image→ground projection),
`AnnotationSource` (scene config vs labels), `EvidenceStore` (refs → pixels).
Adding MEVA or a live camera means a new `VideoSource` / `AnnotationSource`,
with no agent changes.

Phase 1 change: the Phase 0 `CameraManager` ABC (readers + clock) was
split. Per the Phase 1 brief, `camera_manager.py` now holds calibration,
and reading/pacing moved to `VideoManager`.

**Calibration.** `calibration.json` intrinsics and homographies are at
1920x1080. Ground projection must rescale working-resolution boxes by
1920/1280 = 1.5 first. Per-camera `coordinates` are all (0,0) and
`direction` is empty, so `world_xy`/`heading_deg` are derived from the
extrinsics (camera centre C = −Rᵀt). `vggt_reprojection_error.txt`
indicates the calibration was estimated by VGGT (p99 reprojection error
0.176 units), so world geometry is approximate.

## 6. Evidence (rule 4)

For prerecorded sources an `EvidenceRef(kind=frame)` is (video uri, frame
index, time). Perception creates one per frame at zero cost; the fast
loop never encodes JPEGs. The slow loop materialises pixels with
`EvidenceStore.load_jpegs` when a VLM needs them, and `persist` writes a
still under `evidence_dir` when an event is stored, for the dashboard and chat.
A candidate cannot be constructed without at least one ref (Pydantic), and
the database forbids removing an event's last evidence link (trigger).

## 7. Compute budget on this machine

Ryzen 7 7735U (8C/16T), 13.7 GB RAM, Radeon 680M iGPU (no CUDA), torch 2.15.0+cpu.

- **Hardware characterization (measured result, not a shortfall).** The
  architecture is realtime-capable: realtime mode plays at 1x and keeps all
  cameras synchronised by dropping the frames it cannot process. On this
  machine, CPU-only (YOLO11n, imgsz 640, 8 torch threads, four 10 fps streams
  batched), throughput depends on what else the machine is doing:
  **7.2-7.3 fps per camera** with the CPU at 5-24% background load before the run
  (2026-11-20: stepped 7.2, realtime 7.3 with 186 of 600 frames per camera dropped;
  detector batch p50 135-137 ms), against **3.8-4.7 fps per camera** in the Phase 1
  runs (2026-11-19, background load not recorded; detector batch p50 203-255 ms).
  These are readings of a laptop under different loads, not one benchmark (D-031). On the same model and input, the iGPU
  (Radeon 680M, ONNX Runtime + DirectML) runs raw inference **about 3.4x
  faster** than ONNX Runtime on the CPU (73.3 vs 21.3 img/s, D-023). 73.3
  img/s clears the 40 img/s that four cameras at 10 fps need. That figure is
  inference only: a DirectML pipeline with decode and tracking has not been
  built or measured (D-023 is open). Full tables in PROGRESS.md.
- Evaluation does not depend on throughput. Scoring runs in stepped mode at a
  5 fps sampling rate (D-031), where slower-than-realtime processing only
  lengthens wall time.
- Ollama runs on the same CPU. A local VLM call competes with YOLO for
  cores. Measured 2026-11-20 (uncontrolled, D-041): moondream:1.8b resident in
  `llama-server.exe` at 2.9-3.3 GB; one 512 px frame per call, warm p50 about
  6.4-8.1 s (0.12-0.16 calls/s), against 0.63 calls/s that triage leaves. Mitigation: cap threads on both sides (`VS_DETECTOR_TORCH_THREADS`,
  `VS_VLM_LOCAL_NUM_THREAD`), allow only one local VLM call in flight, and
  measure fast-loop throughput with and without VLM load.

## 8. Routing (Phase 4, `agents/router_agent.py`, D-040)

Arrival outruns a real VLM (D-038 correction; measured below), so the Router's
first job is triage: which candidates earn a VLM call at all. Every candidate is
recorded and scored regardless (D-013). Deterministic given (candidate, context,
the Router's record of earlier calls). The first rule that fires decides:

1. Older than `VS_ROUTER_MAX_CANDIDATE_AGE_S` (30 s) → SKIP `stale`.
2. `trigger_confidence` (the track's mean detection confidence) below G
   (`VS_ROUTER_MIN_TRIGGER_CONFIDENCE`, 0.40) → SKIP `low_track_quality`.
   Class-agnostic; the Trigger is unchanged.
3. A call already made for one of the same tracks within W
   (`VS_ROUTER_COALESCE_WINDOW_S`, 10 s) at equal or higher urgency → SKIP
   `coalesced`. A more urgent candidate is never coalesced by a less urgent one.
4. Two or more tracks or cameras, cloud usable → CLOUD `multi_object`.
5. Local down: cloud usable → CLOUD `local_unavailable`, else SKIP `no_backend`.
6. The last measured local latency would push the result past the max age, cloud
   usable → CLOUD `local_too_slow`.
7. Otherwise → LOCAL `local_default`.

"Cloud usable" = reachable, and within the per-run call cap (20) and cost cap.
Priority (per Trigger rule in `triggers.yaml`: zone 1, stationary 3,
appearance/disappearance 5) is enforced by the channels: most urgent served first,
least urgent evicted, every refusal or eviction recorded as a SKIP.

Fallback: the Reasoner retries a failed cloud call once; `on_backend_failure` then
routes to LOCAL (`cloud_failed_fallback_local`, `fallback_from=cloud`); a failed
local call ends in SKIP `reasoning_unavailable` (status FAILED). An expired request
ends in SKIP `stale`. Cloud availability comes from the Reasoner's health probes
and last call outcome; the local path never depends on the cloud (rule 7).
Escalation of an uncertain local result to the cloud exists but is off until
`VS_ROUTER_ESCALATE_MAX_PRIORITY` is set.

Every request is logged (`Pipeline.routing_log`): backend, reason, priority,
request wall time, frames, then outcome, latency, tokens, cost (None = not
measured). MORE_EVIDENCE is not used yet.

## 9. Verification and chat

- The Verifier compares each `Claim` with `TrackFacts` from Memory, using
  label presence, counts, track ids, timestamps within the window, and
  evidence existence. Reasoning is never edited: models are frozen, the
  SQLite row has an UPDATE-abort trigger, and verification references the
  reasoning by id.
- The chatbot runs a fixed pipeline (`services/chatbot_service.py`):
  retrieve → if empty, `NO_RECORDS` with no model call → else compose with
  citations → verify citations ⊆ retrieved, otherwise fall back to a
  template. `ChatResponse` rejects out-of-set citations at construction.

## 10. Coverage claim

The Trigger combines generic visual-change detection, track-based rules
and periodic VLM keyframe inspection. The Reasoner interprets only the
evidence it is given. This gives broad coverage, but detection of every
event is not guaranteed. In particular, a COCO-trained detector does not
know warehouse-specific classes (pallets, forklifts, carts); objects
outside its vocabulary are reachable only through the visual-change rule
and periodic inspection.
