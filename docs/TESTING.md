# Testing and scoring

## 1. Test layout

| Directory | Contents | Needs |
|---|---|---|
| `tests/unit/` | schemas, config, interfaces, per-agent logic with fakes | nothing external |
| `tests/integration/` | bus + agents together, fast/slow isolation, fallback | working set; Ollama for `needs_ollama` |
| `tests/evaluation/` | scorer unit tests; end-to-end scoring against `wh026.json` | working set + labels |

Run all tests: `.venv\Scripts\python -m pytest`. Markers: `needs_data`, `needs_ollama`, `needs_cloud`.
A marked test that cannot run is **skipped with its reason printed** (`-ra`), never silently passed.

## 2. Ground truth

`data/annotations/wh026.json`, format `data/annotations/schema.json`
(see EVENT_SCHEMA.md). Twelve hand-labelled events and one incident:

| Type | Observations | Distinct subjects | Exhaustive? |
|---|---|---|---|
| `object_appearance` | 2 (Camera_0002, Camera_0003) | 1 (worker_A) | no |
| `object_disappearance` | 2 (Camera_0000, Camera_0001) | 1 (worker_A) | no |
| `zone_entry` | 3 (all in zone `aisle_lane`, Camera_0003) | 3 (person_B, person_C, worker_A) | **yes** |
| `stationary_object` | 5 | 2 (person_C x4, one per camera over overlapping windows; person_D x1) | no |
| `cross_camera_movement` | 0 (member unused in this clip set) | n/a | n/a |
| incident | 1 (`inc_worker_handoff`: the four worker_A observations, `same_object`, tentative) | 1 | no |

**Observations are not independent tests.** The count of independent cases is
the number of distinct subjects (distinct `object_ids`), not the number of
labelled events: the same person seen by four cameras is one subject and four
observations. Report every type as observations **across** distinct subjects
(`k / n observations, j / m subjects`; a subject counts as recalled when at
least one of its observations matched), so `5` stationary events is never read
as five independent tests.

**For this clip set, every event has exactly one `camera_id`.** The Trigger is
per-camera and sees one camera's tracks, so it can never emit a multi-camera
event. Only the correlation service makes cross-camera claims, as incident
links between per-camera events. The cross-camera hand-off is therefore labelled
as four per-camera observations plus one incident, and `cross_camera_movement`
(which requires two or more cameras) is left in the enum, unused.

Times in the label file are seconds after `t0_unix`. Predictions are
converted with `t_rel = t_unix − t0_unix`. Label times are scene time: the
sampled frame index plus 0.4 s.

Track ids differ across cameras for the same person (the tracker is per
camera). Labels use annotator names (`worker_A`, `person_B`, `person_C`,
`person_D`). `worker_A` appears in four observation events and one
`zone_entry`; this is intentional.

**Time units and boundary error.** Event times are in seconds, so the labels
survive the 5 fps re-transcode (`data/proc/wh026_60s_5fps`, D-031) with no edit to any
event time. `cameras[].video` and `cameras[].fps` do change on a re-transcode; all four were
updated together when the key moved to the 5 fps set (D-031).
`FileAnnotationSource` enforces this: on load it opens every `cameras[].video` and
raises `AnnotationVideoMismatch` if `cameras[].fps` differs from the file's real fps
(or the file is missing), so a forgotten update cannot become wrong frame indices.
Labelling at 1 Hz gives about ±0.5 s boundary error. On the shortest (2 s) labels the worst-case
tIoU from label error alone is 0.5, before any detector timing error, so it
stays above the 0.3 threshold with margin.
Re-labelling at 5 Hz would be required if the threshold is ever tightened past 0.5.

**Truncated events.** An event the clip boundary cuts has `truncated: true`: it
starts before the clip or ends after it, so its true duration is unknown. Four
stationary events carry the flag: `ev_stationary_cam3_person_D` ends at the video
end (60.0 s) because the video ends, not because he leaves; the three `person_C`
events in Cameras 0000, 0001 and 0003 are already standing at the first sampled
frame, so their label start is a lower bound. Truncated events are still scored for
hits and delay (for a start-truncated event the delay is measured from that lower
bound). They are **excluded from any duration-accuracy metric**; none is reported today.

### Scope of the ground truth and which metrics are valid

Recall is valid on a non-exhaustive answer key because every labelled event is
a real event; precision is not, because an unmatched prediction may be a real
event that nobody labelled.

- **`zone_entry` in `aisle_lane`: exhaustive** over the 60 s window. Every person
  entry is labelled, so report **precision and recall**, and an unmatched
  prediction there is a true false positive. The polygon must not be shrunk to
  change the count.
- **`object_appearance`, `object_disappearance`, `stationary_object`:
  non-exhaustive.** Report **recall only**. Count unmatched predictions and call
  them **"detections not in the answer key"**, never false positives. Known
  unlabelled instances: `Camera_0003:69` appearing at about 48 s, people
  appearing at the far end of Camera_0002 from about 46 s, and other people who
  walk out of view (for example the grey-shirt man leaving Camera_0003 at about 13 s,
  and person_C leaving Cameras 0000 and 0001 at about 27 s).
- **Correlation (incidents): evaluation scope is person.** The answer key's only incident is worker_A, so
  incident recall measures person hand-offs only. The correlation rule itself is class agreement, not
  person-only (D-037); class-agreeing incidents of other classes are counted as not in the answer key.
- The stationary set is larger (5 observations) so that stationary recall means
  something, but those are only 2 subjects, and it is not exhaustive: other people
  stand still too (see D-029). The shortest stationary label is 9.6 s, which caps
  the dwell threshold a detection that reports from threshold-elapsed can use (D-032).

## 3. Scoring rule (fixed in Phase 0; changing it is a DECISIONS.md entry)

**Scored predictions.** The Trigger's saved output (D-034): every EventCandidate in
`candidates.jsonl`, and the correlation service's IncidentRecords in `incidents.jsonl`.
By D-013 this is the same set as the persisted EventRecords. Scoring uses each
candidate's `[t_start_unix, t_end_unix]`, `event_type` and `camera_ids`
(`evaluation/scoring.py`, `main.py score --pred <dir>`).
`periodic_keyframe` predictions are excluded: they are scheduled looks,
not claims that something happened.

**Hit.** A prediction *p* can match a labelled event *g* when all three hold:
1. `p.event_type == g.type`
2. `set(p.camera_ids) ∩ set(g.camera_ids) ≠ ∅`
3. `tIoU(p, g) ≥ 0.3`, where
   `tIoU = max(0, min(p.end, g.end) − max(p.start, g.start)) / (max(p.end, g.end) − min(p.start, g.start))`

**One-to-one matching.** Each labelled event matches at most once, and each
prediction matches at most once. Among all eligible (p, g) pairs, sort by
tIoU descending, then |delay| ascending, then (g.event_id, p.event_id)
ascending for determinism. Accept pairs greedily, skipping any pair whose
p or g is already matched. Further predictions eligible only for an
already-matched label are counted as unmatched predictions.

**Degenerate intervals.** If a prediction has `t_end == t_start` (a
single-frame event), its interval is widened to one frame period
`[t_start, t_start + 1/fps]` before computing tIoU. If the denominator is 0,
tIoU = 0. Labels must have `t_end > t_start` (enforced by the schema models).

**Detection delay.** For each matched pair: `delay = p.t_start − g.t_start`
(seconds; negative means the prediction starts before the label). Reported
as median and p99 over **matched events only**, using
`numpy.percentile(..., method="linear")`, always alongside *n*. With n ≤ 5,
p99 is effectively the maximum. If n = 0, both are reported as **not measured**.

**Stationary delay is defined differently and carries no performance signal.** A
stationary candidate is emitted when the dwell ends and spans the whole episode, with
`t_start` backdated to when motion stopped (D-032). Its delay is `alert − g.t_start`,
where the alert time is `supporting_values.alert_unix`. Under this model
`alert − stop = T` plus sampling granularity, so the figure measures the configured
threshold and the labelling offset, not how well the system performs. It is reported
(alongside the start offset `p.t_start − g.t_start`, which does measure the backdating)
and is **never pooled** into a delay figure with other types: it has a structural floor of T.

**Incident matching.** A predicted incident matches a labelled incident when
all three hold:
1. they share at least two distinct `camera_id`s across their linked events;
2. for **every** shared camera, the predicted and labelled observation windows on
   that camera have tIoU ≥ 0.3 (if a predicted incident links several events on
   one camera, the best-overlapping one is used);
3. their `same_object` values agree.

Condition 2 is strict on purpose: all shared cameras must match, not just two of
them. An over-linking correlation service produces incidents spanning many
cameras, and "at least two cameras match" would pass it every time.

Each labelled incident matches at most once. Report **incident recall `k / 1`**
and, separately, the count of predicted incidents that match nothing, as
"detections not in the answer key" (not errors).

**Incident per-camera breakdown (always reported with the pass/fail result).** With
one labelled incident this breakdown is the useful output. For each camera of the
labelled incident, list the labelled event id, the predicted event id used (the
best-overlapping one) or `not linked`, the tIoU, and pass/fail. Every shared
camera that fails condition 2 is shown with its tIoU. A labelled camera the
prediction does not link is shown as `not linked` and does not by itself fail the
match.

**Rule-6 check (always reported, separately).** A predicted incident whose
`identity_status` is not `tentative` is a rule-6 violation, reported as a
**failure** whether or not its linkage was correct. (`validated` is the only
other status; it needs a `validation_ref` to ground truth with global ids, which
this scene does not have.)

**What is reported.** Always per event type, as counts, never percentages and
never one aggregate.

| Figure | Form | Note |
|---|---|---|
| Hits / recall | per type, observations across distinct subjects: appearance `k/2` over 1 subject, disappearance `k/2` over 1, zone entry `k/3` over 3, stationary `k/5` over 2 | valid for every type; subjects, not observations, are the independent cases |
| Misses | per type, `(n − k) / n` | which labelled event ids were missed |
| Precision | **`zone_entry` only**, `matched / predicted` in `aisle_lane` | the only exhaustive set; unmatched zone-entry predictions there are false positives |
| Detections not in the answer key | integer count per type, for appearance, disappearance and stationary | **not** false positives: the key is non-exhaustive there |
| Incident | recall `k / 1`; unmatched predicted incidents as a count; per-camera breakdown | rule above |
| Rule-6 violations | integer count, reported as a failure if > 0 | independent of linkage correctness |
| Detection delay | median, p99, n, per type; never pooled | scene time, matched only; n is 2–5 per type, so p99 is effectively the maximum. Stationary: `alert − g.t_start`, about T plus the start offset, no performance signal |
| Duration accuracy | **not reported** | if added, it excludes `truncated` events |
| F1 | **not reported** | 12 events cannot support it |
| Tracking accuracy (MOTA, IDF1, HOTA) | **unmeasured** | no ground-truth tracks for this scene |
| Identity accuracy across cameras | **unmeasured** | no globally consistent ids; correlation is scored only at incident level, with identity tentative |

Detection delay (scene time) is distinct from time-to-alert, which is wall
time from frame ingest to candidate emission. The latter is a latency
figure, measured separately and reported per playback mode.

**Known property of the rule.** With short labels, tIoU ≥ 0.3 is strict.
A 2 s label matched by a 7 s prediction that fully contains it scores
2/7 ≈ 0.29, a miss. This is accepted, not adjusted. It penalises
imprecise intervals, which is the intended behaviour.

## 4. Latency and metrics provenance (rule 8)

Every reported figure is computed from the `metrics` table of a named run
(`runs.run_id`). Each figure records `n_samples`, playback mode and
config. A metric with no row is displayed as "not measured". There are no
defaults, placeholders or zeros. Every duration is a difference of
`time.perf_counter()` stamps: `emitted_at_perf` on every message and the `*_perf`
stamps on decoded frames, never the wall-clock `*_unix` fields (D-039). Backend
latency is the backend-measured `latency_ms`. Benchmarks discard warm-up iterations, and
the docs state how many were discarded.

### Perception performance definitions (Phase 1, `infrastructure/fast_loop.py`)

| Figure | Definition |
|---|---|
| decode FPS | frames decoded / time inside `read_next`, per camera |
| inference FPS | measured batches / summed detector wall time (each batch holds one frame of every camera) |
| end-to-end FPS | SceneStates emitted per camera / wall time of the measured window |
| e2e latency | `SceneState.emitted_at_perf − frame.available_perf` (available = decode done in stepped mode, clock release in realtime mode) |
| proc latency | `SceneState.emitted_at_perf −` `perf_counter()` when the batch was handed to Perception |
| perception held-up time (Phase 3) | after Perception's own work finishes: event-loop resume lag plus publishing its SceneStates; must stay under one frame interval |
| per-hop latency (Phase 3) | difference of consecutive hops' `emitted_at_perf` (or `perf_counter()` at a Memory write) for one event, `infrastructure/orchestrator.py:Tracer` |

The first `--warmup` batches (default 3) are excluded, after a detector
warm-up on blank frames. Measurement runs have annotation off. Every run
writes a JSON report with its config.

### 4a. Controlled measurement condition (2026-11-20)

Throughput moved 1.8x between two runs of identical code (4.7 → 7.2 fps per
camera, D-031) because the machine was doing different things. An uncontrolled
figure is therefore not comparable with any other figure. **Every latency or
throughput figure destined for the report comes from a controlled run:**

1. **Browser and IDE closed.** Checked, not assumed: the run records which of
   the listed browser and IDE processes were running
   (`infrastructure/machine_condition.py:BROWSERS`, `IDES`). Any match makes the
   run UNCONTROLLED. This includes VS Code, so a run launched from the IDE
   terminal, or by the coding assistant inside it, is never controlled. Launch
   controlled runs from a standalone terminal.
2. **CPU load recorded before the run.** `sample_before_run` measures CPU load
   over 2 s before the run starts, and records free RAM and the power source
   (mains or battery).
3. **Mode stated:** stepped or realtime, and stepped replay of recorded
   SceneStates is stated as such.
4. **The Ollama server is part of the system under test, not contamination**
   (amended 2026-11-20). In a real run YOLO and the local VLM share the CPU, so
   figures for the report come from `main.py live --slow vlm`: live video at 1x,
   live YOLO, Trigger and the real slow loop together. `main.py live --slow stub`
   is the same run without the VLM, the baseline for contention. Only the
   browser and the IDE invalidate a run. Our own tests and benchmarks still do
   not run alongside a measurement.
5. **Replay figures are not demo figures.** `pipeline --vlm` replays recorded
   detections, so YOLO does not run; its VLM latency is a no-contention figure
   and is labelled as such.

`main.py perceive` and `main.py pipeline` print the condition line and write it
into the report JSON (`condition`, `suspend`). An uncontrolled figure may still
be quoted as a reading, labelled "uncontrolled" with what was running. It is
never put beside a controlled figure as if the two were comparable. All figures
before 2026-11-20, including the D-031 re-measurement, are uncontrolled
readings.

### 4b. Suspend hazard

`time.perf_counter()` keeps counting through a system suspend (sleep or lid
close). A run that spans one produces impossible latencies and a measurement
window inflated by the suspended time. Run `perception_stepped_cpu_20261120-011026`
is the recorded case: its window was 31,197 s and one e2e latency was 243 s
(D-031). It was discarded. The likely next victim is a long Phase 7 demo run on
battery.

- Before a measured or demo run: on mains power, sleep and lid-close actions set
  to "do nothing" for the duration.
- Detection: `SuspendWatch` compares `perf_counter` with Windows'
  `QueryUnbiasedInterruptTime`, which stops while suspended. Over the run their
  difference is the time suspended. More than `SUSPEND_TOLERANCE_S` (0.5 s) marks
  the run **INVALID** in its report, and none of its figures are used. Where the
  check cannot run, it reports "not measured", never 0.

## 5c. Phase 4 test inventory (no test makes a network call or a paid API call)

| File | Proves |
|---|---|
| `test_vlm_service.py` | mock latency and failure modes; Ollama payload (base64 images, json/text mode, thread cap) and error mapping, its error reason kept; health needs the model pulled; Gemini key only in the header, never in URL, body, errors or repr; usage and cost (None without prices); cloud built only with provider, model and key |
| `test_router.py` | keyframes: at most N, distinct, time-ordered, include the Trigger's evidence, span the window, never a clip; the decision table (stale, gate on trigger_confidence, priority-aware coalescing, a refused call does not coalesce, multi_object, local_unavailable, no_backend under cap/budget exhaustion, local_too_slow from measured latency); fallback chain; escalation off unless configured; local capped to the first evidence frame |
| `test_reasoner.py` | JSON → separate observation and inference claims, confidence; unstructured text kept as description; confident without observations downgraded; cloud retried once then error code; local not retried; expired request and missing evidence make no call; text mode sends the question only; empty answer = bad_response; health probe |
| `test_event_bus.py` (changed) | a priority channel serves the most urgent first, FIFO among equals, reports evictions |
| `test_sqlite_schema.py` (new test) | ReasoningResult fields and the reasoning_results columns agree |
| `integration/test_routing_flow.py` (`needs_data`) | recorded run, real Trigger and video evidence, mock model: cloud down for the full 60 s → completes, all 91 recorded, none half-done, cloud never chosen, every zone entry above the gate verified, gate and coalescing fired; cloud failing mid-call → each sent request retried once then local fallback, cap held; a local model that never answers → perception never held up, events end FAILED (`reasoning_unavailable` or `stale`) |
| `integration/test_evidence_store.py` (`needs_data`) | batched keyframe reads return the same frames as individual seeks; downscale; range check |

## 5b. Phase 3 test inventory

| File | Proves |
|---|---|
| `test_machine_condition.py` | browser/IDE processes make a run uncontrolled and others do not; the condition records real CPU, RAM and mode; a suspend is detected from perf_counter running ahead of unbiased interrupt time and marks the run invalid; an unmeasurable check is None, not 0 |
| `test_event_bus.py` | each overflow policy past capacity: never grows, every drop counted with its reason; drop_oldest keeps the newest, latest_only overwrites, drop_newest refuses and tells the producer, drop_lowest_priority evicts the least urgent or refuses the new item; BLOCK holds the producer and refuses publish_nowait; join() after evictions; type check, fan-out queues, per-camera queues, bounded log |
| `test_stub_agents.py` | the four stubs implement the real interfaces and return valid messages; router SKIP on saturation; short-term memory bounded; out-of-order verification tolerated; tracer ordering, per-hop latency and bound; a raising handler degrades its agent, publishes status, and the worker carries on |
| `integration/test_event_flow.py` (`needs_data`) | recorded wh026 SceneStates through all six agents: person_B's zone entry reaches the Verifier with a 7-hop trace; every bus message re-validates; perception never held up past one frame interval; status queryable for all six while running; every candidate recorded; no queue past capacity. A 0.3 s reasoner overflows the request queue and every refusal becomes a recorded SKIP. A raising Verifier degrades alone |

## 5a. Phase 2 test inventory

| File | Proves |
|---|---|
| `test_scenestate_store.py` | recorded SceneStates round-trip; replaying the tracker over recorded detections reproduces the live tracks exactly; a different tracker config changes only tracking |
| `test_scoring.py` | every TESTING.md rule: tIoU, camera intersection, single-frame widening, one-to-one greedy matching and tie-breaks, observations across subjects, precision only where exhaustive, stationary alert delay and start offset, no pooled figure, the strict incident rule with per-camera breakdown, rule-6 failure |
| `test_trigger_agent.py` | each rule on synthetic tracks: appearance windows, pre-existing tracks and flicker, disappearance after the tracker buffer, zone entry and exit with confirmation, stationary backdating within eps / speed, the start-truncated fallback (`start_observed = 0`), closing at stream end, `class_filter`, one camera per candidate |
| `test_correlation.py` | links need different cameras, class agreement (a truck never links to a person; trucks do link to trucks), timing within [-2 s, +5 s], plausible ground distance, projectable points; the wh026 hand-off shape forms one incident; identity always tentative |
| `test_detector_tracker.py` (additions) | without class awareness a box revives a person's track; with `class_aware` it cannot; ids are never reissued when another tracker is constructed |

## 5. Phase 1 test inventory (synthetic sequences; no real video needed)

| File | Proves |
|---|---|
| `test_transcode.py` | ffmpeg command; output size, rate and decoded frame count; originals byte-identical; idempotent; working frame n = source frame 3n |
| `test_camera_manager.py` | parsing; position, heading and pitch from a known pose; image→ground with resolution rescale; malformed input; real calibration sanity (when present) |
| `test_video_manager.py` | stepped: cameras advance together, timestamps t0+n/fps, pixels match n, no drops; realtime: drops counted and still synchronised; truncation, fps mismatch, reader failure; OpenCV source sequential + random access |
| `test_clock_and_metrics.py` | clocks; statistics are None (not 0) without samples |
| `test_detector_tracker.py` | box clipping; missing weights; real YOLO on blank frames (when weights present); ByteTrack id stability, independent per-camera ids, frame gaps |
| `test_perception_agent.py` | SceneState fields; ids unique within a camera; fast-loop report measured / "not measured"; fast-loop modules import no VLM or network code |
| `test_annotator.py` | drawing; H.264 output with all frames; per-camera files; non-blocking offer |

## 6. Phase 0 test inventory

| File | Proves |
|---|---|
| `test_messages.py` | envelope on all 14 message types; malformed payloads rejected; rule 4 (evidence ≥ 1), rule 5 (chat citations ⊆ retrieved), rule 6 (validated needs ref), rule 8 (None ≠ 0) at schema level |
| `test_annotation_schema.py` | schema.json is valid JSON Schema 2020-12; it and the Pydantic models accept the fixture and reject the same malformed variants; cross-reference checks; labels and system share one identity vocabulary (`tentative` or `validated`, also in schema.sql); `truncated` flag |
| `test_annotation_loader.py` | `FileAnnotationSource` refuses `cameras[].fps` that differs from the video's real fps, or a missing video; path escape rejected; real wh026.json against the real working set (`needs_data`) |
| `test_wh026_labels.py` | wh026.json is valid and has the documented shape: per-type counts, one camera per event, three distinct zone-entry subjects, the incident, the `truncated` set, shortest stationary label 9.6 s |
| `test_event_bus_spec.py` | no fast-loop producer can have a blocking channel; queues bounded; ARCHITECTURE.md table matches code |
| `test_agent_interfaces.py` | six abstract agents; fast-loop agents cannot define `async` methods |
| `test_sqlite_schema.py` | schema applies idempotently; immutability of reasoning; last-evidence protection; identity and zone constraints |
| `test_config.py` | env-var config; API key absent from every rendering |
