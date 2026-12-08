# Progress

Read this first when resuming. Update at the end of every step.
Numbering: **Review Phase 2** is the presentation we are building toward; **build Phase N** refers to
`docs/PHASES.md`; the current plan is numbered **Steps 0-6** (Step 0 bootstrap, 1 build Phase 5, 2 build
Phase 6, 3 measurements, 4 Operations front end, 4b the React rebuild and clean-up, 5 visualizer (all ten chapters built), 6 demo readiness (built), 7 detector, floor-plane tracking and formal UI (built)).
Git: no commits, the owner commits.

## Review Phase 2, Step 7: YOLOE detector, floor-plane tracking, formal UI (2026-12-08). Status: built, tested, checked in the browser; nothing committed

Owner request: wrong class names (cartons as suitcases), better cross-camera following, a formal UI with another
colour theme and accurate spacing; "Technical functionality of the model is important". Machine: MacBook Air M4,
16 GB. Every run here was started by the coding assistant: **uncontrolled**. Scoring runs are **stepped**.
Decisions: D-065 (detector), D-066 (floor-plane tracker), D-067 (UI), D-068 (10 fps trial).

### What changed
- **Detector**: YOLOE-11s with the vocabulary person, stack of boxes, pallet, forklift, mobile robot, baked once
  into `data/weights/yoloe-11s-wh026.pt` (`data/scripts/bake_yoloe.py`, `config/detector_classes.yaml`). Default
  weights; `yolo11n.pt` stays selectable. The Verifier's labels come from each run's own weights.
- **Floor-plane tracker** `services/ground_tracker.py`: person tracks of all cameras joined on the floor into global
  ids `G1…`, identity tentative. Stored as the run artifact `ground_tracks` by precompute and replay; shown in the
  player (`G3 · person 18`), on the map (lines), and on events and incidents (G chips). `correlate --method ground`
  scores hand-offs read off one global track.
- **UI**: light and dark themes from semantic tokens, a toggle in the top bar (system default), page headers instead
  of "STAGE n" heroes, sentence case, a 4/8 spacing scale, 1440 px page width, tabular numerals, no arcade font,
  glow or scanlines. The status bar names the run's detector; the Scoreboard names the detector behind its score.
  `tests/unit/test_contrast.py` holds every text pair at 4.5:1 or better in both themes.

### Measured (Mac, uncontrolled, stepped; reports in `data/proc/reports/`)
| | YOLO11n (reference run) | YOLOE-11s |
|---|---|---|
| Batch of 4 p50 / p99, MPS | 29.9 / 39.7 ms | 71.7 / 82.7 ms |
| Batch of 4 p50 / p99, CPU | 71.4 / 80.8 ms | 195.2 / 205.7 ms |
| appearance found / labelled | 1 / 2 | 2 / 2 |
| disappearance | 2 / 2 | 2 / 2 |
| stationary_object | 5 / 5 | 5 / 5 (one likely wrong-person match, D-066) |
| zone_entry, precision | 3 / 3, 3 / 3 | 3 / 3, 3 / 3 |
| Hand-off, one-to-one, strict | 0 / 1 (1 of 4 cameras) | 1 / 1 (4 of 4), 15 incidents not in the key |
| Hand-off, floor-plane tracks | not run | 1 / 1 (4 of 4), 2 incidents not in the key |
| Person ids per camera, 5 fps | 5 / 4 / 8 / 4 | 7 / 4 / 12 / 7 |

CPU and MPS give identical YOLOE scores. Class counts and churn: EVALUATION section 1b. 10 fps made churn worse,
so 5 fps stays (D-068). Floor-plane tracks: 10 global from 28 local, 5 seen by more than one camera.

### Demo data
`main.py precompute --run data/proc/scenestates/stepped_cpu_20261208-120420`: `data/proc/demo/demo.db`, run
`pipeline_vlm_stepped_20261208-143404` (stepped, gemma3:4b, 9 answered calls), 110 events, 16 incidents
(one-to-one, tentative), 300 frames per camera. The YOLO11n demo databases are kept in
`data/proc/demo_yolo11n_20261208/`. `doctor`: 15 checks, 0 FAIL, 1 WARN (no cloud key).

### Tests
`.venv/bin/python -m pytest -ra`: **457 passed, 1 xfailed** (`data/proc/reports/pytest_20261208-143558.xml`). The
xfail is D-050 on the YOLO11n reference run, which the fixture and `needs_data` tests still use
(`VS_REFERENCE_RUN` unchanged). `npm --prefix web run typecheck` and `build` pass.

### Browser check (in-app browser, 1920×1080, light and dark)
Every route renders with no console error; only localhost requests (fonts vendored); player labels show the new
classes and G ids; the map draws the G lines; incident and event pages list their G ids; the Scoreboard shows 1/1
with `yoloe-11s-wh026.pt`. The pane was hidden for part of the check, which pauses GSAP, so some screenshots show
cards mid-fade.

### Live 1x with YOLOE (gemma3:4b, uncontrolled; EVALUATION section 2)
| Detector device | Batch p50 / p99 | Dropped of 1,200 | Local call p50 / p99 (n) | Failed | Report |
|---|---|---|---|---|---|
| mps | 134 / 531 ms | 188 (YOLO11n: 72) | 9.2 / 14.5 s (12) | 1 | `live_vlm_20261208-145011` |
| cpu | 312 / 933 ms | 528 (YOLO11n: 96) | 9.0 / 12.9 s (12) | 2 | `live_vlm_20261208-145229` |

Each failure is Ollama aborting gemma3:4b with "token repeat limit reached" (the model looping), not the detector.
Perception was held up at most 6.3 ms. On CPU, 132 of 300 frames per camera are dropped, so a live demo with YOLOE
should use MPS.

### Play replay on the new demo data (after commit 5b77a06)
`main.py demo` → Play replay: run `replay_recorded_realtime_20261208-150724` (realtime 1x, exit 0). 110 events, 16
incidents (13 with G ids), the same 10 floor-plane tracks as the stepped run, G ids on 1,519 overlay boxes. Recorded
answers: 8 of 9 used; 9 requests had no recorded answer (counted and skipped; the realtime routing differs from the
stepped recording, D-063). The Floor says "REALTIME REPLAY", "not a live feed", "No model is called" and names the
detector.

### Identity on labelled subjects (`main.py identity --pred <dir>`, `evaluation/identity.py`)
Reports `identity_stepped_cpu_20261208-120420_20261208-120600.json` and the MPS equivalent (identical): worker_A 5 of
5 matched events in one global id (G3); person_B 1 of 1 (G5); person_D 1 of 1 (G11); person_C 2 of 5 (G1, G5, G6).
G5 holds person_B and person_C (the scorer's identity-agnostic match, D-066). Evaluation only.

### Floor map layers
The site map has switches for ground points, floor-plane tracks (G) and incident links (all on by default; the map's
extent does not change when a layer is hidden). With 16 incident links the G tracks were hard to read; hiding the
links fixes that. Checked in the browser at 1920×1080. The web bundle (537 kB, 169 kB gzip) was left in one piece:
`vite.config.ts` sets the warning limit at 900 kB, and it is served from localhost.

### Does not work / not done
- Run live in the app was not pressed with YOLOE; `main.py live` was run instead (above).
- **Windows not run.** It needs the baked weights file copied (README); no platform code was added.
- Plan deviations: floor-plane tracks are a run artifact, not new tables; the Verifier does not map "box" to "stack
  of boxes"; the Reasoner prompt is unchanged (recorded answers are keyed on it); the bake's extra pip packages live
  in `data/weights/.bake_deps`.
- `perceive --annotate` overwrote the YOLO11n annotated clips in `data/proc/annotated/` (regenerable, not reports).
- The scorer does not check identity, so one stationary match is probably the wrong person (D-066).

## Review Phase 2, Step 6: demo readiness (2026-12-08). Status: built, tested, checked in the browser; nothing committed

Machine: MacBook Air M4, 16 GB. Every run in this step was started by the coding assistant: **uncontrolled**.
Demo data: `data/proc/demo/demo.db`, run `pipeline_vlm_stepped_20261208-003143` (stepped, gemma3:4b, 9 answered calls).

### Built
- **`main.py doctor [--mode replay|live] [--port 8501]`** (`infrastructure/doctor.py`): one PASS / WARN / FAIL line per
  check, exit 1 on any FAIL, an exception in a check is a FAIL line, never a trace. Checks: Python and imports, FFmpeg,
  raw videos (SHA-256 against the transcode manifest), working set (frame counts), clip-set fps, weights (SHA-256
  recorded in Phase 1; WARN in replay, FAIL in live), detector device, Ollama and the configured model (WARN in
  replay, FAIL in live), cloud key (present or absent only, never printed; WARN when absent), demo database (schema
  version, integrity, WAL, the manifest's run), demo bundle (source SceneStates and player frames), recorded answers,
  web app build (index, JS, fonts, GSAP bundled), port free, disk free (reported, no threshold). This Mac, replay
  mode: 14 PASS, 1 WARN (no cloud key).
- **`main.py demo [--port] [--db data/proc/demo/replay.db]`**: doctor (replay mode; stops on FAIL), a fresh session copy
  of `demo.db` (sqlite backup API, WAL), then the app with PLAY enabled.
- **`main.py replay [--db] [--recorded-from] [--run] [--speed 1] [--stepped]`**: the recorded SceneStates through the
  real six agents, model answers from `RecordedVLMBackend` (D-063); then the incidents step (shared with `precompute`,
  `_store_incidents`). Run id and report `replay_recorded_<mode>_*`, so the Scoreboard's `pipeline_vlm_*` readers
  never pick it up. The run artifact is written at the start (machine, condition, mode), so a running replay shows them.
- **PLAY / LIVE in the app** (`server/launcher.py`, `POST /api/play`): only when started by `main.py demo`; one
  subprocess at a time with a fixed argv; same-origin and JSON content type required. The top bar shows
  REALTIME REPLAY · RUNNING / STOPPED, or REALTIME 1× (live). Floor polls while a run is going and follows the newest
  frame; its hero sentence states how many recorded answers were used and how many requests had none.
- Screens say **"replayed wait (recorded answer, no model called)"** wherever a recorded answer's latency appears
  (event detail, chapter 6, Agents routing table); How-it-works model latency excludes `recorded:` models.
- **Docs**: `docs/EVALUATION.md` (every figure with its report; both machines; limitations), `docs/DEMO_SCRIPT.md`
  (6-minute click path and reviewer Q&A), README rewritten for macOS and Windows.

### Fixes found while checking
- A just-started run answered 409 "no observations yet" and the page showed GAME OVER: `scene_t0` now falls back to the
  run's configured `t0_unix` (test).
- Camera_0002 had no panel until its first event: cameras now come from the registry.
- Machine and condition read "not recorded" while running: the run artifact is written at the start (also in `live`).
- Doctor's port check failed after a restart (a browser socket in CLOSE_WAIT): `SO_REUSEADDR` except on Windows; a real
  listener still FAILs (test).
- The replay log was empty (buffered output): `PYTHONUNBUFFERED=1`.
- **A test I wrote this step was wrong** (`tests/integration/test_replay_flow.py`): it asserted that a stepped replay
  routes exactly as the recording did. It failed 2 of 6 times (`pytest_20261208-104831.xml` keeps the failure).
  Diagnosis: the Router reads the reasoner queue depth when each candidate arrives and the queue drains concurrently,
  so the depth was 7 in one run and 8 in the other and different events were refused, evicted or coalesced. The
  replay code behaved as designed. The test now checks what must always hold: no event gets another event's answer,
  and every unmatched prompt is a counted `reasoning_unavailable` skip (D-063 (f)). Passed 8 of 8 reruns.

### Measured (uncontrolled, Mac, realtime replay 1x, from the app's PLAY button)
`replay_recorded_realtime_20261208-104144.json` and `-104438.json`: 9 of 9 recorded answers replayed, 7 requests had no
recorded answer, 0 ambiguous keys, in each. Stepped replay into a scratch copy (report deleted with the scratch DB):
routing identical to the recording, 9 of 9, 0 missing; not guaranteed in general (above).

### Tests
`pytest_20261208-105101.xml`: **432 passed, 1 xfailed** (D-050). New: 5 recorded-backend tests
(`test_vlm_service.py`), the unrecorded-prompt test (`test_reasoner.py`), `tests/integration/test_replay_flow.py`,
`tests/unit/test_launcher.py` (6), `tests/unit/test_doctor.py` (6), `test_how.py::test_replayed_answers_are_not_model_latencies`,
`test_server_data.py::test_a_run_that_has_stored_nothing_yet_starts_at_its_configured_scene_start`.
`npm --prefix web run typecheck` clean; build done.

### Does not work / not done
- **LIVE was not started from the browser** (it would write a `live_vlm` report into the Scoreboard); its argv is tested.
- A realtime replay meets **7 requests the stepped recording never answered**; they are skipped and counted. A
  realtime recording (`main.py pipeline --vlm --realtime --db data/proc/demo/demo.db`) would cover more, but it writes
  a `pipeline_vlm_realtime` report that becomes the Scoreboard's triage finding: owner's call.
- **Windows not run** this step (no platform code added; `SO_REUSEADDR` is skipped on win32; paths via `pathlib`).
- No front-end unit tests. The HUD row can wrap with long run ids below 1700 px.
- **Controlled runs** (`data/scripts/controlled_runs.sh`) are still the owner's: every figure is uncontrolled.
- CLAUDE.md's command list does not yet name `doctor`, `demo` and `replay` (owner's file; README has them).

### Where Step 6 code meets older code
- `RecordedVLMBackend(kind, answers, *, speed=1.0, source="")` implements `VLMBackend` (`generate(VLMRequest) ->
  VLMResponse`, `health()`); `VLMReasoner` takes it in its backends dict unchanged.
- `VLMNotRecorded(VLMError)`, code `not_recorded`: the Reasoner's existing error path makes it a failed result; the
  backend stays available; the Router's existing rule turns it into a `reasoning_unavailable` skip.
- `prompt_key(system_prompt, user_prompt)` over `TriageRouter.build_request` + `reasoner_agent.user_prompt`;
  `recorded_answers(db_path, run_ids=None) -> list[RecordedAnswer]` rebuilds each recorded prompt that way.
- `main._pipeline(settings, args)` reads `args.recorded_from` and `args.speed`; `main._store_incidents(settings, db,
  run)` is shared by `precompute` and `replay`.
- `server.app.create_app(db_path=None, web_dist=None, launcher=None)`; `RunLauncher(db, *, log_path=None,
  argv_for=default_argv)`; `run_info` adds `live`, `recorded_answers`, `replay`; `/api/runs/{run}` adds `interrupted`.
- `infrastructure.doctor.run_checks(settings, *, live=False, port=8501, checks=None) -> list[Check]`.

### Next
Owner: commit; run `data/scripts/controlled_runs.sh` from a standalone terminal; decide on the realtime recording;
rehearse with `docs/DEMO_SCRIPT.md`.

## Review Phase 2, Step 5 (second part): the remaining chapters 3, 4, 6, 7, 8 and 9 (2026-12-08). Status: all ten chapters built and checked in the browser; Step 6 next

Machine: MacBook Air M4 (D-046). Same run and rules as the first part (D-061, D-062): the demo database
`pipeline_vlm_stepped_20261208-003143`, stepped replay, gemma3:4b, uncontrolled. Every figure on these screens is a
stored row, a stored report, or a value read from the code's own config.

### Built
- **API** (`server/data/how.py`, five more read-only routes in `server/app.py`):
  - `GET /api/runs/{run}/how/perception?camera=&frame=`: the raw YOLO detections and the SceneState of that frame, read
    from the source run's per-camera JSONL (line = frame); the detector settings from its `meta.json`; the timing from the
    perception report with the same stamp; the stored track observations; a filmstrip of ±2 s. Missing camera or a
    non-integer frame is a JSON 400.
  - `GET /api/runs/{run}/how/trigger`: `TriggerConfig.from_file(config/triggers.yaml)`, the zones of the clip set's
    scene, each track's life, and each zone track's path with the inside flag from the Trigger's own `point_in_polygon`.
  - `GET /api/runs/{run}/how/reasoning`: the Reasoner's system prompt (JSON or text mode, as the run's config chose), the
    per-type question, frame limits, and the verified events.
  - `GET /api/runs/{run}/how/memory`: row counts of the memory tables for the run.
  - `GET /api/runs/{run}/how/correlation`: `OneToOneConfig()` defaults and each incident's gap and ground distance, parsed
    from its stored rationale.
- **03 Perception** (`Perception.tsx`, `FrameBoxes.tsx`): pick a camera and a frame; three panels side by side: the frame,
  the detector's boxes with confidences, and the tracks the tracker kept. Below: a filmstrip, the SceneState verbatim,
  the detector card (yolo11n.pt, imgsz 640, conf 0.25, cpu, `bytetrack_wh026.yaml`) and the measured timing.
- **04 Trigger** (`Trigger.tsx`): the four rules as cards with their settings from the YAML; per camera, every track's
  life as a lane with the candidates marked where their rule fired; for a camera with a zone, the zone polygon over the
  frame with the track's foot point per frame (cyan inside, grey outside). Camera_0003: 55 frames outside, then 16
  inside, zone entry at 9.8 s.
- **06 Reasoner and Verifier** (`Reason.tsx`): pick a verified event; the frames sent, the system prompt and question
  from the code, the model's raw reply verbatim, then each claim with its verdict and basis. The Verifier checks camera,
  time, track, label and count against stored rows; anything inferred is capped at uncertain (D-055).
- **07 Memory and Chat** (`Memory.tsx`): two suggested questions built from the run's cameras (one present, one absent),
  a free composer, and the answer pipeline: parsed intent, SQL, rows, answer, evidence. "What happened on camera 7?"
  gives NO RECORDS with no model call. Row counts per memory table are drawn on a log scale; empty tables are listed in
  text, not drawn as zero bars.
- **08 Across cameras** (`Across.tsx`): the site map, "how a link is made" with the values from `OneToOneConfig`
  (window 2 s, group 3 units, walk 0.5-2.5 units/s, slack 3, nominal 1.4), the transit window (gap against ground distance,
  the plausible band drawn from the config, one dot per stored incident, 7 here) and the selected link's rationale with a
  TENTATIVE chip. No appearance re-identification claim.
- **09 Edge vs cloud** (`Edge.tsx`, reusing the Scoreboard's `DroppedBars`, `latestPerConfig`, `cfgLabel`, `WINDOWS`):
  dropped frames per configuration and device from the newest live report of each, a per-configuration table (detector
  p50, model call p50), the vlm-bench warm medians, cloud as "not measured: no cloud key (D-052)", and Windows as "reports
  not on this machine" (D-044).
- Chapter tabs (short labels, one row at 1920 px) and previous/next links on every chapter.

### Fixes found while checking
- **An unknown `/api/...` path returned the app's index page with 200.** The preview server had been started before the
  new routes existed, so the SPA fallback answered them, and chapter 3 crashed on HTML instead of JSON ("reading 'map'").
  `server/app.py` now answers any unknown `/api` path with a JSON 404. Test:
  `test_an_unknown_api_path_is_a_json_404_not_the_app_page`.
- **The dropped-frames axis label was typed in** ("4 cameras, of 1,200", from Step 4b, shown on the Scoreboard and in
  chapter 9). It is now built from the reports: the cameras in `dropped_per_camera` and a new `decoded_total`
  (`live_rows`, the sum of `decoded_per_camera`; a drop is a decoded frame the detector had no time for, `dropped =
  decoded - emitted`). If the reports disagree, no single denominator is shown. Test:
  `test_live_rows_carry_the_decoded_total_the_dropped_frames_are_counted_against`.
- The Verifier text first said inferences are not checked; corrected to "capped at uncertain".
- Zone path dots enlarged (radius 12/7 with a dark outline) to be legible on a projector.

### Tests
- `pytest`: **411 passed, 1 xfailed** (`data/proc/reports/pytest_20261208-101809.xml`; uncontrolled, this Mac). New:
  7 in `tests/unit/test_how.py` (perception tracks equal the stored observations and the filmstrip frames; perception
  400s; trigger config, zones and tracks; zones equal the answer key's zone ids and the inside flags equal
  `point_in_polygon`; the reasoning setup equals the code's prompts; memory counts equal the stored rows; correlation
  config equals the `OneToOneConfig` defaults and the rationale parse), 1 in `test_api.py`, 1 in `test_server_data.py`.
  The xfail is D-050 (diagnosed 0/1), unchanged.
- `npm --prefix web run typecheck` and `run build`: clean.
- Browser at 1920×1080 (in-app browser, uncontrolled): chapters 3, 4, 6, 7, 8 and 9 render with data; camera 7 gives NO
  RECORDS with no model call; the axis label reads "4 cameras, of 1,200 decoded"; every request went to localhost; the
  only console errors were from the page load before the /api fix.

### Does not work / not done
- The per-request context facts and the full assembled prompt are not stored, so chapter 6 shows the code's prompt and
  question and says the per-request facts are not stored.
- Raw detections exist only in the source run's JSONL under `data/` (not in the repository). Without it chapter 3 shows
  the stored tracks and "raw detections are not stored for this run".
- Queue depth is not recorded (unchanged from the first part).
- No cloud figures (no key, D-052) and no Windows figures on this machine (D-044).
- No front-end unit tests. Reduced motion was not toggled at OS level.

### Next
Step 6 (demo readiness): doctor, demo, replay, RecordedVLMBackend, EVALUATION.md, DEMO_SCRIPT.md, README.

## Review Phase 2, Step 5 (first part): the "How it works" visualizer, chapters 1, 2, 5 and 10 (2026-12-08). Status: built and checked in the browser; the other chapters followed (section above)

Machine: MacBook Air M4 (D-046). The visualizer is the HOW IT WORKS screen (`/how`, `/how/why|loops|triage|follow`) of
the same app (D-061). Every chapter is driven by the selected recorded run (here the demo database,
`pipeline_vlm_stepped_20261208-003143`, stepped replay, gemma3:4b, uncontrolled), not by mock data. Each has one
plain paragraph, one interactive visual, the stored row or message behind it, and the file that does it.

### Built
- **API** (`server/data/how.py`, three routes in `server/app.py`):
  - `GET /api/runs/{run}/how`: calculator basis, channel table, triage funnel, arrival, priority table, tour choices.
  - `GET /api/runs/{run}/how/bus`: the bus log as compact columns.
  - `GET /api/runs/{run}/how/tour/{event}`: each stored hop with its stored message.
  - The channel table is read from `infrastructure/event_bus.CHANNELS`, so the diagram follows the code.
- **01 Why this design** (`web/src/how/Why.tsx`): a calculator labelled CALCULATED.
  - Inputs: cameras, fps, seconds of video, seconds per call, calls at once.
  - Defaults come from the run, plus the measured call times: this run's routing-log median and each vlm-bench warm
    median, each with its file and condition. If none is measured, the input is left empty.
  - Next to it, MEASURED: what this run did instead (90 candidates, 48 sent, 9 answered, 9 verified).
- **02 The two loops** (`Loops.tsx`, `Diagram.tsx`): the 2,784 stored bus_log rows replayed on the six-agent diagram.
  - Each dot is one row. A red ✕ is a refused publish (34 here).
  - Speeds 0.05× to 16×, plus a slider and "skip to the first model answer".
  - The spans, from the rows: the fast loop's last message at 1.30 s, model answers from 11.7 to 85.2 s. Perception
    replays stored SceneStates, which the screen says.
  - Click an agent to see its job, file, channels in and out (delivered and refused, capacity, policy, the code's note),
    and a real message it sent.
- **05 Triage** (`Triage.tsx`):
  - A flow chart from routing_decisions, reasoning_results and verification_results: 90 → 48 sent / 31 track too
    uncertain / 11 coalesced → 9 answered / 34 refused (queue full) / 5 pushed out → 9 verified.
  - Sent against answered over wall time.
  - The per-priority table: P1 3 of 3, P3 6 of 18, P5 0 of 27.
- **10 Follow one event** (`Follow.tsx`): the default is the earliest zone entry among the longest traces, here
  camera 0003 at 9.8 s.
  - It overlaps answer-key `ev_zone_entry_person_B`. An overlap of type, camera, zone and time, labelled as not the
    scoring rule.
  - Seven hops, each highlighting its agent and the channel the event arrived on.
  - Each hop shows the measured ms since the previous hop and its stored message. SceneState and ReasoningRequest are
    not stored whole, which the screen says, and it shows the stored row that carries the same facts.
  - Shows the evidence frame and ▶ PLAY IN FLOOR.

### Tests
- `pytest`: **402 passed, 1 xfailed** (`data/proc/reports/pytest_20261208-094043.xml`; uncontrolled, this Mac). That is
  9 new tests in `tests/unit/test_how.py`:
  - the topology equals CHANNELS;
  - the bus replay keeps every stored row of the drawn channels, and refusals match `accepted=0`;
  - a fan-out goes once to each consumer;
  - the funnel adds up to the stored events;
  - the stub slow loop gives no model latency and no default;
  - the tour's candidate hop equals `events.candidate_json`;
  - an unknown event is a JSON 404;
  - no database is a 503;
  - the answer-key overlap rule.
- One new test failed on its first run on a wrong assumption in the test: that the first drawn row is at 0 s. The clock
  starts at the run's first publish of any topic, which here is an undrawn agent_status row. The assertion was corrected;
  the code was unchanged.
- `npm --prefix web run typecheck` and `run build`: clean.
- Browser at 1920×1080 (in-app browser, uncontrolled):
  - all four chapters render;
  - the calculator arithmetic was checked by hand (20 /s arriving, 0.10 /s answered, 1,194 frames waiting after 60 s,
    last answer after 3.2 h);
  - the replay plays and scrubs, and refusals show;
  - the agent card shows a stored RoutingDecision;
  - the tour steps and its pulse follows the channel;
  - ▶ PLAY IN FLOOR lands on t = 9.8 s, frame 49, following `Camera_0003:1`;
  - every request went to localhost, with no console errors.

### Does not work / not done
- (Closed in the second part, above: chapters 3, 4, 6-9 are built.)
- Queue depth over time is not in the bus log, so the replay draws message counts and refusals, not queue fill. Recording
  depth would need a new recorder field.
- The replay clock is processing time (perf_counter). In this stepped run it does not show camera time.
- Reduced motion was not toggled at OS level. Under it the replay does not start by itself, but the slider still works.
- No front-end unit tests (as in Step 4b).

### Next
The remaining chapters (3, 4, 6-9), then Step 6 (demo readiness).

## Review Phase 2, Step 4b: React front end, Streamlit removed, clean-up (2026-12-08). Status: built and checked in the browser; visualizer next

Machine: MacBook Air M4 (D-046). Owner decision: the Streamlit pages could not be presented; rebuild in React with the
agreed style plus a retro arcade look and Pinterest-style layout (D-059), then clean up (D-060). Every screen shows the
demo database (`pipeline_vlm_stepped_20261208-003143`, stepped replay, gemma3:4b, uncontrolled) and its mode in the HUD.

### Run it
```bash
.venv/bin/python main.py precompute                # once: demo.db + frames in data/proc/demo/
npm --prefix web ci && npm --prefix web run build  # once, and after front-end changes
.venv/bin/python main.py app                       # http://127.0.0.1:8501
```
Front-end development: `npm --prefix web run dev` (port 5173, proxies `/api` and `/frames` to `main.py app` on 8501).

### Built
- **API** `server/app.py` (Starlette, read-only): `/api/meta`, `/api/runs/{run}` (+ `/events`, `/events/{id}`,
  `/incidents`, `/overlays`, `/map`, `/agents`, `/routing`, `/traces`, `POST /chat`), `/api/reports/{perception|live|bench|triage|score}`,
  `/frames/*`, and the SPA with a client-route fallback. Data layer in `server/data/` (moved from `dashboard/data/`).
- **Screens** (`web/src/routes/`): FLOOR (player + alert rail up to the playhead + map), INCIDENTS (masonry cards; all
  events swimlane), incident timeline, event page (model answer verbatim, verifier claim by claim, route and hop trace),
  ASK (grounded chat with the parse/SQL/rows/evidence drawer), AGENTS (roster, work over time, routing log, hop trace),
  SCOREBOARD (findings, speed, accuracy). Seek from any screen with `/?t=<s>&follow=<cam:track>`.
- **Charts**: hand-built SVG in `web/src/charts/charts.tsx`; null is drawn as "not measured".
- **Removed** (D-060): all Streamlit code, `.streamlit/`, `main.py chat` and `main.py dashboard`, `streamlit` and `plotly`
  from requirements, `tests/unit/test_app_smoke.py`, and the dead code listed in D-060.
- **Script**: `data/scripts/controlled_runs.sh` warms each VLM run's model before measuring (D-057).

### Tests
- `pytest`: **393 passed, 1 xfailed** (`data/proc/reports/pytest_20261208-014402.xml`; uncontrolled, this Mac). Change
  from Step 4's 400: −14 Streamlit smoke tests, −5 old sources tests, +3 moved sources tests, +10 API tests
  (`tests/unit/test_api.py`), −1 `fmt_num` test removed with the Streamlit helpers.
- `npm --prefix web run typecheck` and `run build`: clean (TypeScript strict, no unused locals).
- Browser, 1920×1080 (in-app browser, uncontrolled): every route; incident → ▶ PLAY IN FLOOR lands on t = 35.0 s and
  follows both tracks; map at `?t=44.0`; chat "What happened on camera 7?" → NO RECORDS, no model called; a corrupt
  database (random bytes) → "GAME OVER · DatabaseError: file is not a database", Scoreboard still works; Projector mode
  turns the effects off; every network request went to localhost; no console errors.

### Does not work / not done
- No front-end unit tests (no test runner was in the approved downloads); the front end is checked by `tsc` and in the
  browser. The API is covered by `tests/unit/test_api.py`.
- `web/dist` is not committed, so a fresh checkout needs Node and `npm ci && npm run build` before `main.py app`
  (it answers 503 with that instruction until then).
- The incident page has no score breakdown: the scored incident comes from the offline reference run, whose event ids are
  not in the demo run, so it is shown only on SCOREBOARD → ACCURACY.
- Reduced-motion was not toggled at OS level during the check; the CSS and GSAP paths for it are the same ones Projector
  mode uses, which was checked.
- The warm-up in `controlled_runs.sh` was syntax-checked and its config lookup run, but the script was not run (controlled
  runs are the owner's).

### Next
Step 5: the visualizer as `/how` in the same app; then Step 6 (demo readiness).

## Review Phase 2, Step 4: Operations front end (2026-12-08). Status: superseded by Step 4b (React); kept as the record

Machine: MacBook Air M4 (D-046). The pages show the demo database built by `main.py precompute`: run
`pipeline_vlm_stepped_20261208-003143` (stepped replay of `stepped_cpu_20261207-215334`, gemma3:4b, uncontrolled).

### Built
- **App** (D-058): `.venv/bin/python main.py app [--db PATH] [--port 8501]` opens `dashboard/app.py`, six pages under
  Operations. `main.py dashboard` (results view) and `main.py chat` are unchanged.
  - **Command Centre** (`ops_command.py`): 2×2 canvas player (frames + stored track boxes, seek, class toggles, click to
    follow a track), alert feed (polls every 2 s while a run is recording), site map with tentative incident links.
  - **Incident Explorer** (`ops_incidents.py`): events per camera (click to inspect), the 7 one-to-one incidents as
    ordered timelines with TENTATIVE chips and "Play in Command Centre", one event's full record (routing, the model's
    output verbatim, each claim's verdict and basis, evidence frames), and the strict incident score with its
    per-camera breakdown from the score report.
  - **AI Chat** (`ops_chat.py`): GroundedChatbot over a read-only connection; suggested questions include two with no
    records (camera 7, 70-80 s); under each answer: parse, SQL, rows, evidence frames, open in the player.
  - **Agent Activity** (`ops_agents.py`): six status tiles, counters over wall time, every routing decision, one event's
    hops (perf_counter ms, log scale; the Reasoner hop includes queue wait).
  - **Performance** (`ops_performance.py`): perception per device, live contention, local model latency (live and bench),
    each row with file, machine and condition. Windows figures: "not on this machine, see D-044".
  - **Findings** (`ops_findings.py`): contention, triage, scoring counts, bugs found by measuring (each with its test).
- **Data layer**: `dashboard/data/db.py` (+ `status_series`), `dashboard/data/reports.py` (new), `dashboard/data/cached.py`.
- **UI**: `dashboard/ui/components.py` (+ `error_panel`, `nm_rows`), `theme.css`, `charts.py`, `templates/player.html`.
  A page that fails shows a styled panel; the traceback goes to the terminal.
- **Offline assets**: GSAP 3.15.1 and the three OFL fonts in `dashboard/static/` (hashes in `VENDOR.md`).
- **`main.py precompute`**: `data/proc/demo/demo.db` (90 events, 7 incidents) and 4 × 300 frames in
  `dashboard/static/frames/` (gitignored).
- **Bug fix (D-057)**: live reports now record the detector device (`evaluation/live_run.py:detector_profile`).

### Measured this step (uncontrolled, D-057)
The six live configurations were re-run so their reports carry the device. They disagree with Step 3's readings:

| detector | slow loop | dropped / camera (D-056 → D-057) | report (D-057) |
|---|---|---|---|
| CPU | stub | 0 → 1 | `live_stub_20261208-005542` |
| MPS | stub | 0 → 0 | `live_stub_20261208-005648` |
| CPU | gemma3:4b | 0 → **24** | `live_vlm_20261208-005939` |
| MPS | gemma3:4b | 19 → 18 | `live_vlm_20261208-010235` |
| CPU | moondream:1.8b | 4 → **102** | `live_vlm_20261208-010409` |
| MPS | moondream:1.8b | 10 → 8 | `live_vlm_20261208-010539` |

Each new CPU run was the first after a model switch and began with cold loads (first calls up to 40 s); background load
was higher. The cause is not measured. **Which detector device the live demo uses is open again**; the config default
(CPU) is unchanged until the controlled runs.

### Tests
- **400 passed, 1 xfailed, 0 skipped.** JUnit XML: `data/proc/reports/pytest_20261208-011054.xml`.
- New: `tests/unit/test_app_smoke.py` (every page on the fixture DB and with no DB/reports; camera 7 answers
  NO_RECORDS with no model call; a corrupt DB gives the styled panel), `tests/unit/test_dashboard_data.py` (data layer;
  None stays None), two tests in `tests/unit/test_live_run.py` (device recorded).
- Browser: every page checked at 1920×1080 in the in-app browser, uncontrolled.

### Where new code meets old
- `dashboard/data/db.py` reads through `database/sqlite_repository.py:SqliteRepository(path, read_only=True)` and its
  `runs()`, `get_event()`, `routing_history()`, `reasoning_attempts()`, `verifications()`, `incidents()`, `artifact()`.
- `ops_chat.py` calls `GroundedChatbot(repo, run_id, t0_unix=..., phraser=None).ask(text) -> ChatTurn`.
- `dashboard/data/reports.py` reads report JSON through `dashboard/sources.py:load/latest/Report`.
- `evaluation/live_run.py:detector_profile(detector) -> dict` is called inside `run_live`; the report gains `detector`.

### Does not work / not done
- Live and Replay switches (Step 6): the pages show a stored run; a run still writing into the database does refresh
  them, but nothing on the page starts one.
- A code change to `dashboard/data/*` needs an app restart (Streamlit reloads pages, not imported modules).
- Wide tables scroll sideways at 1920×1080 (Performance, Findings bug list).
- The Step 3 note "device and model are inside the JSON" was wrong for the device; D-057 corrects it.

### Open for the owner
- Run `zsh data/scripts/controlled_runs.sh` (Terminal.app, Claude/browsers/IDEs closed, mains). It now decides the demo
  detector device. Optional (not made): add one warm-up call per model before its first measured run.
- Before you commit: a clean-up pass (unused code, duplicate helpers, stale launch entries), listed for your approval.

### Next: Step 5 ("How it works" visualizer)

## Review Phase 2, Step 3: open measurements, re-scoped by D-052 (2026-12-08). Status: uncontrolled readings done; controlled runs are yours

Machine: MacBook Air M4 (D-046), mains. Every figure below is **uncontrolled**, one run each, because the coding assistant
launched it. Mode: `main.py live`, realtime 1x, live YOLO11n (imgsz 640) on 4 cameras x 300 frames at 5 fps, with Trigger
and the real slow loop. Ollama 0.40.6 runs the VLM 100% on the GPU. There is no cloud key, so every cloud figure is not measured.

### Live contention (D-056)
| detector | slow loop | frames dropped / camera | detector batch p50 / p99 | local call p50 / p99 (n) | report |
|---|---|---|---|---|---|
| CPU | stub | 0 / 300 | 101 / 120 ms | none | `live_stub_20261208-000948` |
| MPS | stub | 0 / 300 | 64 / 84 ms | none | `live_stub_20261208-001053` |
| CPU | gemma3:4b | **0 / 300** | 110 / 164 ms | 9.9 / 13.5 s (12) | `live_vlm_20261208-001319` |
| MPS | gemma3:4b | 19 / 300 | 143 / 337 ms | 13.9 / 16.5 s (9) | `live_vlm_20261208-001617` |
| CPU | moondream:1.8b | 4 / 300 | 116 / 234 ms | 2.9 / 3.9 s (24) | `live_vlm_20261208-002049` |
| MPS | moondream:1.8b | 10 / 300 | 76 / 295 ms | 3.6 / 5.0 s (22) | `live_vlm_20261208-001748` |

- **Finding:** with YOLO on MPS, the detector and the VLM share the GPU, and both slow down. With YOLO on the CPU,
  they use different hardware, and the gemma run dropped no frame. The live demo therefore runs the detector on the CPU.
  That is already the `config.py` default, so nothing changed. MPS remains the faster detector when no VLM runs.
- **Windows comparison (both uncontrolled, readings only):** moondream with a CPU detector.

  | | Windows (D-044) | Mac |
  |---|---|---|
  | frames dropped per camera | 139 of 300 | 4 of 300 |
  | detector p50 | 280 ms | 116 ms |
  | local call p50 | 11.2 s | 2.9 s |

  On Windows, Ollama shares the CPU with YOLO. On the Mac, it runs on the GPU.
- **Thread sweep:** not run on the Mac. It was conditional on more than a few dropped frames. The chosen arrangement
  drops none, and CPU thread caps cannot relieve GPU sharing. The Windows sweep is still open (D-044).
- **Dropped from Step 3 (D-052):** the keyed cloud run and the wifi-off fallback.

### Built
- `data/scripts/controlled_runs.sh`: the controlled versions of every run above, plus the stepped `perceive` benchmark on
  CPU and MPS. Launch it from Terminal.app with the Claude app, browsers and IDEs closed; each run labels itself.

### Tests
- **377 passed, 1 xfailed, 0 skipped.** JUnit XML: `data/proc/reports/pytest_20261208-002103.xml`. No new tests this step,
  because it measured and did not add code.

### Does not work / not done
- No controlled run yet. Every figure here is a reading, not for the report as such.
- Live report filenames (`live_vlm_<stamp>.json`) do not carry the device or the model. The model is inside the JSON;
  the device was not (corrected by D-057, Step 4). The table above maps them from the commands that were run.
- Windows: the controlled re-run and the thread sweep (D-044) need the Windows laptop.

### Open for the owner
- Run `zsh data/scripts/controlled_runs.sh` from Terminal.app with Claude, browsers and IDEs closed, on mains. It takes
  about 14 minutes. I will fold the results into DECISIONS and PROGRESS next to these readings.
- Step 4 needs approval to vendor GSAP 3 and the three OFL fonts (Orbitron, Inter, JetBrains Mono) for offline use.

### Next: Step 4 (Operations front end)

## Review Phase 2, Step 2: build Phase 6, real Verifier and one-to-one correlation (2026-12-07). Status: done; hand-off 0/1, diagnosed

Machine: MacBook Air M4 (D-046). Stepped mode for every score. All runs **uncontrolled** (started by the coding
assistant). YOLO11n (`yolo11n.pt`), CPU recording `stepped_cpu_20261207-215334` as reference, MPS recording
`stepped_mps_20261207-215407` scored as well. Local VLM moondream:1.8b on Ollama 0.40.6. No cloud key on this machine.

### Built
- **Disappearance after N processed frames** (`agents/trigger_agent.py`, `config/triggers.yaml: gone_after_frames: 30`,
  D-045 point 4). It counts the camera's processed SceneStates, so a dropped frame does not age a track. Stepped output is
  unchanged: 90 candidates, same times as Step 0.
- **Ground overlap from calibration** (`infrastructure/camera_manager.py`: `CameraCalibration.sees_ground`,
  `GroundOverlap`, `CameraRegistry.ground_overlap`). Calibration gives overlap on all 6 pairs; the owner chose all derived
  pairs (D-050a).
- **One-to-one correlation** (`services/correlation.py: OneToOneConfig, Transition, Match, OneToOneCorrelator`).
  `main.py correlate --method one_to_one|components` (default one_to_one). The score report name carries the method.
  `TransitionCorrelator` is kept as the D-037 baseline.
- **Real Verifier** (`agents/verifier_agent.py: TrackFactVerifier`), wired into `main.py pipeline` / `build-fixture` and
  `evaluation/live_run.py` in place of `StubVerifier`. Rules in D-051. `services/detector.py: coco_labels()` gives it
  the detector's class list without loading weights.
- `tests/fixtures/wh026.db` rebuilt with the real Verifier (3.5 MB). It has no home paths and nothing that looks like a key.
  Stub reasoner, so all 90 verdicts are still `uncertain` with no claims.

### Measured (stepped; CPU and MPS give identical results)
| | connected components (D-037) | one-to-one (D-045/D-050) |
|---|---|---|
| incidents | 4 | 7 |
| incident sizes (events) | 2, 7, 11, 12 | 2, 2, 2, 2, 2, 3, 4 |
| events linked | 32 | 17 |
| labelled hand-off, strict rule | 0/1 | 0/1 |
| examined incident, tIoU 0000 / 0001 / 0002 / 0003 | 0.67 / 0.54 / 0.11 FAIL / 0.82 | 0.00 / 0.18 / 0.00 / 0.33 |

- One-to-one: 26 departures and 20 arrivals (9 grouped from 2+ views). Of the 7 incidents, 3 are person and 4 suitcase,
  and all 7 are not in the answer key.
- Why the hand-off fails is in D-050e. A 0.6 s Camera_0000 fragment sits in both the correct arrival group and the
  departure, so the disjoint-camera rule refuses that group. Nothing was tuned.
- Reports:
  - `data/proc/reports/score_stepped_cpu_20261207-215334_20261207-215427_{components,one_to_one}.json`
  - `score_stepped_mps_20261207-215407_20261207-215428_{components,one_to_one}.json`
  - Both candidate dirs' `incidents.jsonl` now hold the one-to-one output.
- Verifier on moondream (`pipeline --vlm`, stepped, `data/proc/reports/pipeline_vlm_stepped_20261207-224757.json`):
  - 9 local answers, p50 2337 ms, max 3735 ms;
  - 0 structured claims, so 9 `uncertain` verdicts;
  - cloud: not measured.

### Tests
- **373 passed, 1 xfailed, 0 skipped.** JUnit XML: `data/proc/reports/pytest_20261207-225051.xml`.
- New:
  - `tests/unit/test_verifier.py` (17).
  - 8 one-to-one tests in `tests/unit/test_correlation.py`: hand-off, impossible transit, too slow or too early,
    class, no chaining across three departures, each arrival used once, grouping only on overlapping cameras,
    and the disjoint-camera rule.
  - 4 ground-overlap tests in `tests/unit/test_camera_manager.py` (one on the real calibration).
  - `tests/integration/test_correlation_flow.py`: 3 pass and 1 strict xfail. The labelled hand-off is the strict
    xfail, so a later pass will be flagged for review.
  - 1 real-Verifier pipeline test in `tests/integration/test_event_flow.py`.
  - 1 disappearance-frames test in `tests/unit/test_trigger_agent.py`.
- One test assumption was wrong and was fixed after investigation. A "truck" claim was expected to be unsupported, but
  YOLO does track a truck on Camera_0000, so the test now uses "bicycle", which is never tracked here. The code was right.

### Where new code meets old
- `TrackFactVerifier(detector_labels: Iterable[str])` implements `VerifierAgent.verify(result, facts) -> VerificationResult`.
  The Pipeline is unchanged: `_on_result` still builds `TrackFacts` from the evidence cameras and window.
- `OneToOneCorrelator(facts: TrackFacts, projector: GroundProjector, overlaps, config=None)` implements
  `IncidentCorrelator`. `group(records)` and `correlate(new_event, recent)` keep `TransitionCorrelator`'s signatures.
  `overlaps` is anything with `overlaps(a, b) -> bool` (`CameraRegistry.ground_overlap()`).
- `DisappearanceCfg.gone_after_frames: int` replaces `gone_after_s`. A triggers.yaml that still sets `gone_after_s` fails
  validation (extra fields are forbidden).
- `coco_labels() -> list[str]` in `services/detector.py`.

### Does not work / not done
- The labelled hand-off is 0/1 under the strict rule with either method (D-050e). Track stability is out of scope.
- No verdict on a real structured claim yet. moondream gives prose and there is no cloud key (Step 3).
- The Verifier sees only what the detector tracked, so YOLO misdetections (truck, laptop, skateboard) can "support" a claim.
- Realtime-mode drops with `gone_after_frames` are covered only by the unit test; no realtime run with drops was scored.
- No controlled run.

### Open for the owner
- D-051 settled: a "forklift" claim stays **uncertain** (owner, 2026-12-07). Forklift is not a COCO class, so the
  detector cannot see one and no track proves nothing.
- Commit `tests/fixtures/wh026.db` if you want it; it was rebuilt this step.
- Step 4 still needs approval to vendor GSAP and the three OFL fonts.

### After Step 2: no cloud key, Ollama only (D-052, D-053; uncontrolled, stepped)
- The owner has no Gemini key. Cloud figures stay **not measured** and the wifi-off test is dropped.
- qwen2.5vl:3b was downloaded (3.2 GB, approved). **This Mac's local model is now gemma3:4b** through `.env`
  (D-054, D-055; owner 2026-12-08). The `config.py` default stays moondream for the Windows laptop.
- Two answer-parser bugs found by measurement and fixed with tests: inferences written as plain strings, and a literal
  "null" label.
- Bench after the fix: 10/10 structured, warm p50 2.45 s.
- Stepped pipeline: 9 answers, 19 claims, Verifier **2 supported, 0 unsupported, 7 uncertain**. Six of the uncertain
  ones are the model saying one person where YOLO tracked 2-3.
- gemma3:4b compared with qwen (D-055, owner asked; 3.35 GB download approved). Person claims supported by the
  tracks: gemma 6 of 8 and 5 of 7, qwen 2 of 8. Bench warm p50: gemma 9.3 s, qwen 8.4 s; qwen varied 2.45-8.4 s, cause not
  measured. Ollama aborted 3 of 38 gemma calls because the model looped. Two more bugs found and fixed with tests: a word
  as a count dropped the whole answer, and an aborted prediction marked the backend down.
- Tests: 377 passed, 1 xfailed (`data/proc/reports/pytest_20261207-235900.xml`).

### Next: Step 3, re-scoped by D-052. Done, see above
Stub vs local live table on this Mac (gemma3:4b; moondream for comparison with Windows). Thread sweep only if contention costs frames.

## Review Phase 2, Step 1: build Phase 5, SQLite memory and grounded chat (2026-12-07). Status: done, gaps listed

Machine: MacBook Air M4 (D-046). Every timing below is an **uncontrolled** reading (launched by the coding
assistant, Claude and VS Code running). Slow loop: stubs (no model), so nothing here measures a VLM.

### Built
- **Schema v2** (D-048), add-only: full message JSON, `track_json`, bus log, trace hops, agent status log, run
  artifacts, camera/time indexes. `schema_version` = '2'.
- `database/sqlite_repository.py:SqliteRepository(EventRepository)`: WAL, `synchronous=NORMAL`, foreign keys,
  lossless round trips, parameterised `query_sql` (also shown on the chat page), run helpers;
  `open_read_only(path)` for the dashboard and chat (`mode=ro`).
- `agents/memory_common.py:derive_record`: the one status derivation, now also used by `InMemoryMemory.get_event`.
- `agents/memory_agent.py:SqliteMemory(MemoryAgent)`: same surface as InMemoryMemory; one memory thread;
  queued FIFO writes; SceneStates in batches; out-of-order messages parked until the parent arrives; bounded
  recent-event and track-facts caches with SQL fallback; deterministic 30 s scene summaries per camera.
- `infrastructure/run_recorder.py:RunRecorder`: bus entries through the `EventBus(observer=...)` hook (every
  entry, not a poll of the bounded log), traces, agent statuses, routing log; drops counted and stored.
- `main.py pipeline --db PATH`, `main.py live --db PATH`, `main.py build-fixture`, `main.py chat [--db]`.
- `services/chatbot_service.py:GroundedChatbot` (D-049): deterministic parser -> parameterised SQL -> NO_RECORDS
  in Python with no model, or a template; optional Gemini phraser kept only if the post-check passes.
- `dashboard/chat_view.py`: minimal AI Chat page (suggested questions, parse, SQL, rows per answer; a REPLAY
  banner naming the run and mode). Checked in the browser pane on the fixture: no server errors.
- `tests/fixtures/wh026.db` (3.6 MB): stub pipeline, stepped, over `stepped_cpu_20261207-215334`; 90 events;
  no home-directory paths and no key in it (checked). `.gitignore` lets this one database through.

### Measured
- **Persistence changes nothing the pipeline does**: stub pipeline, stepped replay, SqliteMemory + recorder vs
  InMemoryMemory, every channel's published/delivered/dropped equal (integration test; heartbeats excluded
  because they count wall time). 90 events, 3,048 bus entries, a trace for each of the 90 events.
- **Three defects found by measurement in the first version, fixed, each now under a test** (D-048 e):
  99 of 1200 SceneStates dropped (one transaction per state); 11 of 90 events skipped by the Router (awaited
  writes); 9 of 90 requests evicted (GIL convoy on the memory thread: first nine calls 17-101 ms).
- **Reader beside a writer**: `pipeline --realtime --db data/proc/memory.db` (59.83 s wall, 1x) while a second
  process polled through `open_read_only` every 2 s: events rose 0 -> 90, observations 0 -> 2,414, bus 0 -> 3,396;
  each read took 0.05-0.73 ms. 0 drops on every pipeline channel. The full test suite ran at the same time.
- Chat on the fixture: "What happened on camera 2?" 20 events with times and evidence frames; "Who entered
  aisle_lane?" 3 zone entries (the 3 the score counts); camera 7, 70-80 s, interactions, forklifts and
  "after person_B entered the aisle" all NO_RECORDS with no model call.

### Tests
**339 passed, 0 skipped** (`proc/reports/pytest_20261207-222543.xml`; 307 at Step 0). New:
`test_sqlite_repository.py` (10), `test_memory_agent.py` (8: parity in both arrival orders, cache fallback,
orphans, incidents, summaries, recorder bound), `tests/test_chatbot.py` (13: the five fabrication cases with a
phraser that fails if called, post-check rejections, parser), `integration/test_memory_flow.py` (1).
Two of my own tests were wrong first (a verification built separately for each memory; an invalid timestamp)
and two failures were code bugs (an incident arriving before its events lost its link; the post-check
allowed run-wide cameras). Each was diagnosed before anything changed.

### Where new code meets old
- `SqliteMemory(db_path, run_id, *, short_term_s, fps, clip_set_id, playback_mode, config_json, ...)` implements
  `agents.base.MemoryAgent`; the Pipeline is unchanged and takes it where it took `InMemoryMemory`.
- `derive_record(candidate, decisions, attempts, verification, incident_id=None) -> EventRecord`, called by
  `InMemoryMemory.get_event`, `SqliteRepository.get_event` and `SqliteMemory`.
- `EventBus(..., observer=RunRecorder.observe)`; `RunRecorder.attach(bus, tracer, pipe.status)`, `start()`,
  `await stop(routing_log)`. `open_memory(settings, db, run_id, fps, playback_mode)` in `run_recorder.py`.
- `SqliteRepository.query_events(query, run_id=None, **extra)` keeps the `EventRepository` signature and adds
  `track_ids`, `zone_id`, `started_after_unix`, `exclude_event_ids`.
- `GroundedChatbot(repo, run_id=None, *, t0_unix, phraser=None).answer(ChatQuery) -> ChatResponse` implements
  the existing `ChatbotService`; `ask(text) -> ChatTurn` adds the parse, SQL and rows for the page.
- `run_live(settings, video, detector, perception, slow, db=None)`.

### Does not work / not done
- Asking the Reasoner on demand for visual questions: not built (first on the cut list). Visual questions get
  stored rows and a note.
- The Gemini phraser has never run (no key on this machine yet); it is exercised only by test phraser stand-ins.
- The verifier is still the stub, so every stored verdict in the fixture is `uncertain` (Step 2).
- `agent_status->dashboard` has no consumer yet (302 of 366 evicted in the realtime run; same as before Step 1).
- The chat page is plain Streamlit; the themed Operations page is Step 4.
- No controlled run.

### Open for the owner
- Review five buffer sizes in D-048 (chosen, not measured; none touches a threshold or the score).
- Commit `tests/fixtures/wh026.db` if you want the chat tests to run elsewhere (they skip without it, with the
  reason). Rebuild any time with `.venv/bin/python main.py build-fixture`.
- Step 4 still needs approval to vendor GSAP and the three OFL fonts.

### Next: Step 2 (build Phase 6: real Verifier and one-to-one correlation, D-045). Done, see above

## Review Phase 2, Step 0: Bootstrap the Apple Silicon Mac (2026-12-07). Status: done

Second hardware profile: MacBook Air M4 (Mac16,12, fanless), 10 cores, 16 GB, macOS 27 (D-046). Every figure
below is an **uncontrolled** reading: launched by the coding assistant with Claude and VS Code running
(TESTING.md 4a). Windows figures stay where they are; nothing was overwritten.

### Done
- `CLAUDE.md` recreated from the standing rules (it was never committed). Not committed (owner commits).
- Homebrew `python@3.12` (3.12.16) and `ffmpeg` (9.1); `.venv` with requirements; versions in D-046.
- Warehouse_026 only (`allow_patterns`), 105.8 MB: 4 x H.264 1920x1080, 30 fps, 1800 frames, 60.000 s, plus
  `calibration.json` and `vggt_reprojection_error.txt`, under `data/raw/` (git-ignored).
- `data/weights/yolo11n.pt` (owner-approved, Ultralytics assets release v8.3.0), 5,613,764 bytes, SHA-256
  `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
- Working set `data/proc/wh026_60s_5fps`: 4 x 1280x720, 5 fps, 300 frames each, verified by transcode.py.
- Platform port (D-046): detector device validated and never silently falls back; macOS process names and
  suspend clocks; `machine` profile in every report; integration tests replay `VS_REFERENCE_RUN` (set in `.env`
  to `stepped_cpu_20261207-215334`, the CPU run, owner choice) instead of the hard-wired Windows run.
- Recorded runs are now named `<mode>_<device>_<stamp>` (was `<mode>_<stamp>`).
- Test suite: **307 passed, 0 skipped** (`proc/reports/pytest_20261207-215641.xml`; 297 passed on Windows).
  One failure was found and diagnosed before any test changed: `test_total_cloud_unavailability...` asserted
  `== 91`, the candidate count of the Windows recording; the Mac recording gives 90 and the property under
  test (every candidate recorded) held. The test now takes the count from the offline Trigger over the same run.

### Detector benchmark, stepped, 4 cameras x 300 frames, YOLO11n imgsz 640, 8 torch threads (uncontrolled)
| device | detector batch of 4 p50 / p99 | inference FPS per camera | e2e p50 / p99 ms | aggregate img/s | report |
|---|---|---|---|---|---|
| cpu | 71.4 / 80.8 ms | 13.8 | 219.8 / 234.0 | 55.2 | `perception_stepped_cpu_20261207-215334` |
| mps | 29.9 / 39.7 ms | 32.6 | 93.8 / 116.0 | 130.5 | `perception_stepped_mps_20261207-215407` |
Windows (Ryzen 7735U, CPU, also uncontrolled) for comparison, from PROGRESS Phase 3 / D-031: batch p50 137 ms,
7.2 fps per camera (10 fps set), 27-29 img/s. Mac CPU is about 1.9x faster and Mac MPS about 4.6x faster on the
detector batch; different load, so a reading, not a benchmark. Suspend check measured on macOS (0.0002 s, valid).

### CPU vs MPS: same detections
Over 1,200 SceneStates per device, every frame has the same detections with the same labels: at most 4.0e-4 px
apart on any box corner and 1.0e-5 in confidence. Track ids per camera are identical (19/9/9/13), and the
Trigger outputs are identical (90 candidates, same type, camera, interval and track ids). MPS changes speed only.

### Scored run vs Windows (Trigger `--retrack`, then `correlate`, then `score`; CPU reference
`candidates/stepped_cpu_20261207-215334_20261207-215427`, MPS identical)
| Type | Mac recall (obs, subjects) | Mac precision | Mac not in key | Windows (same columns) |
|---|---|---|---|---|
| zone_entry | 3/3, 3/3 | **3/3** | n/a | 3/3, 3/3; 3/3 |
| stationary_object | 5/5, 2/2 | not valid | 20 | 5/5, 2/2; 19 |
| object_disappearance | 2/2, 1/1 | not valid | 32 | 2/2, 1/1; 34 |
| object_appearance | 1/2, 1/1 | not valid | 24 | 1/2, 1/1; 24 |
| incident | 0/1 (Camera_0002 tIoU 0.11 FAIL; 0000 0.67, 0001 0.54, 0003 0.82 pass) | n/a | 4 | 0/1, same per-camera tIoUs; 4 |
- Every recall, precision and incident figure matches Windows, including the same Camera_0002 miss (D-036).
- 90 candidates against Windows' 91: one more stationary not-in-key, two fewer disappearances not-in-key.
  Likely cause: different input pixels and library versions (FFmpeg 9.1 vs 8.1 re-encode of the working set,
  ultralytics 8.4.230 vs 8.4.215). **Not verified**: the Windows working set and recording are not on this machine.
- Annotated clips regenerated with the D-035 tracker (`perception_stepped_mps_20261207-215514`, MPS,
  annotation on, so its timing is not a measurement): `proc/annotated/Camera_000N_annotated.mp4`.

### Local VLM on Apple Silicon (`pipeline --vlm --realtime`, replay of the CPU recording, moondream:1.8b via Ollama 0.40.6 on Metal; uncontrolled)
Report `pipeline_vlm_realtime_20261207-220222` (owner-approved pull, 1.7 GB). Replay perception: no YOLO
running, so this is a no-contention figure (TESTING.md 4a, point 5), like the Windows run it is compared with.
| | Mac M4 | Windows (D-041, `pipeline_vlm_realtime_20261120-113005`) |
|---|---|---|
| local call latency, answered | p50 2.23 s, p99 3.81 s, max 4.05 s (n = 26) | p50 6.36 s, max 13.8 s (n = 13) |
| candidates / sent / answered | 90 / 38 / 26 | 91 / 49 / 13 |
| skipped: low_track_quality / coalesced / saturated / evicted | 31 / 21 / 3 / 1 | 28 gated / 14 coalesced / 31 refused / 5 evicted |
| priority 1 (zone) answered | 3 of 3 | 3 of 3 |
| priority 3 (stationary) answered | 18 | 10 |
| priority 5 (transitions) answered | 5; 8 empty answers (`bad_response`), 3 refused, 1 evicted | 0 of 27 |
- The local model is about 2.9x faster at the median here, so twice as many calls were answered and the
  transitions got some for the first time. Perception held up at most 0.60 ms.
- **8 empty answers, all on priority 5 transition events** (1 output token). Windows saw 2 of 10 in the
  benchmark. Not investigated yet.
- Descriptions are still prose with no claims (D-041), so the Verifier has nothing to check on local
  results; one of three printed examples invents "two cars parked in the background".
- The D-043 finding ("local is the slow path on this hardware") is hardware-specific: on the M4 local is
  2.2 s p50 without YOLO. With YOLO on MPS also using the GPU, contention is Step 3's measurement.

### Results view on the Mac
`python main.py dashboard` renders with the regenerated clips; person_B's event opens Camera_0003 at 9 s.
Two hard-coded captions were wrong after regeneration and were replaced by values read from the report:
"10 fps" (now the report's `working_fps`, 5.0) and "annotated on 2026-11-19, before the D-035 tracker fixes"
(no longer true). The source line now also names the machine. `.claude/launch.json` added for the preview.

### Open for the owner
- Nothing in Step 0 is committed. Untracked or changed: `CLAUDE.md`, `.claude/launch.json`, code and tests
  listed in D-046, `docs/*`. `.env` holds only `VS_REFERENCE_RUN` (git-ignored).
- Controlled re-runs of the two perception benchmarks, from Terminal.app with Claude and VS Code closed:
  `.venv/bin/python main.py perceive --device cpu` and `.venv/bin/python main.py perceive --device mps`.

### Next: Step 1 (build Phase 5: SQLite memory and grounded chatbot). Done, see above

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
