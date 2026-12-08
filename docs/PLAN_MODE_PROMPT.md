# Plan-mode prompt: Real-time Multi-Agent Vision System, Phase 2

Paste into Claude Code, in plan mode, from the repo root:

    Read docs/PLAN_MODE_PROMPT.md and make the plan it asks for in section 8.

Read this whole file first, then `docs/PROGRESS.md`, `docs/DECISIONS.md`, `docs/PHASES.md`,
`docs/TESTING.md` and `docs/ARCHITECTURE.md`. Then make the plan in section 8. Do not write
code until I approve the plan.

## 1. What this project is, and which phase we are in

Problem statement: **"Real-time Multi-agent (LLM) Vision System"**, Cloud Edge System track
(Sony innovation problem statements). The document gives only the title, so the scope is ours.

Four synchronised cameras. A **fast loop** (OpenCV, YOLO11n, ByteTrack, per camera) detects and
tracks on every frame. A cheap **Trigger** turns tracks into candidate events. A **slow loop**
spends vision-language-model calls only where they are worth it: **Router** (triage, local or
cloud), **Reasoner** (VLM), **Memory** (SQLite), **Verifier** (checks VLM claims against tracks).
A correlation service links observations across cameras into incidents, always `tentative`. A
chatbot answers questions from stored rows only.

**Review phases vs build phases.** We have presented **Phase 1** of this project to our reviewers.
We are now building and presenting **Phase 2**: a working, demo-ready system. The repo's
`docs/PHASES.md` uses "Phase 0-7" for *build* phases. To avoid confusion, always write
"Review Phase 2" for the presentation and "build Phase N" for PHASES.md, and number this plan's
work as Steps. If I give you the Phase 1 deck or a Phase 2 rubric, align the plan to it and list
every gap.

**I am picking this up fresh on my own machine. I did not write the existing code.** Keep it: it is
tested (297 tests) and its findings are hard-won. Do not rewrite it. Part of the job is making the
system explainable, to reviewers and to me (the visualizer in section 6B).

Data: NVIDIA PhysicalAI-SmartSpaces `MTMC_Tracking_2026/test/Warehouse_026`, 4 cameras, 106 MB,
CC BY 4.0, no ground truth. Our hand-labelled key `data/annotations/wh026.json` (12 events, 1
incident) is **closed**.

## 2. Where the code stands (last commit 13acfc4, 20 Nov 2026)

- Build phases 0-4 done: schemas, perception, Trigger, scorer, correlation (connected
  components), six-agent orchestration on an asyncio bus, triage Router, Ollama and Gemini backends.
- A read-only results view exists (`dashboard/results_view.py`, `dashboard/sources.py`,
  `python main.py dashboard`). Every number on it is read from a report file. Reuse its loaders.
- **Not built:** `SqliteRepository` (`database/repository.py` is an interface; memory is
  `InMemoryMemory`), the chatbot (`services/chatbot_service.py` is an interface), the real
  Verifier (`StubVerifier`), one-to-one correlation, the full dashboard, the evaluation report,
  `run_demo.py`. No live cloud call has ever been made.
- Headline findings to keep and show: (1) **contention**: the event loop stayed isolated (max
  3.5 ms) while perception lost 139 of 300 frames per camera with the local VLM running, so
  event-loop isolation is not CPU isolation; (2) **triage**: both backends together serve about half
  the arriving candidates; priority triage answered zone entries 3/3 and transitions 0/27;
  (3) **zone_entry** 3/3 recall and 3/3 precision, the only type with an exhaustive key; (4) three
  **correctness bugs found only by measurement** (ByteTrack cross-class association, shared
  track-id counter reset, arrival-order coalescing deleting zone entries).
- Open in PROGRESS.md: keyed Gemini run and wifi-off fallback; the three-way live table (stub /
  local VLM / cloud VLM); YOLO and Ollama thread sweep; controlled runs.

## 3. This machine is not the machine that built it

Everything so far ran on a **Windows 11 laptop** (Ryzen 7735U, 13.7 GB RAM, no CUDA). This
session runs on a **MacBook Air, Apple Silicon (arm64)**, a fresh clone:

- `data/` holds only the annotations and scripts: no raw video, no working set, no `yolo11n.pt`,
  no `reports/`, `scenestates/` or `candidates/`. The results view has nothing to read yet.
- **No `CLAUDE.md` in the repo.** It was never committed. Recreate it from section 4 and commit it.
- `README.md` says "Status: Phase 1" with Windows-only setup; `requirements.txt` says "Windows".
  The `.env` with the Gemini key is on the other machine. I will add a key here myself.
- Apple Silicon has MPS for torch and Metal for Ollama, so YOLO and the local VLM will likely be
  much faster. **Treat the Mac as a second hardware profile, never as a correction of the Windows
  numbers.** Every report records which machine produced it. Windows CPU-only versus Apple Silicon
  on the same pipeline is a real Cloud/Edge result.
- Keep Windows working. Platform choices go in config (`VS_DETECTOR_DEVICE`: `cpu|mps|cuda`).

## 4. Standing rules (put these in CLAUDE.md)

Working:
- When told to do a step, do it. Do not propose and wait (plan mode now is the exception).
- Stop and ask only when a value would have to be invented (a threshold, a label, a provider),
  when a decision cannot be undone, or when the plan is wrong given what the code does.
- After each step: changed files, test results, what does not work, and signatures where new code
  meets old. Update PROGRESS.md and DECISIONS.md. Commit after every step, never `.env`.
- Never change a failing test before finding out why it fails. The bug may be in the code.

Measurement:
- Every duration from `time.perf_counter()`. Every figure from an actual run.
- Anything not measured displays "not measured". Never a zero or a placeholder.
- Every report records machine, controlled or uncontrolled (TESTING.md 4a), mode, model versions.

Honesty about results:
- Counts, never percentages. Recall only on non-exhaustive types; precision only on zone_entry.
  Unmatched predictions on other types are "not in the answer key", never false positives.
- Cross-camera identity is `tentative` everywhere. No appearance re-identification claims.
- Never fit to the answer key: no partial labelling, no reshaping zones, no moving a threshold to
  recover one event, no narrowing a class filter to hide unlabelled detections. A diagnosed 0/1
  beats an engineered 1/1.
- Stepped mode for scoring, realtime for demos, and every screen says which.
- Stack is fixed: Python, OpenCV, YOLO, ByteTrack, asyncio, Pydantic, Ollama, Gemini, SQLite,
  Streamlit. No Kafka, Redis, vector database or Kubernetes. UI libraries: section 6D.

## 5. The work, in order

**Step 0: Bootstrap this Mac.** Recreate and commit CLAUDE.md. Python 3.12 venv,
`brew install ffmpeg`, Ollama. Download only `MTMC_Tracking_2026/test/Warehouse_026/*` with
`huggingface_hub.snapshot_download` and `allow_patterns` (the full repo is over 2 TB). Place
`yolo11n.pt` under the data root once, with my approval (D-026 forbids runtime downloads). Build
the 5 fps working set with `data/scripts/transcode.py`. Make the detector device configurable and
benchmark cpu against mps. Run the full suite, then regenerate what the results view reads: a
recorded SceneState run, scored Trigger output, correlation, a pipeline run, and annotated clips
(the old ones predate the D-035 tracker fixes). Compare scored results with Windows; if MPS
detections differ, report it.

**Step 1: Build Phase 5, memory and grounded chatbot**, exactly per `docs/PHASES.md`. SQLite in
WAL mode so the dashboard process reads while a run writes. The no-records path returns from
Python without calling any model. Fixture DB `tests/fixtures/wh026.db`. Fabrication tests:
nonexistent camera, empty time range, never-recorded type, "what happened after X".

**Step 2: Build Phase 6, real Verifier and correlation.** Replace connected components with the
recorded design: group simultaneous same-class observations across overlapping camera pairs
(0000/0001, 0002/0003) into one departure or arrival, then match departures to arrivals
one-to-one by transit plausibility, so chaining is impossible. Declare a disappearance after N
consecutive missed frames, not by track age. Real Verifier: supported / unsupported / uncertain per
claim, reasoning text never edited. Include the negative test (far cameras, impossible transit, no
link) and the wrong-claim Verifier test.

**Step 3: Open measurements.** I add the Gemini key. Then one keyed run (cloud latency,
`modelVersion` logged), the wifi-off fallback, and the three-way live table on this Mac (detector
p50/p99, frames dropped, VLM p50/p99). Thread sweep only if contention still matters here.
Objective: minimise frame drops while keeping local VLM p99 under 30 s.

**Step 4: The product front end** (section 6A).

**Step 5: The "How it works" visualizer** (section 6B).

**Step 6: Demo readiness and evaluation** (section 6C), plus `docs/EVALUATION.md` with a
Limitations section and both hardware profiles side by side, and README rewritten for macOS and
Windows.

Each step must leave a demoable state. If time runs short, Review Phase 2 must still have:
Steps 0, 1, 4 and a cut-down 5.

## 6. Front end: demo-ready product plus a separate visualizer

One Streamlit app, `st.navigation` with two clearly separate sections in the sidebar:
**Operations** (the product) and **How it works** (the visualizer). One dark theme in
`.streamlit/config.toml`, one accent colour, semantic colours for alert, tentative, verified
and "not measured", custom CSS in one file. Plotly for every chart.

### 6A. Operations (the product a reviewer uses)

1. **Command Centre**: 2x2 camera grid; live alert feed with priority badges; a **site map** from
   `calibration.json` (camera positions, headings, field-of-view wedges) with tracks projected
   through the homographies onto the ground plane and the worker_A hand-off as a dashed tentative
   path.
2. **Incident Explorer**: per-camera swimlane timeline (Plotly); click an event to seek its clip;
   incidents as ordered timelines with tentative links visibly marked.
3. **AI Chat**: `st.chat_message`; each answer shows retrieved rows, timestamps, cameras and
   evidence thumbnails with the clip at that time; suggested questions, including ones that must
   return "no records match".
4. **Agent Activity**: live agent status, routing decision log, per-hop latency waterfall.
5. **Performance**: per-camera FPS, fast-loop p50/p99, VLM latency by backend, queue depths,
   CPU/RAM, contention table, triage capacity, Windows vs Mac.
6. **Findings**: the four headline findings, each with its chart and source.

Live updates use `st.fragment(run_every=...)` polling SQLite. Every figure shows its source file
and run condition. "not measured" is styled, never hidden.

### 6B. How it works (the visualizer)

Purpose: anyone, including me, understands the whole system in a few minutes. **It is driven by a
real recorded run, not mock data.** Each chapter: one plain-language paragraph, one interactive
visual, the real message or row behind it, and the source file that implements it.

1. **Why this design**: an interactive calculator (cameras, fps, seconds per VLM call) showing
   why sending every frame to a VLM falls behind. Defaults come from our measurements; outputs are
   labelled "calculated", not "measured".
2. **The two loops**: an animated architecture diagram that replays the recorded bus log,
   time-scaled, with messages moving between the six agents, queues filling, and skips and drops
   shown. Play, pause, speed, scrub. Click an agent to see its job, its input and output messages
   (real JSON from the log), and its file.
3. **Perception**: one real frame through raw, YOLO boxes with confidences, ByteTrack ids across a
   filmstrip, then the SceneState JSON.
4. **Trigger**: track timelines per camera with each rule firing (appearance, disappearance, zone
   polygon, stationary dwell).
5. **Triage**: the funnel for the run (candidates, gated, coalesced, sent, answered), arrival
   against capacity, and the priority table.
6. **Reasoner and Verifier**: one real event: the frames sent, the prompt, the VLM reply, the
   claims, and the Verifier's verdict on each claim against the tracks.
7. **Memory and Chat**: a question, the structured query and SQL it becomes, the rows returned,
   how the answer is built, and the no-records path.
8. **Across cameras**: site map, transit window, the one-to-one match, and why it stays tentative.
9. **Edge vs cloud**: the contention result and the Windows vs Mac comparison.
10. **Follow one event**: a guided tour of person_B's zone entry through all seven hops, each step
    highlighting its agent, with the measured per-hop latency.

### 6C. Demo-ready means

- `python main.py doctor`: preflight check of data, weights, Ollama model, key present (never
  printed), database, ports. Plain pass or fail per line.
- One command, `python main.py demo`: launches the app with everything precomputed.
- **Replay is the default demo mode**: the recorded run goes through the real agents at 1x, so the
  demo depends on neither CPU load nor network. Live mode is a switch, and the screen says which
  mode is running.
- Works offline: cloud failure shows the fallback path, never an error.
- No stack traces on screen. Every page loads in under 2 s from precomputed data. Legible on a
  1920x1080 projector: large type, high contrast.
- Smoke test with Streamlit `AppTest` that opens every page and fails on any exception.
- `docs/DEMO_SCRIPT.md`: a 5-7 minute click path with what to say, plus likely reviewer
  questions and honest answers.

### 6D. Libraries and the video player

Plotly first. Propose any other library with a reason; it must be maintained and earn its place.
The animated architecture diagram will likely need a small custom component
(`st.components.v1.html` with SVG or D3) fed JSON from Python: plan it. `st.video` seeks in
whole seconds and burns boxes into pixels; evaluate a custom player (HTML5 video plus canvas)
that draws boxes and track ids from recorded SceneState JSON, with class toggles and click to
highlight a track. Recommend it or not, with the cost. If you believe Streamlit cannot reach this
bar, price a FastAPI + React alternative and ask before switching.

## 7. Things not to do

1. Do not rewrite working code. Extend it, and fix it only with a test that shows the bug.
2. Do not edit wh026.json, the scoring rule, or thresholds to improve a number.
3. Do not overwrite Windows measurements with Mac ones. Add, label, compare.
4. Do not put a hard-coded number on any screen, the visualizer included. Explanations use the
   recorded run; what-if calculators are labelled "calculated".
5. Do not let the chatbot or any page state a fact that is not in a stored row or report.
6. Do not present replay as live, or stepped results as realtime. Label the mode on screen.
7. Do not show percentages for event results. Do not call identity anything but tentative.
8. Do not add appearance-based re-identification.
9. Do not commit `.env`, keys, raw video, weights or databases (except the test fixture DB).
10. Do not download anything beyond Warehouse_026 and `yolo11n.pt` without asking.
11. Do not make the demo depend on the network or on the cloud key.
12. Do not add infrastructure outside the fixed stack without asking.

## 8. What I want back from plan mode

1. **Current state** in ten lines or fewer, including anything in the repo that contradicts this
   file.
2. **A code map for me**: each package and key file in one line, in the order I should read them
   to understand the system.
3. **The plan for Steps 0-6**: for each, files touched, tests added, what "done" looks like, the
   demoable state it leaves, and a rough effort estimate.
4. **Front-end plan**: a text wireframe of every Operations page and every visualizer chapter, the
   data source behind each visual, the library list, and your call on the custom video player.
5. **Demo plan**: what `doctor` checks, what `demo` precomputes, and an outline of DEMO_SCRIPT.md.
6. **Decisions you need from me**, numbered, each with your recommendation.
7. **Risks and cuts**: what is most likely to take twice as long, and what to cut first if Review
   Phase 2 arrives early, keeping the minimum in section 5.
