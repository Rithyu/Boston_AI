Phase Prompts — Multi-Agent Vision System
Nov 19, 2026 · @Aditi
Scoped to the 106 MB starter set: Warehouse_026, four real cameras, four hand-labelled events, no ground truth. Run one phase at a time.
Step zero — get the data
Neither the master prompt nor Phase 1 downloads anything. They both assume the files are already on disk, so do this first.
Easiest is to run it yourself, before you open Claude Code:
pip install huggingface_hub
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="nvidia/PhysicalAI-SmartSpaces",
    repo_type="dataset",
    local_dir="data/raw",
    allow_patterns=["MTMC_Tracking_2026/test/Warehouse_026/*"],
)
That lands exactly the path the prompts expect: data/raw/MTMC_Tracking_2026/test/Warehouse_026/. About 30 seconds on a decent connection.
If you'd rather Claude Code did it, give it this on its own, before the master prompt:
Fetch the dataset before we start. Do this and nothing else.

1. pip install huggingface_hub
2. Download only this subfolder of the Hugging Face dataset
   nvidia/PhysicalAI-SmartSpaces (repo_type is dataset):
   MTMC_Tracking_2026/test/Warehouse_026/
   into data/raw/ , using snapshot_download with allow_patterns. Do not
   download the rest of the repository under any circumstances: the full
   dataset is over 2 TB and pattern filtering is the only thing stopping
   that.
3. List what landed with file sizes. Confirm four mp4 files named
   Camera_0000 to Camera_0003 and a calibration.json are present, and
   report the total size. I expect about 106 MB.
4. Print the duration, resolution and frame rate of each mp4.

Write no application code. Do not create any other files.
Step 4 is worth having: you need the clip durations before you decide what 60-second window to cut, and if the clips turn out shorter than 60 seconds the Phase 1 prompt needs a different number.
I'd still watch the four clips yourself before Phase 2, because you're the one hand-labelling the events and you can't label what you haven't seen.
The master prompt
Paste this once, before Phase 0, as the very first thing in a fresh Claude Code session in your project folder. It replaces Part 4 of your original spec: same content where that was right, plus the data you actually have, the two things your spec left out, and the Windows details.
# Project: Real-time Multi-Agent Vision Intelligence System

## 1. Your role

Act as a senior AI systems engineer and software architect.

We are building a real-time multi-agent computer vision system in the
Cloud/Edge Systems domain, as a Level 1 MVP that runs on one Windows
laptop.

Prioritise modularity, correctness, testability and honest measurement
over producing code quickly. Do not implement the whole system in one
pass. Work in defined phases, verify each one, keep documentation current.

## 2. What the system does

Four camera feeds are monitored continuously. A fast loop detects and
tracks objects on every frame. A separate slow loop interprets selected
evidence using a vision language model. Six functional agents coordinate
perception, triggering, routing, reasoning, memory and verification.
Observations are correlated across cameras into incidents. A chatbot
answers natural-language questions from recorded events and their video
evidence. Inference is routed between a local model and a cloud model.

The central design constraint: VLM calls are slow and cost money, so the
system must spend them only where they are worth it. Every other design
decision follows from that one.

## 3. The data that actually exists

Four real cameras, 106 MB total, under
data/raw/MTMC_Tracking_2026/test/Warehouse_026/
  videos/Camera_0000.mp4 through videos/Camera_0003.mp4
  calibration.json

Source: NVIDIA PhysicalAI-SmartSpaces, CC BY-4.0, credit it in the docs.
The cameras are time synchronised by construction. calibration.json gives
per-camera position, orientation, intrinsics, extrinsics and homography.

There is NO ground truth for this scene. No ground_truth.json, no map.png.
I will hand-label exactly four events in data/annotations/wh026.json, one
per trigger mechanism: object appearance, zone entry, cross-camera
movement, stationary object.

Working set: first 60 seconds of each camera, 1280x720, 10 fps.

Consequences you must respect throughout:
- Four labelled events cannot support precision or recall. Report counts
  out of 4. Never a percentage.
- Tracking accuracy and correlation accuracy are unmeasurable on this
  scene. Write unmeasured rather than estimating a figure.
- Cross-camera identity is tentative everywhere, without exception.

Build and test against this set only. Do not design for a larger corpus
yet. But keep video loading and annotation loading behind interfaces, so
that MEVA clips and a ground-truth scene can be added later without
touching any agent.

## 4. Fixed technology stack

Python, OpenCV, a small YOLO model, ByteTrack, asyncio for orchestration,
asyncio queues for agent communication, Pydantic for message validation,
an Ollama-compatible local VLM, one configurable cloud VLM provider,
SQLite for memory, a bounded cache for short-term context, Streamlit for
the dashboard.

Do not introduce Kafka, Redis, Kubernetes, a vector database or any
distributed infrastructure. If you think one is genuinely needed, explain
why and wait for my answer rather than adding it.

Target platform is Windows. Use a virtual environment, document the
FFmpeg requirement, and configure everything through environment
variables.

## 5. The six agents

Separate modules, independently testable, each documented.

Perception: ingest frames, run YOLO, run ByteTrack, maintain per-camera
track ids, emit structured scene observations with timestamps, camera
ids, boxes, labels and confidences.

Trigger: detect meaningful change using configurable rules over movement,
stationary objects, zone entry and exit, object interaction and temporal
conditions. Support periodic keyframe inspection. Emit event candidates
with supporting evidence and the reason that fired.

Router: decide local inference, cloud inference or more evidence, based
on event complexity, confidence, latency, cost and backend availability.
Log every decision with its reason. Fall back when the cloud fails.

Reasoner: interpret selected frames and short sequences. Return
structured descriptions. Separate direct observation from inference.
Return uncertainty when evidence is insufficient. Support local and cloud
backends behind one common interface.

Memory: store events in SQLite with camera ids, timestamps, object ids,
descriptions, confidence and evidence references. Maintain rolling scene
summaries. Serve retrieval to the chatbot. Keep short-term memory bounded.

Verifier: check Reasoner claims against the detections, tracks,
timestamps and evidence that actually exist. Return supported,
unsupported or uncertain. Keep the original reasoning text and the
verification result as separate fields, and never edit the reasoning.

These are functional components, not six LLM instances. Use deterministic
Python wherever it will do the job.

## 6. Ten rules that are not negotiable

I will refer to these by number during review.

1. Six functional agents exist as separate modules with defined
   responsibilities.
2. The fast loop never waits for a VLM. It keeps processing frames
   independently, always.
3. Every inter-agent message uses a typed Pydantic schema carrying a
   message id, camera id, timestamp and source agent.
4. Every event retains references to the frames or clips supporting it.
5. The chatbot retrieves real records and real evidence. It never invents
   a historical observation. Enforce this structurally, in control flow,
   not by instructing the model not to.
6. Cross-camera identity matches are labelled tentative unless validated
   against ground truth with globally consistent object ids.
7. Local processing continues when the cloud API is unavailable.
8. Every latency and accuracy figure comes from actual execution. No
   hardcoded or placeholder metric reaches the dashboard or the docs. A
   metric that was not collected displays as not measured, never as zero.
9. Configuration comes from environment variables. No API key is ever
   committed, logged or printed.
10. Agents are independently testable and their interfaces documented.

One scope clarification: do not claim the system detects every possible
event. The Trigger combines generic visual-change detection, track-based
rules and periodic VLM inspection. The Reasoner interprets selected
evidence. That gives broad coverage without pretending detection is
guaranteed. Phrase all documentation accordingly.

## 7. Message schemas and the bus

Define Pydantic models for FrameObservation, ObjectDetection,
ObjectTrack, SceneState, EventCandidate, EventRecord, ReasoningRequest,
ReasoningResult, VerificationResult, AgentStatus, RoutingDecision,
ChatQuery and ChatResponse. Validate on construction and reject malformed
payloads. Use bounded queues, and define frame dropping, sampling and
backpressure behaviour explicitly rather than letting queues grow.

## 8. Ground truth and scoring, fixed in Phase 0

Before any trigger code exists, write data/annotations/schema.json
defining the labelled-event format, and docs/TESTING.md defining the
scoring rule. My original spec omitted both, and they are load-bearing:
detection delay and event precision cannot be computed without them.

Scoring rule: a predicted event is a hit when the type matches, at least
one camera id matches, and temporal IoU with the labelled interval is at
least 0.3. Each labelled event matches at most once; further predictions
against an already-matched event are false positives. Detection delay is
predicted start minus labelled start, reported as median and p99 over
matched events only.

## 9. Project structure

Propose and then implement something along these lines, documenting any
change you make and the reason for it:

vision_system/
  main.py
  config.py
  agents/          perception, trigger, router, reasoner, memory, verifier
  models/          messages.py, events.py, schemas.py
  infrastructure/  event_bus.py, video_manager.py, camera_manager.py
  services/        detector.py, tracker.py, vlm_service.py,
                   correlation_service.py, chatbot_service.py
  database/        repository.py
  dashboard/       app.py, pages/
  tests/           unit/, integration/, evaluation/
  data/            raw/, proc/, annotations/, scripts/
  docs/
  .env.example
  requirements.txt
  README.md

Keep ARCHITECTURE.md, AGENTS.md, EVENT_SCHEMA.md, TESTING.md,
DECISIONS.md and PROGRESS.md current under docs/. Update PROGRESS.md at
the end of every phase with what works, what does not, and what is next,
because you lose context between sessions and that file is how you
recover it.

## 10. How you must work

Do not generate the application now.

Your first response is an assessment, not code:

1. Inspect the repository and report what exists.
2. Propose the detailed architecture.
3. Identify technical risks and dependency choices, including whether a
   GPU is available on this machine and what that implies for the
   per-camera FPS target.
4. Produce a phased implementation plan.
5. Identify the interfaces and schemas that must be agreed before any
   parallel work begins.

Pay particular attention to the separation between the real-time fast
loop and the asynchronous reasoning loop.

Then stop and wait for my approval.

For every phase after that:
- Explain the implementation plan before writing code.
- Implement only that phase.
- Run the relevant tests.
- Report changed files, test results and outstanding issues.
- Show me the function signatures where new code meets existing code.
- Update the documentation.
- Recommend the next phase, then wait.

Never skip a failed test silently. Never report a feature as working
without a test that demonstrates it. If you cannot do something, say so
plainly rather than producing a stub that looks finished.

Begin with the assessment.
Two things to watch for in its first reply. If it starts writing agent code instead of an assessment, stop it and point at section 10. And if its architecture proposal has the Reasoner being called directly from the perception path, that's rule 2 broken before a line of code exists, so send it back.
The loop you repeat eight times
Same six steps every phase:
1.  Paste the phase prompt.
2.  Read the plan it gives back. Say yes or push back before it writes code.
3.  Let it implement and run its own tests.
4.  Run it yourself. Look at the output with your own eyes, not at its summary of the output.
5.  If anything failed, make it fix that before moving on. Never accept "mostly works."
6.  git commit. Then next phase.
Two rules that matter more than the prompts themselves.
Never let a failed test slide. Claude Code will sometimes report a phase complete with a test skipped or a warning buried in the output. That's how you reach Phase 6 and discover Phase 2 never worked. Ask directly: did every test pass, and if not, which ones didn't.
Check the interfaces, not the file count. The failure mode on a project this size isn't bad code, it's six modules that each look fine and don't fit together. After each phase, ask it to show you the function signatures where the new code touches the old code. That's where the mismatch hides.
One more thing. Claude Code loses context between sessions. Make it keep docs/PROGRESS.md updated at the end of every phase, with what works, what doesn't, and what's next. When you start a fresh session, tell it to read that file first.
Phase 0 — Architecture and contracts
What it does. Nothing visible. You're agreeing on the shape of things before any code depends on them: the message types, the event bus design, the annotation format, the database tables.
Why it has to be first. Six agents all talk through those shapes. Skip this and Claude Code invents a message format while building Perception, then a slightly different one while building Trigger, and you spend Phase 3 reconciling two guesses. Contracts are cheap now and expensive later.
The part your original spec missed: the annotation schema and the scoring rule. Insist on both here. Without them your Phase 2 tests have nothing to compare against.
Done when. docs/ARCHITECTURE.md exists, models/messages.py holds every schema and imports cleanly, data/annotations/schema.json is written. No video code yet.
Phase 0. Set up the engineering foundation. Implement no features yet.

1. Inspect the repository and list what exists.

2. Propose the final folder structure. Explain any change from my spec.

3. Define the six agent interfaces as abstract base classes with type
   hints and docstrings. No implementations.

4. Write models/messages.py with Pydantic models for: FrameObservation,
   ObjectDetection, ObjectTrack, SceneState, EventCandidate, EventRecord,
   ReasoningRequest, ReasoningResult, VerificationResult, AgentStatus,
   RoutingDecision, ChatQuery, ChatResponse. Every message carries
   message_id, camera_id, timestamp_unix, source_agent, and evidence
   references where applicable.

5. Design the asyncio event bus: bounded queues, explicit frame-drop and
   backpressure policy, and a hard rule that the perception loop never
   awaits a model call. Write this in docs/ARCHITECTURE.md.

6. Define the video ingestion architecture for four prerecorded cameras
   with one shared playback clock derived from t0_unix.

7. Define the local and cloud VLM interfaces as one abstract class.

8. Define the SQLite schema for events, tracks and evidence references.

9. Write data/annotations/schema.json: the ground-truth event format,
   with clip_set_id, site, t0_unix, duration_s, a cameras list (camera_id,
   video path, fps, world_xy, heading_deg, zones with polygons), an events
   list (event_id, type, source, camera_ids, t_start, t_end, object_ids,
   zone_id, severity), and an incidents list (incident_id, event_ids,
   same_object, identity_confidence).

10. Write docs/TESTING.md with the scoring rule: a predicted event is a
    hit when the type matches, at least one camera_id matches, and
    temporal IoU with the labelled interval is at least 0.3. Each
    ground-truth event matches at most once. Detection delay is predicted
    t_start minus labelled t_start, reported as median and p99 over
    matched events only.

11. Create docs/PROGRESS.md and docs/DECISIONS.md.

Pay particular attention to the separation between the real-time fast
loop and the asynchronous reasoning loop.

Stop and wait for my approval. Do not write any agent implementations.
Before you approve, check three things. Does schema.json exist. Are the fast loop and slow loop separate asyncio tasks with a queue between them. Does any agent interface have a synchronous VLM call in it. The third one is the easiest to get wrong and the most painful to fix.
Phase 1 — Four feeds and tracking
What it does. Video in, tracked objects out. Four independent asyncio tasks, one per camera. Each decodes frames, runs YOLO to find things, runs ByteTrack to keep the same ID on each thing as it moves, and emits SceneState messages.
Why it's the first real phase. Everything downstream reads from this. It's also where you find out whether your laptop can do this at all, which changes decisions in every later phase.
The trap. Anything in this loop that awaits a model call. One slow call and all four cameras stall. The loop reads frames and emits messages. That's all it does.
Done when. You watch annotated video on all four cameras with boxes and track IDs that stay stuck to the same person. And the measured FPS per camera is printed to the console, not estimated.
Phase 1. Multi-camera video ingestion and perception.

Data: data/raw/MTMC_Tracking_2026/test/Warehouse_026/videos/ has four
files, Camera_0000.mp4 to Camera_0003.mp4. calibration.json sits in the
parent folder. There are no ground truth labels for this scene.

1. Write data/scripts/transcode.py: take the first 60 seconds of each
   camera, scale to 1280x720, fix the rate at 10 fps, write to data/proc/.
   Keep the originals untouched. Use ffmpeg via subprocess.

2. Write infrastructure/camera_manager.py: parse calibration.json and
   expose per-camera id, world position, orientation, fps, frame size.

3. Write infrastructure/video_manager.py: one asyncio task per camera
   reading through OpenCV, with a shared playback clock so that frame n
   has timestamp t0_unix + n/fps. Four cameras advance together.

4. Write services/detector.py wrapping a small YOLO model. Confirm first
   whether ultralytics on this machine can do ByteTrack through a tracker
   config. If it can, use that and tell me, because it removes the need
   for a separate tracker module.

5. Write services/tracker.py only if step 4 showed it is needed.

6. Write agents/perception_agent.py emitting SceneState messages with
   timestamps, camera ids, boxes, class labels, confidences, track ids.
   Track ids are unique within a camera, not across cameras.

7. Write an annotated-video output mode: boxes, labels and track ids
   burned into an mp4 per camera, so I can check it by eye.

8. Instrument and print, per camera: decode FPS, inference FPS,
   end-to-end FPS, and p50 and p99 per-frame latency. Measured, not
   configured.

9. Report whether torch.cuda.is_available() is True on this machine, and
   the measured numbers for both CPU and GPU if both are possible.

The perception loop must never await a VLM or LLM call. No chatbot and no
dashboard work in this phase.

Write tests using short synthetic frame sequences so they run without the
real videos. Report test results, the measured FPS table, and wait.
That FPS table is your real decision point for the whole project. Four 720p streams with YOLO on a laptop CPU will likely land around 4 to 6 FPS each. If that's what you get, you have two options: drop to processing every second or third frame, or reduce to 640x360. Pick one and write it into docs/DECISIONS.md with the measured numbers beside it. That paragraph alone is worth marks in a review, because it shows a decision made from evidence.
Phase 2 — The Trigger
What it does. Turns the stream of boxes and track IDs into candidate events, using cheap rules only. No model calls. A track appeared. A box stopped moving. A track crossed a line you drew. That's the Trigger.
Why this comes before the agent framework. This is the most important component in the project and the hardest to tune. If you build the full six-agent bus first, you'll be adjusting a dwell-time threshold through five layers of abstraction and a restart each time. Build it standalone, tune it against your four events, then wrap it in Phase 3.
This is also where you label your data. You can't test a trigger without knowing what should fire. So the first part of this phase is you watching the four clips and writing wh026.json.
The trap. Hardcoding your four event types into the architecture. Your spec warns about this and it's a real risk: Claude Code will happily write if event_type == "zone_entry" in six places. Rules belong in a config file, loaded at startup.
Done when. You run it over the 60-second clips and all 4 of your labelled events fire, and you can see how many extra things fired that you didn't label.
Phase 2. Trigger Agent and configurable event discovery.

First, help me label ground truth. Write data/scripts/label_helper.py: a
small tool that plays a clip frame by frame, lets me step forward and
back, prints the current timestamp, and lets me record an event (type,
camera ids, t_start, t_end, object ids, zone) into a JSON file matching
data/annotations/schema.json. Also let me draw zone polygons by clicking,
and write them into the cameras section.

I will label exactly four events in data/annotations/wh026.json, one per
mechanism: object appearance, zone entry, cross-camera movement,
stationary object.

Then build the Trigger Agent:

1. Write a configurable rule system in config/triggers.yaml. Each rule
   has a name, a type, parameters and an enabled flag. Rules are data.
   No event type name appears as a literal anywhere in agent code.

2. Implement these rule types:
   - object_appeared / object_disappeared, with a minimum-frames filter
     so a one-frame detection blip does not fire
   - stationary_object, with a dwell threshold in seconds and a movement
     tolerance in pixels
   - zone_entry / zone_exit, point-in-polygon against the zones in the
     annotation file, using the bottom-centre of the box
   - scene_change, on a frame-difference metric with a threshold
   - temporal_sequence, composing two rules within a time window

3. Add a periodic keyframe rule: every N seconds, emit a candidate with
   reason periodic_inspection, regardless of activity. N configurable.

4. Emit EventCandidate messages with timestamp, camera id, trigger reason,
   the rule that fired, contributing track ids, and frame references.

5. Write the evaluation harness, tests/evaluation/score_events.py,
   implementing the scoring rule from docs/TESTING.md. It takes predicted
   events and data/annotations/wh026.json and reports hits, misses, false
   positives and detection delay.

6. Run it against my four labelled events. Report which fired, which did
   not, and every false positive with its reason.

The Trigger must never block the perception loop and must make no model
calls. Report results and wait.
When you look at the results, false positives are the interesting number, not the hits. Four hits out of four proves very little. But if the stationary rule fired forty times on a parked forklift, you've learned something real about your thresholds, and that's the conversation worth having before you build five more agents on top.
Phase 3 — Wire up the six agents
What it does. The plumbing. An event bus, bounded queues, agent startup and shutdown, status reporting, execution traces. Perception and Trigger already exist, so this phase gives them a home and adds the other four as stubs.
Why now and not earlier. You already have two real agents producing real messages, so the bus has actual traffic to carry. Build the bus first and you're designing for imaginary load, which is how you end up with an abstraction that fits nothing.
The trap. Stubs that aren't interface-real. A stub Reasoner that returns a bare string instead of a proper ReasoningResult means Phase 4 rewrites it and every caller. The stub should be a real implementation of the real interface that happens to return canned data.
Done when. One integration test takes a single event all the way from Perception through Trigger, Router, Reasoner, Memory and Verifier using stubs, and you can print the full execution trace. Agent status is queryable while it runs.
Phase 3. The six-agent orchestration layer.

1. Write infrastructure/event_bus.py: asyncio pub-sub with bounded
   queues per topic, the frame-drop and backpressure policy from
   docs/ARCHITECTURE.md, and structured logging of every message with
   message id, source agent, topic and timestamp.

2. Wire agents/perception_agent.py and agents/trigger_agent.py into it.

3. Implement the other four as real classes against the real interfaces,
   returning canned data:
   - router_agent: always picks local, logs a RoutingDecision with a
     reason string
   - reasoner_agent: returns a valid ReasoningResult with a fixed
     description and low confidence
   - memory_agent: writes to an in-memory dict, real method signatures
   - verifier_agent: returns a valid VerificationResult, always uncertain
   Every stub must be swappable later without changing a single caller.

4. Add an agent lifecycle: start, stop, health, and an AgentStatus
   message published on a timer. Any agent raising an exception logs it,
   publishes a degraded status, and does not take down the others.

5. Add execution tracing: given an event id, print the ordered list of
   agents that handled it with per-hop latency.

6. Write tests/integration/test_event_flow.py: feed one synthetic
   SceneState, assert the event reaches the Verifier, assert every
   message validated against its Pydantic model, assert the perception
   task never blocked for longer than one frame interval.

7. Write a test that fills a bounded queue past capacity and asserts the
   drop policy behaves as documented rather than growing without limit.

No VLM calls, no database, no dashboard in this phase.

Show me the function signatures where Phase 3 code touches Phase 1 and
Phase 2 code. Report results and wait.
Step 7 is the one people skip. An unbounded queue looks fine for sixty seconds of video and quietly eats all your memory on a long run. Your spec asks for bounded queues, so make it prove they're bounded.
Phase 4 — VLM and routing
What it does. Replaces the Reasoner stub with real vision model calls. A local model through Ollama, a cloud model through an API, both behind one interface so callers can't tell which ran. The Router picks between them and logs why.
What "routing" actually means here. When the Trigger fires, something has to decide: is this simple enough for the small local model, or does it need the expensive cloud one? That decision is the Cloud/Edge content of your whole project. Base it on event complexity, trigger confidence, how many frames are involved, and whether the cloud is even reachable.
Do this before anything else in the phase: write the mocked tests. If every test run costs API money, you'll test less, and testing less on the component that calls paid APIs is exactly backwards.
The trap. Sending every frame. Your spec says never do this and it's worth repeating in the prompt, because the easy implementation is a loop over frames.
Done when. A triggered event produces a real description from a real model. Routing decisions are logged with reason and latency. You turn off your wifi and the fast loop keeps running while the Router logs cloud failures and falls back.
Phase 4. Visual reasoning and local/cloud routing.

1. Write services/vlm_service.py: one abstract VLMBackend with a method
   taking a list of frames plus a prompt and returning a structured
   result. Two implementations, OllamaBackend and CloudBackend. Callers
   depend only on the abstract class.

2. Write tests first. MockVLMBackend returns canned responses with
   configurable latency and a configurable failure mode. Every routing
   and reasoning test uses the mock. No test may make a paid API call.

3. Integrate a small Ollama-compatible vision model. Tell me which model
   and how much disk and RAM it needs before downloading it.

4. Integrate one configurable cloud provider, keys from environment
   variables only, read through config.py. Write .env.example. No key
   ever appears in code, logs or git.

5. Implement frame selection: given an EventCandidate, choose at most N
   keyframes from its time window. Never pass a whole clip. Make N and
   the selection strategy configurable and document the default.

6. Implement Router logic on: number of tracks involved, trigger
   confidence, event type, whether the local model already returned low
   confidence, measured recent latency per backend, and backend
   availability. Log a RoutingDecision with the backend chosen, the
   reason, request timestamp, latency, success or failure, and estimated
   token or image usage where the provider reports it.

7. Implement fallback: if cloud fails or times out, retry once, then fall
   back to local, then record the event with a reasoning_unavailable
   marker. Perception and event recording continue regardless.

8. Produce ReasoningResult with the description, a confidence value, an
   explicit separation between what was directly observed and what was
   inferred, evidence frame references, and an uncertainty field set when
   the evidence was not enough.

9. Write a test that simulates total cloud unavailability for the full
   60-second run and asserts the pipeline completes with events recorded.

Benchmark real model latency separately, once, and record it in
docs/DECISIONS.md. Do not put benchmark numbers in any test assertion.

Report results and wait.
Step 3 matters more than it looks. A vision model that needs 8 GB of RAM will make your laptop unusable while four video streams are decoding. Ask for the number before it downloads anything, and if it's too big, the honest answer is that local reasoning runs on a reduced camera count during demos. Write that in DECISIONS.md rather than pretending.
Phase 5 — Memory and chatbot
What it does. Events go into SQLite with pointers to the frames that prove them. Then a chatbot reads that database and answers questions in plain English.
This is your strongest demo feature, so it's worth doing properly rather than quickly.
The one thing that can ruin it. The chatbot inventing events. An LLM asked "did anyone enter the restricted area?" will produce a confident, fluent, completely fabricated answer if you let it. You cannot fix this with a prompt telling it not to. You fix it structurally: retrieve from SQLite first, pass only the retrieved rows to the LLM, and let the LLM do nothing but phrase what it was handed. If retrieval returns nothing, the answer is "no records match," generated in Python before the LLM is involved at all.
Test it by asking about things that didn't happen. That's the test that catches fabrication. Ask about camera 7 when you have four cameras. Ask about yesterday when you have 60 seconds of footage.
Done when. You ask "what happened on camera 2?" and get back real rows with real timestamps and a clip reference you can open. And you ask about a nonexistent camera and it says so.
Phase 5. Persistent memory and the video intelligence chatbot.

Memory:

1. Write database/repository.py implementing the SQLite schema from
   Phase 0. Index on camera_id and on timestamp, because every chatbot
   query filters on one or both.

2. Store per event: camera id, t_start, t_end, type, trigger reason,
   track ids, the reasoning description, confidence, the verification
   result, and evidence references as file paths plus frame numbers.

3. Implement retrieval by time range, by camera, by event type, by track
   id, and a combination of those. Plain parameterised SQL.

4. Implement a rolling scene summary per camera: a short text state
   updated as events arrive, bounded in length.

5. Implement a bounded short-term cache for recent events, with an
   explicit size limit and an eviction rule.

6. Build a fixed test fixture: run the full pipeline once over the
   60-second clips, save the resulting database to
   tests/fixtures/wh026.db, and commit it. Chatbot tests run against
   that fixture and must not need the video pipeline.

Chatbot:

7. Write services/chatbot_service.py with this strict order:
   a. parse the question into a structured query (time range, cameras,
      event types, track ids)
   b. run that query against SQLite
   c. if zero rows, return a no-records answer built in Python. Do not
      call the LLM.
   d. if rows, pass only those rows to the LLM and ask it to phrase them
   e. attach timestamps, camera ids and evidence paths to the answer

8. The LLM must never be the source of a fact. It only rephrases rows it
   was given. Make this structural, not a prompt instruction.

9. Call the Reasoner only when the question needs visual interpretation
   that is not already in the database, and route it through the
   Verifier before presenting any consequential conclusion.

10. Write tests/test_chatbot.py against the fixture, covering:
    - a question with matching records
    - a question about a camera that does not exist
    - a question about a time range with no events
    - a question about an event type never recorded
    - a temporal question (what happened after X)
    In the last four cases, assert the answer states that evidence is
    insufficient and contains no invented event.

Report results and wait.
Step 7c is the whole design in one line. Most fabrication happens on the empty-result path, because that's when the LLM has nothing to work with and fills the gap. Return that answer from Python and the failure mode disappears.
Phase 6 — Cross-camera correlation and the Verifier
What it does. Links observations across cameras into one incident, using time and the camera geometry from calibration.json. And makes the Verifier real instead of a stub.
How correlation actually works here. You can't match people by appearance without a trained re-identification model. What you can do is reason about space and time. Camera 0 sits at a known position facing a known direction. Camera 2 sits elsewhere. If a track leaves camera 0 heading toward camera 2's area, and a new track appears on camera 2 a plausible number of seconds later, those two are probably the same person. "Probably" is the key word, and your system has to say it.
Your event 3 is the test case. The one where someone walks from camera A to camera B. You labelled it, so you know the answer.
Be honest about what you can measure. Warehouse_026 has no ground truth, so you have exactly one labelled cross-camera case. One case cannot give you a correlation accuracy figure. You verify it by eye and you say so in the report. When you want real numbers, pull a train scene that ships ground_truth.json with globally consistent object IDs.
Phase 6. Cross-camera correlation and evidence verification.

1. Load camera position and orientation from calibration.json into the
   camera registry. Compute, for each pair of cameras, whether their
   view areas overlap and the approximate walking time between their
   coverage areas at 1.4 m/s.

2. Write services/correlation_service.py. For a track that disappears on
   camera A, look for tracks appearing on camera B within the plausible
   transit window. Score each candidate on: time gap against the expected
   transit time, exit direction against camera B's position, and object
   class agreement.

3. Every cross-camera link carries identity_confidence of tentative or
   certain. Set certain only when ground truth supplies globally
   consistent object ids. For Warehouse_026 that never happens, so every
   link here is tentative. Make this a hard constraint in code, not a
   convention.

4. Build incidents: group correlated events into one incident with an
   ordered timeline of observations, each tagged with its camera and
   timestamp. One incident, several observations.

5. Make the Verifier real. Given a ReasoningResult, check each claim
   against the detections, tracks, timestamps and evidence that actually
   exist. Return supported, unsupported or uncertain per claim. Keep the
   original reasoning text and the verification result as separate
   fields. Never edit the reasoning text.

6. The Verifier must reject any claim that two observations are the same
   person when identity_confidence is tentative. It may report them as a
   possible match.

7. Write tests/integration/test_correlation.py against my labelled
   cross-camera event: assert the two observations are linked into one
   incident, assert the link is tentative, assert the timeline order is
   correct.

8. Write a negative test: two tracks on cameras whose coverage areas are
   far apart with a time gap too short for the transit. Assert no link.

9. Write a Verifier test with a deliberately wrong ReasoningResult,
   claiming an object that no track supports. Assert it comes back
   unsupported.

Do not implement appearance-based re-identification and do not claim
person re-identification anywhere in the output or the docs.

Report results and wait.
Step 8, the negative test, is the one that proves the correlation logic is doing real work. Without it, a service that links everything to everything passes step 7 perfectly.
Phase 7 — Dashboard and evaluation report
What it does. The Streamlit dashboard with five sections, plus the evaluation that turns everything into numbers you can defend.
The trap, and it's the one your own spec warns about hardest. A dashboard that hides missing features behind a polished interface. If you never measured GPU utilisation, the panel says "not measured," not 0%. If cloud cost tracking isn't wired up, it says so. A reviewer who finds one fabricated number stops trusting all of them, and they will click on things.
Done when. You run one script and the whole demo plays start to finish without you touching anything. Every number on screen traces back to a measurement.
Phase 7. Streamlit dashboard and final integration.

Five sections:

1. Command Centre: four camera feeds with detection boxes and track ids
   overlaid, plus a live list of event alerts as they fire.

2. AI Chat: the chatbot, with each answer showing the retrieved records,
   their timestamps and camera ids, and a playable clip for the evidence
   behind each claim.

3. Incident Explorer: incidents as timelines, each observation tagged
   with camera and time, tentative links visibly marked as tentative,
   and the evidence clip for each observation.

4. Agent Activity: live agent statuses, the message log, per-event
   execution traces with per-hop latency, and the routing decision log
   with backend, reason and latency per decision.

5. Performance: per-camera FPS, fast-loop p50 and p99 latency, VLM
   latency by backend, queue depths, CPU and RAM, GPU if available,
   VLM invocation count, and estimated cloud spend.

Hard requirement: every metric comes from a real measurement taken at
runtime. Any metric not actually collected displays the text
"not measured" and never a number. No placeholder values anywhere, and
no default zeros that could be mistaken for a measurement.

Then the evaluation:

6. Write tests/evaluation/run_evaluation.py: run the full pipeline over
   the 60-second four-camera set, score events against
   data/annotations/wh026.json using the rule in docs/TESTING.md, and
   write docs/EVALUATION.md containing:
   - events detected, as a count out of 4, never a percentage
   - every false positive with its trigger reason
   - detection delay per matched event in seconds
   - measured FPS per camera and fast-loop p50 and p99
   - VLM calls made, split by backend, with latency
   - estimated cloud spend for the run
   - peak RAM and database size
   - a section titled Limitations, stating plainly: four labelled events
     is too few for precision and recall, Warehouse_026 ships no ground
     truth so tracking accuracy and correlation accuracy are unmeasured,
     and cross-camera identity is tentative throughout

7. Write data/scripts/run_demo.py: one command, from raw video to a
   running dashboard with the database populated. Document it in
   README.md with Windows setup instructions, the venv steps, the ffmpeg
   requirement, and the environment variables needed.

8. Run the whole thing end to end. Report what works, what is
   incomplete, and the measured numbers.

Do not claim any capability the tests do not demonstrate.
That Limitations section is not a weakness in the submission. Writing down exactly what your numbers do and don't support is the difference between a student project and an engineering one, and it's the part a reviewer from a CoE will actually respect. It also protects you: nobody can accuse you of overclaiming something you already wrote down.
When to scale up
The 106 MB set is right for building. It's wrong for your final report, because four hand-labelled events and no ground truth can't produce a defensible number. Scale up once the pipeline runs end to end, which means after Phase 5 or Phase 6.
What each addition buys you, in the order I'd add them:
First, a train scene with ground truth. Pull one Warehouse_0NN train scene from MTMC_Tracking_2025, four cameras, roughly 1 to 2 GB. It ships ground_truth.json with object IDs consistent across cameras. That turns Phase 6 from "it worked on my one example" into a measured correlation accuracy, and it gives you tracking accuracy you can report. This is the highest-value upgrade and it's small.
Second, MEVA clips for real event labels. Around 30 clips, 5 to 8 GB, with temporal annotations across 37 activity types on real surveillance footage. This is what turns your four events into an event precision and recall you can put in the report. Use the filename-prefix trick in the dataset plan to find windows covered by four cameras at once.
Third, nothing. VIRAT and the deferred datasets are genuinely optional. Note them in docs/DECISIONS.md as considered and skipped, with the reason, and move on.
The code change when you scale up should be close to zero. That's what the dataset loader interface in Phase 1 is for. If adding MEVA means editing an agent, the interface was wrong, and that's worth fixing before you add the data rather than after.
One scheduling note. Each phase here is a real chunk of work, and Phases 4 and 5 are the two that tend to take twice as long as expected: Phase 4 because model setup always has a surprise in it, Phase 5 because getting the chatbot to refuse to make things up takes more iterations than it sounds like. Don't plan them back to back in the same week.