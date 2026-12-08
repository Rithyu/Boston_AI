# Demo script (Review Phase 2, 5-7 minutes)

**Before the reviewers arrive** (5 minutes ahead, from a standalone terminal):
```bash
.venv/bin/python main.py demo
```
`demo` runs `doctor` first and stops on any FAIL. The expected result is all PASS except the cloud key (WARN: there is
no key, D-052). It then makes a fresh session copy of the demo database and opens the app at
http://127.0.0.1:8501. Turn wifi off if you want to show that nothing needs the network. Pick **Light** or **Dark** in the top
bar to suit the room (light is easier to read on most projectors), and tick **Projector** (larger text, no animation). Do not press **Run live** during the demo: it writes a new live report,
which changes the Scoreboard.

Say every number off the screen; never from memory. If a screen says "not measured", say "not measured".

---

### 0:00 Problem and constraint (How it works → 01 Why)
- Click: **How it works**, chapter **01 Why**.
- Say: "Four warehouse cameras, one laptop, no GPU server. A vision-language model can describe a scene, but on
  this hardware one call takes seconds, so it cannot look at every frame. The design question is which events get
  the model's time."
- Point at the calculator. It is labelled **CALCULATED**: its inputs are the measured model latency and the frame
  rate, and its result is arithmetic, not a measurement.

### 0:45 The floor in replay (Floor)
- Click: **Floor**, then **Play replay**.
- Point at the mode badge in the top bar: **REALTIME REPLAY · RUNNING**, plus the machine, **uncontrolled**, and the
  model, and the **Detector**: `yoloe-11s-wh026.pt`. Say: "This is a replay of a recorded scene, not a live feed. The detector's output was recorded; the six
  agents run for real at 1x; the model's answers are played back from the recording, so the demo needs no model and
  no network."
- Point at the 2×2 player: boxes labelled **person**, **stack of boxes**, **pallet**, **forklift**, **mobile robot** (an
  open-vocabulary detector with this vocabulary baked in, D-065), each person box with its floor-plane id, for example
  **G3 · person 18**. Say: "G3 is one track on the floor plane, followed across the cameras that see it. It is
  tentative: joined by position, never by appearance." Then the alert rail filling up.
- Optional: **Map** shows the G tracks as lines on the floor with the cameras' positions. Switch off **Incident
  links** to see the tracks clearly.
- Read the hero sentence: how many recorded answers were used and how many requests had **no recorded answer**.
  Say: "A request the recording never answered is skipped and counted, never invented."

### 1:45 Alert → incident (Incidents)
- Click an alert in the rail to open the event: type, camera, the model's answer verbatim, the **replayed wait**
  (not a model latency), and the Verifier's verdict per claim. Say: "The Verifier checks each claim against the
  tracks, using the detector's own class names. A person count can be checked; 'three boxes' is not a count of
  'stacks of boxes', so a claim like that stays uncertain."
- Click: **Incidents**. Open a **person** card (departure on one camera, arrival on another).
- Point at **TENTATIVE**. Say: "This link comes from timing, zone and ground-plane distance, read from the rationale:
  gap, distance, implied speed. There is no appearance re-identification, so every cross-camera identity is
  tentative." Point at the G chips: the floor-plane tracks the incident's events belong to.

### 2:45 Ask (Ask)
- Click: **Ask**, then the suggestion **What happened on camera 2?** Open **How it was answered**: the parsed
  question, the SQL, the rows. Say: "The chatbot only states what is in a stored row."
- Click **What happened on camera 7?** Point at the answer saying no row matches, and the chip **no model called**. Say: "There is no camera 7.
  It answers from the database or says there is nothing; it does not guess."

### 3:30 How the two loops work (How it works → 02 and 10)
- Click: chapter **02 Two loops**. Say: "The fast loop detects and tracks every frame; the slow loop spends the model
  only on events the Router picks. They never block each other."
- Click: chapter **10 Follow**. Step through one event from detection to Trigger, Router, Reasoner, Verifier and
  Memory, with the time since the previous hop from the stored trace rows. Say that a hop's time includes any wait in a queue.

### 4:30 Scoreboard (Scoreboard)
- **Findings**, finding 1: "The detector and the local model compete for the hardware. Two uncontrolled sets of runs
  disagree on whether the CPU or the GPU detector is better, so that is open until the controlled runs."
- Finding 2 (triage): "Urgent events get the model's time." Read the P1 / P3 / P5 counts off the chart.
- **Speed**: Mac next to Windows. Say: "Windows figures are from the Windows laptop's own reports, cited by decision
  number. Mac numbers are added, never written over Windows numbers."
- **Accuracy**: the chips name the report and its detector (`yoloe-11s-wh026.pt`). Counts per type: read one row
  aloud, for example zone_entry. Then the cross-camera hand-off: "1 of 1 under the strict rule; all four camera
  segments pass. With the previous detector, YOLO11n, it was 0 of 1; the rule and the answer key did not change, the
  detector did." The YOLO11n figures stay in `docs/EVALUATION.md` next to these.

### 5:30 Limitations (say, no click needed; or open `docs/EVALUATION.md` section 6)
- Every run so far is uncontrolled; the controlled runs are the owner's next step.
- One 60 s scene, one run per configuration: counts, not rates.
- With YOLO11n the hand-off and one appearance on Camera_0002 were missed; YOLOE finds both. Nothing was tuned to the
  key. YOLOE costs more per frame (p50 71.7 ms against 29.9 ms per batch of 4 on MPS).
- One stationary match is probably the wrong person: the scorer does not check identity (D-066).
- The local model is slow and sometimes loops; there is no cloud key, so the cloud path is untested.
- The replay only contains the answers that were recorded.

End at about 6:00. Keep a minute for questions.

---

## Likely reviewer questions, honest answers

**Why counts and not percentages?** One 60 s scene with a handful of labelled events. "3 of 3" tells you the sample
size; "100 %" hides it.

**Why only recall on most types, and precision only on zone_entry?** The answer key is exhaustive only for zone
entries. For the other types it labels some events, not all, so an unmatched prediction may be real. Those are
reported as "not in the answer key", not as false positives.

**Why is identity tentative?** Links across cameras come from time, zone and ground-plane distance. There is no
appearance re-identification, so the system can say "probably the same person", never "the same person".

**Why does the local model give prose / uncertain answers?** It is a 4B model on a laptop. In JSON mode gemma3:4b
gives structured claims most of the time. The Verifier checks a claim only against the detector's own classes (person,
stack of boxes, pallet, forklift, mobile robot); a claim in other words, such as a count of boxes, cannot be checked
and stays uncertain. That is the Verifier doing its job, not a failure to hide.

**What is controlled vs uncontrolled?** A controlled run is started by the owner from a standalone terminal with no
browser or IDE open, on mains, with the machine's condition recorded. Every run shown today was started by the
coding assistant with the IDE open, so it is uncontrolled and the screen says so.

**Why was the Camera_0002 miss not fixed?** Fixing it would mean moving a threshold to recover one labelled event,
which is fitting to the answer key. A diagnosed miss is worth more than an engineered hit.

**Is this live?** No. The badge says REALTIME REPLAY. LIVE exists (video files at 1x through YOLO and the local
model), but it needs Ollama, depends on machine load, and writes a new report; the replay is what is shown.

**What did the cloud cost?** Nothing was spent and nothing is estimated: there is no cloud key (D-052).

**What happens if the model is down?** The Router records the backend as unavailable and skips with a reason; the
fast loop keeps running. In the replay, an unrecorded request is skipped the same way.
