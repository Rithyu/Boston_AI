# Demo script (Review Phase 2, 5-7 minutes)

**Before the reviewers arrive** (5 minutes ahead, from a standalone terminal):
```bash
.venv/bin/python main.py demo
```
`demo` runs `doctor` first and stops on any FAIL. The expected result is all PASS except the cloud key (WARN: there is
no key, D-052). It then makes a fresh session copy of the demo database and opens the app at
http://127.0.0.1:8501. Turn wifi off if you want to show that nothing needs the network. Tick **Projector** in the top
bar (it turns off scanlines and blinking). Do not press LIVE during the demo: it writes a new live report,
which changes the Scoreboard.

Say every number off the screen; never from memory. If a screen says "not measured", say "not measured".

---

### 0:00 Problem and constraint (HOW IT WORKS → 01 WHY)
- Click: **HOW IT WORKS**, chapter **01 WHY**.
- Say: "Four warehouse cameras, one laptop, no GPU server. A vision-language model can describe a scene, but on
  this hardware one call takes seconds, so it cannot look at every frame. The design question is which events get
  the model's time."
- Point at the calculator. It is labelled **CALCULATED**: its inputs are the measured model latency and the frame
  rate, and its result is arithmetic, not a measurement.

### 0:45 The floor in replay (FLOOR)
- Click: **FLOOR**, then **▶ PLAY REPLAY**.
- Point at the mode badge in the top bar: **REALTIME REPLAY · RUNNING**, plus the machine, **uncontrolled**, and the
  model. Say: "This is a replay of a recorded scene, not a live feed. The detector's output was recorded; the six
  agents run for real at 1x; the model's answers are played back from the recording, so the demo needs no model and
  no network."
- Point at the 2×2 player (boxes and track ids from stored rows) and the alert rail filling up.
- Read the hero sentence: how many recorded answers were used and how many requests had **no recorded answer**.
  Say: "A request the recording never answered is skipped and counted, never invented."

### 1:45 Alert → incident (INCIDENTS)
- Click an alert in the rail to open the event: type, camera, the model's answer verbatim, the **replayed wait**
  (not a model latency), and the Verifier's verdict per claim. Say: "The Verifier checks each claim against the
  tracks. A person count can be checked; a forklift cannot, because the detector does not know forklifts, so that
  claim stays uncertain."
- Click: **INCIDENTS**. Open a **person** card (departure on one camera, arrival on another).
- Point at **TENTATIVE**. Say: "This link comes from timing, zone and ground-plane distance, read from the rationale:
  gap, distance, implied speed. There is no appearance re-identification, so every cross-camera identity is
  tentative."

### 2:45 Ask (ASK)
- Click: **ASK**, then the suggestion **What happened on camera 2?** Open **How it was answered**: the parsed
  question, the SQL, the rows. Say: "The chatbot only states what is in a stored row."
- Click **What happened on camera 7?** Point at the answer saying no row matches, and the chip **no model called**. Say: "There is no camera 7.
  It answers from the database or says there is nothing; it does not guess."

### 3:30 How the two loops work (HOW IT WORKS → 02 and 10)
- Click: chapter **02 TWO LOOPS**. Say: "The fast loop detects and tracks every frame; the slow loop spends the model
  only on events the Router picks. They never block each other."
- Click: chapter **10 FOLLOW**. Step through one event from detection to Trigger, Router, Reasoner, Verifier and
  Memory, with the time since the previous hop from the stored trace rows. Say that a hop's time includes any wait in a queue.

### 4:30 Scoreboard (SCOREBOARD)
- **FINDINGS**, finding 1: "The detector and the local model compete for the hardware. Two uncontrolled sets of runs
  disagree on whether the CPU or the GPU detector is better, so that is open until the controlled runs."
- Finding 2 (triage): "Urgent events get the model's time." Read the P1 / P3 / P5 counts off the chart.
- **SPEED**: Mac next to Windows. Say: "Windows figures are from the Windows laptop's own reports, cited by decision
  number. Mac numbers are added, never written over Windows numbers."
- **ACCURACY**: counts per type. Read one row aloud, for example zone_entry. Then the cross-camera hand-off:
  "0 of 1 under the strict rule; one of four camera segments passes."

### 5:30 Limitations (say, no click needed; or open `docs/EVALUATION.md` section 6)
- Every run so far is uncontrolled; the controlled runs are the owner's next step.
- One 60 s scene, one run per configuration: counts, not rates.
- The labelled hand-off is missed, and one appearance on Camera_0002 is missed. Neither was tuned away.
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
gives structured claims most of the time, but the detector can only check person counts; claims about boxes, pallets
or forklifts cannot be checked and stay uncertain. That is the Verifier doing its job, not a failure to hide.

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
