# Evaluation (Review Phase 2)

Every figure below comes from a stored report in `data/proc/reports/` or a stored row in `data/proc/demo/demo.db`,
named next to it. Every run on this page is **uncontrolled** (started by the coding assistant, with a browser and IDE
open, TESTING.md 4a). Controlled runs are launched by the owner with `data/scripts/controlled_runs.sh`; none exists
yet, so no figure here is a benchmark. Counts, never percentages. A figure that was not measured says so.

Machines:
- **Mac**: Apple M4 (Mac16,12), 16 GB, macOS 27.0, Python 3.12.16, torch 2.15.0, Ollama 0.40.6 (VLM on Metal), mains.
- **Windows**: Ryzen 7 7735U, CPU only, Windows 11. Its reports are on that laptop, not on this machine; Windows
  figures are quoted from the decision rows that recorded them (D-031, D-044), never re-typed from memory.

Models: YOLO11n (`yolo11n.pt`, SHA-256 `0ebbc80d…44ee1`) for sections marked so, and from Step 7 YOLOE-11s
(`yoloe-11s-wh026.pt`, D-065) where named; imgsz 640, conf 0.25, ByteTrack. Local VLMs through
Ollama: `gemma3:4b` (this Mac's choice, D-055), `qwen2.5vl:3b` (fallback, D-053), `moondream:1.8b` (the `config.py`
default, used on Windows). Cloud: none (no key, D-052).

Data: Warehouse_026, four synchronised cameras, 60 s at 5 fps = 300 frames per camera, 1,200 frames per run.

## 1. Accuracy against the answer key (stepped, offline Trigger)

Reports `score_stepped_cpu_20261207-215334_20261207-215427_one_to_one.json` and
`score_stepped_mps_20261207-215407_20261207-215428_one_to_one.json`. **The CPU and MPS scores are identical**
(same detections to 4e-4 px, same track ids, PROGRESS Step 2). Mode: stepped. Answer key `data/annotations/wh026.json`,
unchanged.

| Event type | Key exhaustive? | Labelled observations found | Predictions not in the answer key | Delay median (definition) |
|---|---|---|---|---|
| object_appearance | no | 1 of 2 (missed `ev_appear_cam2_worker`) | 24 of 25 | 0.2 s (start − label start) |
| object_disappearance | no | 2 of 2 | 32 of 34 | 0.3 s (start − label start) |
| stationary_object | no | 5 of 5 | 20 of 25 | 5.2 s (alert − label start) |
| zone_entry | **yes** | 3 of 3; precision 3 of 3 | 0 | 0.0 s |
| zone_exit | not labelled | n/a | 3 predictions of an unlabelled type | n/a |

Recall is reported only on the non-exhaustive types and precision only on `zone_entry`. The 24/32/20 unmatched
predictions are real detections the key does not label; they are **not** false positives.

**The miss.** `ev_appear_cam2_worker` (Camera_0002) is not detected as an appearance. It was diagnosed and left as a
miss (a diagnosed 0/1 beats an engineered 1/1): fixing it would mean moving a threshold to recover one event.

**Cross-camera incident** `inc_worker_handoff` (one-to-one correlation, the same report): **0 of 1**. Per camera,
the tIoU of the predicted segment against the label: Camera_0000 0.0 (fail), Camera_0001 0.1765 (fail),
Camera_0002 0.0 (fail), Camera_0003 0.3333 (pass). 7 predicted incidents are not in the answer key. Identity across
cameras is **TENTATIVE** in every row: there is no appearance re-identification.

### 1b. YOLOE-11s with the warehouse vocabulary (Step 7, D-065, D-066)

Recordings `stepped_cpu_20261208-120420` and `stepped_mps_20261208-120354` (Mac, stepped, uncontrolled), detector
`yoloe-11s-wh026.pt` (SHA-256 `678b737f…177ea`; vocabulary person, stack of boxes, pallet, forklift, mobile robot),
imgsz 640, conf 0.25, ByteTrack. Reports `score_stepped_{cpu_20261208-120420_20261208-120600,mps_20261208-120354_20261208-120539}_one_to_one.json`
and `…_ground.json`. **CPU and MPS scores are identical.** The YOLO11n rows above stay as they are.

| Event type | Key exhaustive? | Labelled observations found | Predictions not in the answer key | Delay median (definition) |
|---|---|---|---|---|
| object_appearance | no | 2 of 2 (`ev_appear_cam2_worker` now found) | 28 of 30 | 0.3 s (start − label start) |
| object_disappearance | no | 2 of 2 | 34 of 36 | 1.1 s (start − label start) |
| stationary_object | no | 5 of 5 (one likely wrong-person match, D-066) | 32 of 37 | 5.2 s (alert − label start) |
| zone_entry | **yes** | 3 of 3; precision 3 of 3 | 0 | 0.0 s |
| zone_exit | not labelled | n/a | 4 predictions of an unlabelled type | n/a |

**Cross-camera incident** `inc_worker_handoff`, strict rule unchanged:
- one-to-one correlation: **1 of 1**, all 4 cameras pass (tIoU 0.47 / 0.43 / 0.54 / 1.00); 15 predicted incidents
  not in the answer key;
- floor-plane tracks (`correlate --method ground`, gates 0.75 m, D-066): **1 of 1**, the same 4 cameras pass;
  2 predicted incidents not in the answer key.

Identity is **TENTATIVE** in both. What changed: the detector, nothing in the Trigger, the scoring rule or the key.

**Identity on labelled subjects** (`main.py identity`, reports `identity_stepped_{cpu_20261208-120420_20261208-120600,mps_20261208-120354_20261208-120539}.json`,
identical on CPU and MPS; evaluation only, the key is read and nothing is set from it): of the labelled events the
scorer matched, worker_A 5 of 5 in one global id (G3); person_B 1 of 1 (G5); person_D 1 of 1 (G11); person_C 2 of 5
in one global id, spread over G1, G5 and G6. G5 holds person_B and person_C: the scorer matches by time and camera,
not identity, and credits person_C's stationary label on Camera_0002 to person_B standing still there (D-066).

**Detections per class** (YOLOE MPS run, 300 frames per camera): Camera_0000 stack of boxes 688, person 382,
forklift 15, mobile robot 13; Camera_0001 stack of boxes 1,590, person 348; Camera_0002 person 556; Camera_0003
stack of boxes 1,296, person 352. No suitcase, laptop or skateboard (YOLO11n: 449 suitcase on Camera_0000, 238
laptop on Camera_0003). Person detections with YOLO11n: 269 / 327 / 443 / 316.

**Track churn** (person ids per camera / ids shorter than 1 s, `churn_*` reports): YOLO11n 5 fps 5/4/8/4 and
1/1/2/0; YOLOE 5 fps 7/4/12/7 and 2/0/0/1; YOLOE 10 fps 10/5/11/10 and 4/1/0/4, so 5 fps is kept (D-068). YOLOE
finds more people, and more of them for short spans, which the floor-plane tracker joins: 28 local person tracks
become 10 global tracks, 5 of them seen by more than one camera.

## 2. Speed of the fast loop

### Stepped (detector alone, no model running)
| Machine | Device | Batch of 4 p50 / p99 | Images/s end to end | Report |
|---|---|---|---|---|
| Mac | cpu | 71.4 / 80.8 ms | 53.9 | `perception_stepped_cpu_20261207-215334` |
| Mac | mps | 29.9 / 39.7 ms | 123.2 | `perception_stepped_mps_20261207-215407` |
| Mac | mps (second run) | 33.7 / 42.6 ms | 111.6 | `perception_stepped_mps_20261207-215514` |
| Mac | cpu, **YOLOE-11s** | 195.2 / 205.7 ms | 20.2 | `perception_stepped_cpu_20261208-120420` |
| Mac | mps, **YOLOE-11s** | 71.7 / 82.7 ms | 54.0 | `perception_stepped_mps_20261208-120354` |
| Windows | cpu | p50 137 ms; 7.2 fps per camera; 27-29 img/s | | PROGRESS Phase 3 / D-031 |

### Realtime 1x (live: video files, YOLO, Trigger and slow loop together)
Frames dropped = decoded frames the detector had no time for, of 1,200 decoded. Local call = model latency of the
answered calls.

| Machine | Slow loop | Detector | Batch p50 / p99 | Dropped of 1,200 | Local call p50 / p99 (n) | Report |
|---|---|---|---|---|---|---|
| Mac | stub | cpu | 106 / 165 ms | 4 | no model | `live_stub_20261208-005542` |
| Mac | stub | mps | 97 / 156 ms | 0 | no model | `live_stub_20261208-005648` |
| Mac | gemma3:4b | cpu | 150 / 543 ms | 96 | 29.3 / 40.3 s (4) | `live_vlm_20261208-005939` |
| Mac | gemma3:4b | mps | 102 / 381 ms | 72 | 12.5 / 14.9 s (14) | `live_vlm_20261208-010235` |
| Mac | moondream:1.8b | cpu | 166 / 905 ms | 408 | 3.7 / 13.9 s (19) | `live_vlm_20261208-010409` |
| Mac | moondream:1.8b | mps | 81 / 361 ms | 32 | 3.2 / 5.4 s (23) | `live_vlm_20261208-010539` |
| Mac | gemma3:4b | mps, **YOLOE-11s** | 134 / 531 ms | 188 | 9.2 / 14.5 s (12) | `live_vlm_20261208-145011` |
| Mac | gemma3:4b | cpu, **YOLOE-11s** | 312 / 933 ms | 528 | 9.0 / 12.9 s (12) | `live_vlm_20261208-145229` |
| Windows | stub | cpu | 160 / 297 ms | 5 of 300 per camera | no model | `live_stub_20261120-114549` (D-044) |
| Windows | moondream:1.8b | cpu | 280 / 1,559 ms | 139 of 300 per camera | 11.2 / 22.3 s (11) | `live_vlm_20261120-114816` (D-044) |

An earlier Mac set (`live_*_20261208-000948` to `-002049`, D-056) did not record the detector device and ordered the
CPU and MPS cases the other way round (D-057). The two uncontrolled sets disagree; which detector device the live demo
should use is **open until the controlled runs**. The event loop stayed isolated in every run (perception held up at
most a few ms); the hardware is shared.

**YOLOE-11s live (Step 7, D-065).** The larger detector drops more frames at 1x: 188 of 1,200 on MPS (YOLO11n with
gemma3:4b: 72) and 528 of 1,200 on CPU (YOLO11n: 96). The perception loop was still held up at most 6.3 ms (MPS) and
0.8 ms (CPU). Requests: MPS 12 answered, 5 evicted, 29 refused, 1 failed; CPU 12 answered, 7 evicted, 24 refused,
2 failed. All 3 failures are Ollama aborting gemma3:4b with "token repeat limit reached" (the model looping, section
6), one of them a P1 zone event in each run; they are not detector errors. For the live demo, MPS is the device to
use with YOLOE; the YOLO11n CPU/MPS question above stays open for that detector.

## 3. The slow loop

### Model alone (vlm-bench, 10 real keyframes, one frame, JSON mode, no perception running)
| Model | Answered / structured | Cold call | Warm p50 | Ollama RSS peak | Report |
|---|---|---|---|---|---|
| gemma3:4b | 10 / 9 | 11.2 s | 7.7 s | 4,107 MB | `vlm_bench_gemma3_4b_20261207-235122` |
| gemma3:4b | 8 / 8 | 11.4 s | 9.3 s | 5,010 MB | `vlm_bench_gemma3_4b_20261207-235510` |
| qwen2.5vl:3b | 10 / 0 (parser bug, fixed) | 12.1 s | 8.3 s | 3,945 MB | `vlm_bench_qwen2.5vl_3b_20261207-232429` |
| qwen2.5vl:3b | 10 / 10 | 3.1 s | 2.5 s | 4,091 MB | `vlm_bench_qwen2.5vl_3b_20261207-232749` |
| qwen2.5vl:3b | 10 / 10 | 11.8 s | 8.4 s | 4,187 MB | `vlm_bench_qwen2.5vl_3b_20261207-235325` |

The 2.5 s qwen run is unexplained (not measured), so no speed ranking between the models is claimed (D-055).

### VLM calls by backend (demo database, run `pipeline_vlm_stepped_20261208-003143`, stepped, gemma3:4b)
- Events: 90 (25 appearance, 34 disappearance, 25 stationary, 3 zone_entry, 3 zone_exit).
- Routing decisions: 48 local, 81 skip (a decision per request, re-routes included). Cloud: 0 (no key).
- Answers: **local 9**, all without error; model latency 7.3-10.8 s. Cloud: 0.
- Verifier verdicts on those 9: **2 supported, 7 uncertain, 0 unsupported**.
- Incidents stored: 7, all TENTATIVE.

### Triage under load (answered of requested, per priority)
| Run | Mode | P1 | P3 | P5 |
|---|---|---|---|---|
| `pipeline_vlm_realtime_20261207-220222` | realtime replay, moondream:1.8b | 3 of 3 | 18 of 18 | 5 of 17 |
| `live_vlm_20261208-010539` | live 1x, moondream:1.8b, mps | 3 of 3 | 18 of 18 | 2 of 17 |

The Router spends the scarce model on high-priority events first; low-priority ones are evicted or refused, and each
such decision is stored with its reason.

### Cloud spend
**Not measured.** No cloud key (D-052); no cloud call was made. Cost is never estimated.

## 4. The offline replay (Step 6)

`main.py replay` runs the recorded SceneStates through the real agents at 1x and plays the model answers back from
the demo database (`RecordedVLMBackend`, D-063). Two replays started from the app's PLAY button:
`replay_recorded_realtime_20261208-104144.json` and `replay_recorded_realtime_20261208-104438.json`, Mac, uncontrolled,
realtime replay (1x): **9 of 9 recorded answers replayed; 7 requests had no recorded answer** in each. The recording
is stepped and the replay is realtime, so the Router sends some events to the model that the recording skipped; those
are skipped as `reasoning_unavailable` and counted, never invented. Even a stepped replay is not guaranteed to
route exactly as the recording did: the Router reads the reasoner queue depth when each event arrives, and the queue
drains concurrently (D-063 (f); in a 6-run check of the test scene, 2 runs differed). One stepped replay of the demo
database into a scratch copy did reproduce the recording's routing (48 local\_default, 34 saturated, 31 low\_track\_quality, 11 coalesced, 5 evicted, 9 of 9 replayed, 0 missing).

## 5. Resources
- **Peak RAM**: Ollama resident memory 3.9-5.0 GB across the benches above; free RAM fell to 1.9 GB at its lowest
  (`ram_free_gb_min`, gemma bench `235122`). Whole-process peak RAM of the Python app: **not measured**.
- **Database size**: demo database 3,543,040 bytes (one stepped run, 90 events, 1,200 frames of observations);
  test fixture `tests/fixtures/wh026.db` 3,485,696 bytes.
- **Player frames**: 960×540 JPEG at q80, 300 per camera (`data/proc/demo/frames`, not committed).

## 6. Limitations
- **No controlled run exists.** Every figure is uncontrolled; the D-056/D-057 disagreement is unresolved.
- **One run per configuration**, 60 s of one scene. Small samples (4-23 model calls a run): counts, not rates.
- **Windows** figures are from November (moondream only); gemma3 and qwen were never run on Windows.
- **The incident is missed** (0 of 1); only Camera_0003's segment passes tIoU. One appearance is missed on
  Camera_0002. Neither was tuned away.
- **The detector knows COCO classes only**: forklifts, pallets and boxes the model names cannot be checked, so those
  claims stay uncertain (D-051).
- **The local model is slow** (seconds per call) and loops at times (3 of 38 gemma calls aborted, D-055); most events
  are never sent to it. With no cloud key, escalation and cloud latency are untested.
- **The replay covers only what was recorded**: a realtime replay meets 7 requests the stepped recording never
  answered, and even stepped runs can route a few events differently from run to run (queue depth at arrival).
- **Identity is tentative**: hand-offs come from time, zone and ground-plane rules, not appearance.
- **No front-end unit tests**; the app is checked by the API tests and in the browser.
- **Process RAM, thermal behaviour over long runs, and cost are not measured.**
