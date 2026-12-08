# Real-time Multi-Agent Vision Intelligence System

Four synchronised warehouse cameras. A **fast loop** detects and tracks every frame (YOLOE-11s + ByteTrack) and a
Trigger turns tracks into candidate events. A **slow loop** spends vision-language-model calls only on the events a
Router picks, and a Verifier checks each answer against the tracks. Six agents talk over one asyncio bus; Memory
stores every event, message and decision in SQLite, and a grounded chatbot answers questions from those rows only.

**Status: Review Phase 2.** Steps 0-7 are built: the six agents, persistence, the React front end with its "How it
works" visualizer, demo readiness (`doctor`, `demo`, the offline replay) and, in Step 7, an open-vocabulary
detector with a warehouse vocabulary, floor-plane tracking across cameras (identity tentative) and a formal UI with
light and dark themes. See `docs/PROGRESS.md`; the measured
results, both machines side by side and the limitations are in `docs/EVALUATION.md`.

## What you need

| | macOS (Apple Silicon) | Windows 11 |
|---|---|---|
| Python | 3.12 (`brew install python@3.12`) | 3.12 (python.org installer) |
| Node | 20 or newer, to build the web app once | 20 or newer |
| FFmpeg | `brew install ffmpeg` (only to build the working set) | `winget install Gyan.FFmpeg` |
| Ollama | only for live runs and new recordings; the demo replay needs none | same |
| Detector device | `VS_DETECTOR_DEVICE=mps` or `cpu` | `cpu` |

Data (not in the repository): NVIDIA PhysicalAI-SmartSpaces `MTMC_Tracking_2026/test/Warehouse_026` (CC BY 4.0,
© NVIDIA Corporation, https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) under
`data/raw/MTMC_Tracking_2026/test/Warehouse_026/`, and the detector weights in `data/weights/` (below). Nothing is
downloaded at run time (D-026).

**Detector weights (D-065).** The default detector is `data/weights/yoloe-11s-wh026.pt`: YOLOE-11s with the
vocabulary of `config/detector_classes.yaml` baked in (SHA-256 `678b737f…177ea`, checked by `main.py doctor`).
- Mac (where it was made): `yoloe-11s-seg.pt` and `mobileclip_blt.ts` in `data/weights/`, then
  `.venv/bin/python data/scripts/bake_yoloe.py`. The bake's extra packages live in `data/weights/.bake_deps`.
- Windows: copy the baked `yoloe-11s-wh026.pt` into `data\weights\`. No text encoder is needed to run it.
- The previous detector stays selectable: `VS_WEIGHTS_SUBPATH=weights/yolo11n.pt`. Raw and processed media, weights and databases are never committed; the one exception
is the test fixture `tests/fixtures/wh026.db`.

## Set up (once)

macOS:
```bash
python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python data/scripts/transcode.py
npm --prefix web ci && npm --prefix web run build
```

Windows (PowerShell):
```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python data\scripts\transcode.py
npm --prefix web ci; npm --prefix web run build
```

Every setting is a `VS_*` variable (`.env.example`, `config.py`). Platform choices live there, not in code:
`VS_DETECTOR_DEVICE=cpu|mps|cuda`, `VS_VLM_LOCAL_MODEL`, `VS_VLM_LOCAL_JSON`. Never commit `.env`.

## Build the demo data (once, needs Ollama and the local model)
```bash
.venv/bin/python main.py perceive --record          # records SceneStates (stepped)
.venv/bin/python main.py precompute                 # demo.db, incidents, player frames, manifest
```
`precompute` runs the recorded scene through the real agents with the configured local model and stores its answers.
Those stored answers are what the offline replay plays back.

## Run the demo
```bash
.venv/bin/python main.py doctor      # one PASS / WARN / FAIL line per check; any FAIL stops the demo
.venv/bin/python main.py demo        # doctor, a fresh session copy of demo.db, the app at http://127.0.0.1:8501
```
(Windows: `.venv\Scripts\python main.py ...`.)

In the app, **PLAY REPLAY** runs the recorded scene through the real Perception replay, Trigger, Router, Reasoner,
Verifier and Memory at scene speed. The model answers are replayed from the recording, so the replay needs no model,
no network and no cloud key. A prompt the recording never answered is reported as "not recorded", never invented.
**LIVE** decodes the video files through YOLO and the local model at 1x instead (needs Ollama). Every screen states
which it shows: STEPPED REPLAY, REALTIME REPLAY, or REALTIME 1× (live). A replay is never presented as live.

The same replay without the app: `main.py replay [--db PATH] [--speed 1] [--stepped]`.

## Other commands

| Command | What it does |
|---|---|
| `main.py app [--db PATH]` | the app over a database, read-only (no PLAY) |
| `main.py perceive [--device mps] [--mode realtime]` | the fast loop alone, measured |
| `main.py trigger --run DIR --retrack` / `main.py score --pred DIR` | offline Trigger and scoring against the answer key |
| `main.py pipeline --run DIR [--vlm] [--realtime] [--db PATH]` | the six agents over a recorded run |
| `main.py live --slow vlm|stub [--db PATH]` | video at 1x + YOLO + the slow loop together (the contention measurement) |
| `main.py vlm-bench --run DIR` | the local model alone on real keyframes |
| `npm --prefix web run typecheck` | front-end type check |
| `.venv/bin/python -m pytest` | the test suite (`needs_data` tests skip without the data) |

## How results are reported
Counts, never percentages. Recall only on the non-exhaustive event types; precision only on `zone_entry`, the one
type with an exhaustive key. A prediction with no label is "not in the answer key", not a false positive. Cross-camera
identity is always tentative: there is no appearance re-identification. A figure that was not measured shows
"not measured". Every report names the machine, controlled or uncontrolled, the mode and the model. Mac figures are
added next to the Windows ones, never over them. Details: `docs/TESTING.md`, `docs/EVALUATION.md`.

## Documentation
`docs/PROGRESS.md` (start here), `docs/DECISIONS.md`, `docs/ARCHITECTURE.md`, `docs/AGENTS.md`,
`docs/EVENT_SCHEMA.md`, `docs/TESTING.md`, `docs/EVALUATION.md`, `docs/DEMO_SCRIPT.md`, `docs/PHASES.md`.
