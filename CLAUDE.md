# CLAUDE.md: Real-time Multi-Agent Vision System

Read `docs/PROGRESS.md` first, then `docs/DECISIONS.md`, `docs/TESTING.md` and `docs/ARCHITECTURE.md`.

## Naming
- **Review Phase N**: a presentation to the reviewers. Review Phase 1 is done. Review Phase 2 is the current target: a demo-ready system.
- **Build Phase N**: the phases in `docs/PHASES.md` (0-7).
- The current work plan is numbered as **Steps** (0-6). Never mix these three numbering schemes.

## Working
- When told to do a step, do it. Do not propose and wait. Plan mode is the exception.
- Stop and ask only in three cases:
  - a value would have to be invented (a threshold, a label, a provider);
  - a decision cannot be undone;
  - the plan is wrong given what the code does.
- After each step, report:
  - changed files;
  - test results;
  - what does not work;
  - signatures where new code meets old.
- Update `docs/PROGRESS.md` and `docs/DECISIONS.md` after each step.
- **Git: no commits and no pushes.** The owner commits. Never stage or commit `.env`, keys, raw video, weights or databases. The one exception is the test fixture DB `tests/fixtures/wh026.db`, which the owner may commit.
- Never change a failing test before finding out why it fails. The bug may be in the code.
- Do not rewrite working code. Extend it, and fix it only with a test that shows the bug.

## Measurement
- Every duration comes from `time.perf_counter()`. Every figure comes from an actual run.
- Anything not measured displays "not measured". Never show a zero or a placeholder.
- Every report records:
  - the machine (Windows laptop or Apple Silicon Mac);
  - controlled or uncontrolled (TESTING.md 4a);
  - the mode (stepped or realtime);
  - the model versions.
- Two hardware profiles exist: Windows 11 (Ryzen 7735U, CPU-only) and Apple Silicon (M4, MPS/Metal). Mac numbers never overwrite Windows numbers. Add them, label them, compare them.
- Runs started by the coding assistant, or with a browser or IDE open, are uncontrolled. Controlled runs are launched by the owner from a standalone terminal.

## Honesty about results
- Report counts, never percentages.
- Recall only on non-exhaustive types. Precision only on `zone_entry` (the exhaustive key).
- Unmatched predictions on other types are "not in the answer key", never false positives.
- Cross-camera identity is `tentative` everywhere. Make no appearance re-identification claims.
- Never fit to the answer key:
  - no partial labelling;
  - no reshaping zones;
  - no moving a threshold to recover one event;
  - no narrowing a class filter to hide unlabelled detections.
- A diagnosed 0/1 beats an engineered 1/1.
- Use stepped mode for scoring and realtime mode for demos. Every screen says which mode it shows.
- Replay is never presented as live.
- Never put a hard-coded number on a screen. What-if calculators are labelled "calculated".
- The chatbot and every page state only facts that are in a stored row or report.
- Never edit `data/annotations/wh026.json`, the scoring rule, or thresholds to improve a number.

## Stack (fixed)
- Core: Python 3.12, OpenCV, YOLOE-11s with a baked vocabulary (Ultralytics; D-065, `yolo11n.pt` stays selectable), ByteTrack, asyncio, Pydantic, Ollama, Gemini, SQLite.
- Front end (D-059): React + TypeScript + Vite in `web/`, served with its read-only JSON API by Starlette/uvicorn (`server/`). Streamlit and Plotly were removed (D-060).
- Charts: hand-built SVG components (`web/src/charts/`). Motion: GSAP from npm. Fonts are vendored in `web/public/fonts/` (no CDN).
- No Kafka, Redis, vector database or Kubernetes. Ask before adding anything outside the stack.
- Platform choices go in config, not code. Example: `VS_DETECTOR_DEVICE=cpu|mps|cuda`.
- Keep Windows working.
- Downloads: only Warehouse_026, `yolo11n.pt`, and (owner-approved, D-065) `yoloe-11s-seg.pt` and `mobileclip_blt.ts`; weights only with the owner's approval. Ask before downloading anything else, models included. There are no runtime downloads (D-026).
- The demo must not depend on the network or the cloud key.

## Commands
macOS:
```bash
python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python data/scripts/transcode.py
.venv/bin/python main.py perceive --device mps
.venv/bin/python main.py precompute            # demo database + player frames
npm --prefix web ci && npm --prefix web run build   # once, and after front-end changes (Node 20+)
.venv/bin/python main.py app                   # http://127.0.0.1:8501
npm --prefix web run typecheck                 # front-end type check
```

Windows: the same commands, using `.venv\Scripts\python`.
