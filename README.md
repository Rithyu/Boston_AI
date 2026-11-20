# Real-time Multi-Agent Vision Intelligence System (Level 1 MVP)

Four synchronised camera feeds; a fast loop detects and tracks on every
frame; a separate slow loop spends vision-language-model calls only on
selected evidence; six functional agents coordinate perception, triggering,
routing, reasoning, memory and verification.

**Status: Phase 1. Ingestion and perception run; no triggers, reasoning, chat or dashboard yet.**
See `docs/PROGRESS.md`.

## Requirements (Windows)
- Python 3.12
- **FFmpeg** (`ffmpeg` and `ffprobe` on PATH), used to build the working set.
  E.g. `winget install Gyan.FFmpeg`, then open a new terminal and run `ffmpeg -version`.
- Ollama (from Phase 4), for the local VLM.

## Setup
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # edit as needed; never commit .env
.venv\Scripts\python -m pytest
```
All configuration is via `VS_*` environment variables (see `.env.example`, `config.py`).

## Run (Phase 1)
```powershell
.venv\Scripts\python data\scripts\transcode.py          # build the working set once
.venv\Scripts\python main.py perceive                     # stepped mode, prints measured FPS/latency
.venv\Scripts\python main.py perceive --mode realtime     # live pacing, counts dropped frames
.venv\Scripts\python main.py perceive --annotate          # also writes annotated mp4 per camera
```
YOLO weights are expected at `<data_root>/weights/yolo11n.pt` (no runtime download; D-026).

## Data
NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2026/test/Warehouse_026`, licensed
**CC BY 4.0**. © NVIDIA Corporation. https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces
Raw and processed media are not committed.

## Documentation
`docs/ARCHITECTURE.md`, `AGENTS.md`, `EVENT_SCHEMA.md`, `TESTING.md`, `DECISIONS.md`, `PROGRESS.md`.

## Scope
The Trigger combines generic visual-change detection, track-based rules
and periodic VLM inspection; the Reasoner interprets selected evidence.
This gives broad coverage but does not guarantee every event is detected.
On Warehouse_026 there are 12 labelled events and 1 incident, so detection is
reported per event type as counts, never percentages (see `docs/TESTING.md`).
Only `zone_entry` in the one defined zone has an exhaustive key, so only it
gets precision. Tracking accuracy is unmeasured, and cross-camera identity is
always tentative.
