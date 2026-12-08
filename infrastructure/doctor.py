"""`main.py doctor`: preflight checks before a demo (Review Phase 2 Step 6, D-064).

One line per check: PASS, WARN or FAIL, and why. Any FAIL makes the command exit non-zero, and `main.py demo` does not
start. Every expected value is one already on record: the transcode manifest's SHA-256 of the original videos and
frame counts, the weights' SHA-256 recorded at download (docs/PROGRESS.md), the database schema version, the demo
manifest's frame counts. No check ever prints a key: the cloud key is reported as present or absent only.

Modes: `replay` (the default demo: recorded SceneStates and recorded model answers, no model, no network) needs the
working set, the source run, the demo database and the web app; the detector and Ollama only matter for `live`, so
there they are FAIL and in `replay` WARN.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import socket
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from config import PROJECT_ROOT, Settings

# yolo11n.pt as downloaded with the owner's approval (Ultralytics assets v8.3.0), recorded in docs/PROGRESS.md.
# yoloe-11s-wh026.pt: yoloe-11s-seg.pt (Ultralytics assets v8.4.0) with config/detector_classes.yaml baked in by
# data/scripts/bake_yoloe.py on 2026-12-08 (D-065). Another bake gives another hash: copy the file instead.
KNOWN_WEIGHTS_SHA256 = {"yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
                        "yoloe-11s-wh026.pt": "678b737f15cd6dd136b5887d7458b0ca27a8502314f90770cb2b282a0f5177ea"}
CORE_IMPORTS = ("cv2", "numpy", "pydantic", "pydantic_settings", "httpx", "starlette", "uvicorn", "ultralytics", "yaml")
WEB_DIST = PROJECT_ROOT / "web" / "dist"

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str

    def line(self) -> str:
        return f"{self.status}  {self.name:<22} {self.detail}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _manifest() -> dict | None:
    from server.data.db import manifest
    return manifest()


# ----------------------------------------------------------------------------------------------- checks

def python_and_imports(s: Settings, live: bool) -> Check:
    v = sys.version_info
    missing = []
    for mod in CORE_IMPORTS:
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001 - any import failure is a missing dependency here
            missing.append(mod)
    if (v.major, v.minor) != (3, 12):
        return Check("python", FAIL, f"Python {v.major}.{v.minor}; the stack is fixed at 3.12")
    if missing:
        return Check("python", FAIL, f"3.12, but cannot import: {', '.join(missing)} (pip install -r requirements.txt)")
    return Check("python", PASS, f"{v.major}.{v.minor}.{v.micro}; {len(CORE_IMPORTS)} core imports")


def ffmpeg(s: Settings, live: bool) -> Check:
    found = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t)]
    if len(found) == 2:
        return Check("ffmpeg", PASS, "ffmpeg and ffprobe on PATH")
    return Check("ffmpeg", WARN, f"not on PATH: {', '.join(t for t in ('ffmpeg', 'ffprobe') if t not in found)} "
                                 "(only data/scripts/transcode.py needs them)")


def raw_videos(s: Settings, live: bool) -> Check:
    m = s.proc_dir / "manifest.json"
    if not m.is_file():
        return Check("raw videos", WARN, f"no transcode manifest at {s.data_rel(m)}: hashes not on record")
    expected = json.loads(m.read_text(encoding="utf-8")).get("originals") or {}
    bad = []
    for name, rec in sorted(expected.items()):
        p = s.raw_videos_dir / name
        if not p.is_file():
            bad.append(f"{name} missing")
        elif _sha256(p) != rec.get("sha256"):
            bad.append(f"{name} SHA-256 differs")
    if bad:  # the replay and the working set do not read the originals, so this never blocks a demo
        return Check("raw videos", WARN, "; ".join(bad))
    return Check("raw videos", PASS, f"{len(expected)} originals match the SHA-256 in the transcode manifest")


def working_set(s: Settings, live: bool) -> Check:
    import cv2

    m = s.proc_dir / "manifest.json"
    if not m.is_file():
        return Check("working set", FAIL, f"no {s.data_rel(m)}: run data/scripts/transcode.py")
    cams = json.loads(m.read_text(encoding="utf-8")).get("cameras") or {}
    bad, n = [], None
    for cam, rec in sorted(cams.items()):
        p = s.video_path(cam)
        want = (rec.get("output") or {}).get("frames")
        if not p.is_file():
            bad.append(f"{cam} missing")
            continue
        cap = cv2.VideoCapture(str(p))
        got = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if got != want:
            bad.append(f"{cam} {got} frames, manifest says {want}")
        n = want
    if bad or not cams:
        return Check("working set", FAIL, "; ".join(bad) or "the manifest lists no camera")
    return Check("working set", PASS, f"{len(cams)} videos, {n} frames each, as the transcode manifest says")


def clip_set_fps(s: Settings, live: bool) -> Check:
    from infrastructure.annotations import FileAnnotationSource

    scene = FileAnnotationSource(s.clip_set_path, s.data_root).load_scene()
    off = [f"{c.camera_id} {c.fps:g}" for c in scene.cameras if abs(c.fps - s.working_fps) > 1e-9]
    if off:
        return Check("clip set fps", FAIL, f"{s.clip_set_path.name} fps {', '.join(off)} != working {s.working_fps:g}")
    return Check("clip set fps", PASS, f"{s.clip_set_path.name}: {len(scene.cameras)} cameras at {s.working_fps:g} fps")


def weights(s: Settings, live: bool) -> Check:
    p, sev = s.weights_path, (FAIL if live else WARN)
    if not p.is_file():
        return Check("weights", sev, f"{s.data_rel(p)} missing (live runs need it; the replay does not)")
    want = KNOWN_WEIGHTS_SHA256.get(p.name)
    if want is None:
        return Check("weights", WARN, f"{p.name}: no SHA-256 on record for this file")
    if _sha256(p) != want:
        return Check("weights", sev, f"{p.name}: SHA-256 differs from the one recorded at download")
    return Check("weights", PASS, f"{p.name}, SHA-256 as recorded at download")


def device(s: Settings, live: bool) -> Check:
    from services.detector import check_device

    try:
        check_device(s.detector_device)
    except Exception as exc:  # noqa: BLE001
        return Check("detector device", FAIL if live else WARN, str(exc)[:200])
    return Check("detector device", PASS, f"{s.detector_device} available")


def ollama(s: Settings, live: bool) -> Check:
    import asyncio

    from services.vlm_service import OllamaBackend

    async def probe():  # type: ignore[no-untyped-def]
        b = OllamaBackend(s.vlm_local_base_url, s.vlm_local_model, json_mode=s.vlm_local_json)
        try:
            return await b.health()
        finally:
            await b.aclose()

    h = asyncio.run(probe())
    if h.available:
        return Check("ollama", PASS, f"{s.vlm_local_model} pulled and reachable")
    return Check("ollama", FAIL if live else WARN,
                 f"{s.vlm_local_model}: {h.detail[:160]}" + ("" if live else " (the replay calls no model)"))


def cloud_key(s: Settings, live: bool) -> Check:
    present = s.vlm_cloud_api_key is not None  # never printed: present or absent only
    if present and s.vlm_cloud_provider != "none":
        return Check("cloud key", PASS, f"present (provider {s.vlm_cloud_provider})")
    return Check("cloud key", WARN, "absent: no cloud backend; every cloud figure stays not measured (D-052)")


def demo_database(s: Settings, live: bool) -> Check:
    from database.sqlite_repository import SCHEMA_VERSION

    m = _manifest()
    if not m or not m.get("db"):
        return Check("demo database", FAIL, "no demo manifest: run `python main.py precompute`")
    p = PROJECT_ROOT / m["db"]
    if not p.is_file():
        return Check("demo database", FAIL, f"{m['db']} missing: run `python main.py precompute`")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        ver = con.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
        journal = con.execute("PRAGMA journal_mode").fetchone()[0]
        runs = {r[0] for r in con.execute("SELECT run_id FROM runs")}
    finally:
        con.close()
    problems = []
    if not ver or ver[0] != SCHEMA_VERSION:
        problems.append(f"schema {ver[0] if ver else 'none'}, code expects {SCHEMA_VERSION}")
    if ok != "ok":
        problems.append(f"integrity_check: {ok}")
    if journal != "wal":
        problems.append(f"journal mode {journal}, not wal")
    if m.get("run_id") not in runs:
        problems.append(f"manifest run {m.get('run_id')} not in the database")
    if problems:
        return Check("demo database", FAIL, "; ".join(problems))
    return Check("demo database", PASS, f"{Path(m['db']).name}: schema {SCHEMA_VERSION}, WAL, integrity ok, "
                                        f"run {m['run_id']}")


def demo_bundle(s: Settings, live: bool) -> Check:
    m = _manifest()
    if not m:
        return Check("demo bundle", FAIL, "no demo manifest: run `python main.py precompute`")
    problems = []
    src = PROJECT_ROOT / m["source_run"] if m.get("source_run") else None
    if src is None or not src.is_dir() or not list(src.glob("*.jsonl")):
        problems.append(f"source run {m.get('source_run')} missing (the replay reads its SceneStates)")
    frames = PROJECT_ROOT / m["frames_dir"] if m.get("frames_dir") else None
    for cam, want in sorted((m.get("frames_per_camera") or {}).items()):
        got = len(list((frames / cam).glob("*.jpg"))) if frames is not None and (frames / cam).is_dir() else 0
        if got != want:
            problems.append(f"{cam} {got} player frames, manifest says {want}")
    if problems:
        return Check("demo bundle", FAIL, "; ".join(problems))
    n = sum((m.get("frames_per_camera") or {}).values())
    return Check("demo bundle", PASS, f"source run and {n} player frames as the manifest says")


def recorded_answers_check(s: Settings, live: bool) -> Check:
    from services.recorded_answers import recorded_answers
    from services.vlm_service import RecordedVLMBackend

    m = _manifest()
    p = PROJECT_ROOT / m["db"] if m and m.get("db") else None
    if p is None or not p.is_file():
        return Check("recorded answers", FAIL if not live else WARN, "no demo database to read them from")
    answers = recorded_answers(p)
    kinds = {a.backend for a in answers}
    usable = sum(RecordedVLMBackend(k, [a for a in answers if a.backend is k]).n_recorded for k in kinds)
    if usable == 0:
        return Check("recorded answers", WARN if live else FAIL,
                     "none: the replay would have no model answer to give (precompute without --stub records them)")
    models = sorted({a.model for a in answers})
    return Check("recorded answers", PASS, f"{usable} answered calls by {', '.join(models)} for the replay")


def web_app(s: Settings, live: bool) -> Check:
    index = WEB_DIST / "index.html"
    if not index.is_file():
        return Check("web app", FAIL, "web/dist not built: npm --prefix web ci && npm --prefix web run build")
    js = list((WEB_DIST / "assets").glob("*.js"))
    fonts = list((WEB_DIST / "fonts").glob("*.woff2"))
    gsap = any("GreenSock" in p.read_text(encoding="utf-8", errors="ignore") for p in js)
    problems = ([] if js else ["no JS bundle"]) + ([] if fonts else ["no fonts"]) + ([] if gsap else ["GSAP not bundled"])
    if problems:
        return Check("web app", FAIL, "; ".join(problems) + ": rebuild the web app")
    return Check("web app", PASS, f"built; {len(fonts)} vendored fonts; GSAP bundled (no CDN)")


def port_free(port: int) -> Callable[[Settings, bool], Check]:
    def check(s: Settings, live: bool) -> Check:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # As the server binds: a closed connection lingering on the port is no conflict (SO_REUSEADDR), only a
            # listener is. Not on Windows, where SO_REUSEADDR would allow binding a port that is really in use.
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                return Check("port", FAIL, f"127.0.0.1:{port} is in use (another app running? pass --port)")
        return Check("port", PASS, f"127.0.0.1:{port} free")
    return check


def disk(s: Settings, live: bool) -> Check:
    free = shutil.disk_usage(s.data_root).free
    return Check("disk", PASS, f"{free / 1e9:.1f} GB free under {s.data_root.name}/")


def checks_for(port: int) -> list[Callable[[Settings, bool], Check]]:
    return [python_and_imports, ffmpeg, raw_videos, working_set, clip_set_fps, weights, device, ollama, cloud_key,
            demo_database, demo_bundle, recorded_answers_check, web_app, port_free(port), disk]


def run_checks(settings: Settings, *, live: bool = False, port: int = 8501,
               checks: list[Callable[[Settings, bool], Check]] | None = None) -> list[Check]:
    out = []
    for fn in checks if checks is not None else checks_for(port):
        try:
            out.append(fn(settings, live))
        except Exception as exc:  # noqa: BLE001 - a broken check is a FAIL with its reason, never a traceback
            out.append(Check(fn.__name__.replace("_", " "), FAIL, f"check failed: {type(exc).__name__}: {exc}"[:240]))
    return out
