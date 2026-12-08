"""The JSON API behind the React front end (Review Phase 2 Step 4b, D-059).

Read-only: every request opens the memory database with mode=ro, reads, and closes it; report figures are read from
the report files. Every endpoint is a thin wrapper over server/data (the tested data layer). A value that was not
measured stays null. Errors come back as {"error", "type"} with an HTTP status, never as a traceback.

Also serves the player frames (/frames, from `main.py precompute`) and the built React app (web/dist), so one process
runs the whole demo offline:  python main.py app [--db PATH] [--port 8501]
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
from collections import OrderedDict
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from config import PROJECT_ROOT, Settings
from server.data import db, how, reports, sources

log = logging.getLogger("vs.server")
WEB_DIST = PROJECT_ROOT / "web" / "dist"


# ------------------------------------------------------------------------------------------- JSON helpers

def _default(o: Any) -> Any:
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json")
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, Path):
        return o.name
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _clean(o: Any) -> Any:
    """NaN / inf are not measurements a page can show: they become null, like any other missing value."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class Json(JSONResponse):
    def render(self, content: Any) -> bytes:
        raw = json.loads(json.dumps(content, default=_default))
        return json.dumps(_clean(raw), separators=(",", ":"), allow_nan=False).encode("utf-8")


def _error(status: int, message: str, kind: str) -> Json:
    return Json({"error": message, "type": kind}, status_code=status)


# ------------------------------------------------------------------------------------------- the API

class Api:
    """State for one app instance: which database, a small cache keyed on the database's modification time."""

    def __init__(self, db_path: Path | None, settings: Settings | None = None, cache_size: int = 96,
                 launcher: Any = None):
        self.settings = settings or Settings()
        self.db_path = db_path
        self.launcher = launcher  # server.launcher.RunLauncher, only when started by `main.py demo` (D-064)
        self._cache: OrderedDict[tuple, Any] = OrderedDict()
        self._size = cache_size

    # ---------------------------------------------------------------- plumbing
    def _require_db(self) -> Path:
        if self.db_path is None or not self.db_path.is_file():
            raise HTTPException(503, "no demo database: build it with `python main.py precompute`, or start the app "
                                     "with `python main.py app --db PATH`")
        return self.db_path

    def _read(self, key: tuple, fn: Callable[[Any], Any]) -> Any:
        path = self._require_db()
        full = (key, db.db_stamp(path))
        if full in self._cache:
            self._cache.move_to_end(full)
            return self._cache[full]
        repo = db.open_db(path)
        try:
            value = fn(repo)
        finally:
            repo.close()
        self._cache[full] = value
        while len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return value

    def _ctx(self, run: str) -> dict:
        """Run facts every page needs: info, fps, scene t0."""
        def build(repo):  # type: ignore[no-untyped-def]
            if run not in {r["run_id"] for r in repo.runs()}:
                raise HTTPException(404, f"no run {run} in {self.db_path.name}")  # type: ignore[union-attr]
            info = db.run_info(repo, run)
            fps = float(info["fps"] or self.settings.working_fps)
            return {"info": info, "fps": fps, "t0": db.scene_t0(repo, run, fps)}
        return self._read(("ctx", run), build)

    def _t0(self, run: str) -> float:
        t0 = self._ctx(run)["t0"]
        if t0 is None:
            raise HTTPException(409, f"run {run} has no observations yet")
        return t0

    # ---------------------------------------------------------------- endpoints
    async def meta(self, request: Request) -> Response:
        out: dict[str, Any] = {"db": None, "runs": [], "default_run": None, "manifest": db.manifest(),
                               "cloud_phraser": _phraser_available(self.settings)}
        if self.db_path is None or not self.db_path.is_file():
            out["problem"] = "no demo database: build it with `python main.py precompute`"
            return Json(out)
        rs = self._read(("runs",), db.runs)
        out["db"] = self.db_path.name
        out["runs"] = [{k: r.get(k) for k in ("run_id", "playback_mode", "started_wall", "ended_wall")} for r in rs]
        m = out["manifest"]
        ids = [r["run_id"] for r in rs]
        out["default_run"] = m["run_id"] if m and m.get("run_id") in ids else (ids[-1] if ids else None)
        return Json(out)

    async def run(self, request: Request) -> Response:
        run = request.path_params["run"]
        c = self._ctx(run)
        t0 = self._t0(run)
        evs = self._read(("events", run), lambda r: db.events(r, run, t0))
        incs = self._read(("incidents", run), lambda r: db.incidents(r, run, t0))
        # Every camera of the site, not only those with an event so far (a run being written has few events yet).
        try:
            site = {c.camera_id for c in _registry(self.settings)[0]}
        except (OSError, ValueError):  # no calibration on this machine: the cameras the events name
            site = set()
        cams = sorted({e["camera"] for e in evs} | site) or [f"Camera_{i:04d}" for i in range(4)]
        info = c["info"]
        # An unfinished run this app started, whose process has ended, will never finish: say so, never "running".
        lz = self.launcher
        interrupted = bool(not info["finished"] and lz is not None and not lz.running and lz.status()["started_wall"]
                           and info["started_wall"] and info["started_wall"] >= lz.status()["started_wall"] - 5)
        return Json({**info, "interrupted": interrupted, "fps": c["fps"], "t0": t0, "cameras": cams,
                     "src_size": [self.settings.working_width, self.settings.working_height],
                     "frames": db.frames_available(cams),
                     "counts": {"events": len(evs), "sent": sum(e["route"] in ("local", "cloud") for e in evs),
                                "verdicts": sum(e["verdict"] is not None for e in evs), "incidents": len(incs)}})

    async def events(self, request: Request) -> Response:
        run = request.path_params["run"]
        t0 = self._t0(run)
        return Json(self._read(("events", run), lambda r: db.events(r, run, t0)))

    async def event(self, request: Request) -> Response:
        run, eid = request.path_params["run"], request.path_params["event"]
        t0 = self._t0(run)
        row = next((e for e in self._read(("events", run), lambda r: db.events(r, run, t0)) if e["event_id"] == eid),
                   None)
        if row is None:
            raise HTTPException(404, f"no event {eid} in run {run}")
        d = self._read(("event", eid), lambda r: db.event_detail(r, eid))
        rec = d["record"]
        verdict_of = {v.reasoning_result_id: v for v in d["verifications"]}
        reasoning = []
        for r in d["reasoning"]:
            v = verdict_of.get(r.message_id)
            checks = {c.claim_index: c for c in (v.checks if v else [])}
            reasoning.append({
                "backend": r.backend.value, "model": r.model, "raw_text": r.raw_text, "description": r.description,
                "uncertainty": r.uncertainty.value, "latency_ms": r.latency_ms, "error": r.error,
                "evidence": [e.model_dump(mode="json") for e in r.evidence],
                "verdict": v.verdict.value if v else None,
                "claims": [{**c.model_dump(mode="json", include={"kind", "text", "camera_id", "object_label",
                                                                   "track_id", "count"}),
                            "t_s": None if c.t_unix is None else c.t_unix - t0,
                            "verdict": checks[i].verdict.value if i in checks else None,
                            "basis": checks[i].basis if i in checks else None}
                           for i, c in enumerate(r.claims)]})
        hops = self._read(("hops", run, eid), lambda r: db.hops(r, run, eid))
        cand = rec.candidate
        return Json({
            "event": row,
            "candidate": cand.model_dump(mode="json"),
            "trigger_rule": cand.trigger_rule, "trigger_confidence": cand.trigger_confidence,
            "evidence": [{**e.model_dump(mode="json"),
                          "t_s": None if e.frame_index is None else e.frame_index / self._ctx(run)["fps"]}
                         for e in cand.evidence],
            "routing": [{"route": x.route.value, "reason_code": x.reason_code, "reason": x.reason,
                         "fallback_from": x.fallback_from.value if x.fallback_from else None} for x in d["routing"]],
            "reasoning": reasoning, "hops": hops})

    async def incidents(self, request: Request) -> Response:
        run = request.path_params["run"]
        t0 = self._t0(run)
        return Json(self._read(("incidents", run), lambda r: db.incidents(r, run, t0)))

    async def overlays(self, request: Request) -> Response:
        run = request.path_params["run"]
        return Json(self._read(("overlays", run), lambda r: db.overlays(r, run)))

    async def map(self, request: Request) -> Response:
        run = request.path_params["run"]
        t0, fps = self._t0(run), self._ctx(run)["fps"]
        reg, proj, overlap = _registry(self.settings)
        pts = self._read(("ground", run), lambda r: db.ground_points(r, run, proj))
        gdoc = self._read(("ground_tracks", run), lambda r: db.ground_tracks(r, run)) or {}
        incs = self._read(("incidents", run), lambda r: db.incidents(r, run, t0))
        by_track: dict[str, list[dict]] = {}
        for p in pts:
            by_track.setdefault(p["track_id"], []).append(p)

        def where(e: dict) -> list[float] | None:  # the projected point of the event's track nearest its start
            best = None
            for tid in e["tracks"]:
                for p in by_track.get(tid, []):
                    d = abs(p["frame"] / fps - e["t_start"])
                    if best is None or d < best[0]:
                        best = (d, p)
            return [best[1]["x"], best[1]["y"]] if best else None

        links = []
        for inc in incs:
            path = [w for e in inc["events"] if (w := where(e))]
            if len(path) >= 2:
                links.append({"incident_id": inc["incident_id"], "path": path, "rationale": inc["rationale"]})
        return Json({"cameras": [{"camera_id": c.camera_id, "x": c.world_xy[0], "y": c.world_xy[1],
                                  "heading_deg": c.heading_deg} for c in reg],
                     "region": [list(p) for p in overlap.region],
                     "points": [{"track_id": p["track_id"], "label": p["label"], "t_s": p["frame"] / fps,
                                 "x": p["x"], "y": p["y"]} for p in pts],
                     "links": links, "source": Path(self.settings.calibration_path).name, "every_n_frames": 5,
                     # floor-plane tracks (D-066): one path per global id; null when the run stored none
                     "global_tracks": [{"gid": g["gid"], "label": g["label"], "cameras": g["cameras"],
                                        "identity_status": g["identity_status"], "path": g["path"]}
                                       for g in gdoc.get("global_tracks", [])] if gdoc else None,
                     "ground_summary": gdoc.get("summary") if gdoc else None,
                     "ground_config": gdoc.get("config") if gdoc else None})

    async def agents(self, request: Request) -> Response:
        run = request.path_params["run"]
        t0 = self._t0(run)
        return Json({"status": self._read(("agents", run), lambda r: db.agent_status(r, run)),
                     "series": self._read(("series", run), lambda r: db.status_series(r, run, t0)),
                     "playback_mode": self._ctx(run)["info"]["playback_mode"]})

    async def routing(self, request: Request) -> Response:
        run = request.path_params["run"]
        t0 = self._t0(run)
        return Json(self._read(("routing", run), lambda r: db.routing_rows(r, run, t0)))

    async def traces(self, request: Request) -> Response:
        run = request.path_params["run"]
        return Json([{"event_id": e, "hops": n} for e, n in self._read(("traced", run),
                                                                         lambda r: db.traced_events(r, run))])

    async def play_status(self, request: Request) -> Response:
        if self.launcher is None:
            return Json({"enabled": False, "running": False,
                         "why": "PLAY needs the demo app: start it with `python main.py demo`"})
        return Json(self.launcher.status())

    async def play_start(self, request: Request) -> Response:
        """Starts the replay (or a live run) into this app's own database. A JSON body is required and a cross-site
        Origin refused, so another web page cannot start a process on this machine."""
        if self.launcher is None:
            raise HTTPException(409, "PLAY needs the demo app: start it with `python main.py demo`")
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
            raise HTTPException(403, "cross-site request refused")
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415, "send JSON")
        body = await request.json()
        try:
            return Json(self.launcher.start(str(body.get("mode", "replay"))), status_code=202)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    async def chat(self, request: Request) -> Response:
        from database.sqlite_repository import open_read_only
        from models.events import AnswerSource
        from services.chatbot_service import GroundedChatbot, make_phraser

        run = request.path_params["run"]
        t0 = self._t0(run)
        body = await request.json()
        text = str(body.get("question", "")).strip()[:500]
        if not text:
            raise HTTPException(400, "empty question")
        phraser = make_phraser(self.settings) if body.get("phrase") else None
        repo = open_read_only(self._require_db())
        try:
            turn = GroundedChatbot(repo, run, t0_unix=t0, phraser=phraser).ask(text)
        finally:
            repo.close()
        r = turn.response
        have = db.frames_available(sorted({e.camera_id for e in r.evidence}))
        fps = self._ctx(run)["fps"]
        return Json({
            "question": text, "answer": r.answer_text, "source": r.answer_source.value,
            "no_records": r.answer_source is AnswerSource.NO_RECORDS,
            "retrieved": r.retrieved_event_ids, "cited": r.cited_event_ids,
            "model_called": turn.model_called, "phraser": turn.phraser, "fallback_reason": turn.fallback_reason,
            "notes": turn.notes, "parsed": turn.parsed.describe() or ["no filters: every event in the run"],
            "sql": [{"purpose": p, "sql": s, "args": a} for p, s, a in turn.sql], "total": turn.total,
            "rows": [{"event_id": rec.event_id, "type": rec.candidate.event_type.value,
                      "cameras": rec.candidate.camera_ids, "t_start": rec.candidate.t_start_unix - t0,
                      "t_end": rec.candidate.t_end_unix - t0, "tracks": rec.candidate.object_ids,
                      "status": rec.status.value} for rec in turn.records],
            "evidence": [{"camera_id": e.camera_id, "frame_index": e.frame_index, "t_s": e.frame_index / fps}
                         for e in r.evidence if e.frame_index is not None
                         and have.get(e.camera_id, 0) > e.frame_index][:8]})

    # ---------------------------------------------------------------- the visualizer (/how, Step 5)
    async def how(self, request: Request) -> Response:
        """Everything the chapters need except the bus log: calculator basis, channel table, triage, tour choices."""
        run = request.path_params["run"]
        c = self._ctx(run)
        t0, fps = self._t0(run), c["fps"]
        evs = self._read(("events", run), lambda r: db.events(r, run, t0))
        traced = self._read(("traced", run), lambda r: db.traced_events(r, run))
        local = self._read(("how-local", run), lambda r: how.local_call_ms(r, run))
        scene_s = self._read(("how-scene", run), lambda r: how.scene_seconds(r, run, fps))
        options = []
        if local["p50_ms"] is not None:
            options.append({"label": f"this run: {', '.join(local['models']) or 'local'} (median of {local['n']})",
                            "ms": local["p50_ms"], "file": f"{run} routing log", "condition": c["info"]["condition"]})
        d = self.settings.reports_dir
        for row in reversed(reports.bench_rows(d)):  # newest file last in name order; keep the newest per model
            if row["warm_p50_ms"] is not None and row["model"] not in {o.get("model") for o in options}:
                options.append({"label": f"vlm-bench: {row['model']} (warm median, nothing else running)",
                                "ms": row["warm_p50_ms"], "file": row["file"], "condition": row["condition"],
                                "model": row["model"]})
        return Json({
            "basis": {"cameras": len({e["camera"] for e in evs}) or None, "fps": fps, "scene_s": scene_s,
                      "candidates": len(evs), "local": local, "options": options},
            "topology": how.topology(),
            "triage": self._read(("how-triage", run), lambda r: how.triage(r, run)),
            "tour": how.tour_choices(evs, traced, how.key_events(self.settings.clip_set_path)),
            "key_file": Path(self.settings.clip_set_path).name,
        })

    async def how_bus(self, request: Request) -> Response:
        run = request.path_params["run"]
        return Json(self._read(("how-bus", run), lambda r: how.bus(r, run)))

    async def how_tour(self, request: Request) -> Response:
        run, eid = request.path_params["run"], request.path_params["event"]
        c = self._ctx(run)
        t0 = self._t0(run)
        hops = self._read(("how-tour", run, eid), lambda r: how.tour(r, run, eid, t0, c["fps"]))
        if not hops:
            raise HTTPException(404, f"no stored trace for event {eid} in run {run}")
        return Json(hops)

    async def how_perception(self, request: Request) -> Response:
        run = request.path_params["run"]
        c = self._ctx(run)
        t0, fps = self._t0(run), c["fps"]
        q = request.query_params
        camera = q.get("camera")
        try:
            frame = int(q.get("frame", "0"))
        except ValueError:
            raise HTTPException(400, "frame must be an integer") from None
        if not camera:
            raise HTTPException(400, "camera is required")
        return Json(self._read(("how-perc", run, camera, frame),
                               lambda r: how.perception(r, run, camera, frame, fps, t0, PROJECT_ROOT,
                                                        self.settings.reports_dir)))

    async def how_trigger(self, request: Request) -> Response:
        run = request.path_params["run"]
        c = self._ctx(run)
        t0, s = self._t0(run), self.settings
        return Json(self._read(("how-trig", run), lambda r: how.trigger(
            r, run, t0, c["fps"], s.triggers_path, s.clip_set_path, s.data_root)))

    async def how_reasoning(self, request: Request) -> Response:
        run = request.path_params["run"]
        self._ctx(run)
        return Json(self._read(("how-reas", run), lambda r: how.reasoning_setup(r, run)))

    async def how_memory(self, request: Request) -> Response:
        run = request.path_params["run"]
        self._ctx(run)
        return Json({"tables": self._read(("how-mem", run), lambda r: how.memory_counts(r, run)), "db": self.db_path.name})  # type: ignore[union-attr]

    async def how_correlation(self, request: Request) -> Response:
        run = request.path_params["run"]
        self._ctx(run)
        return Json(self._read(("how-corr", run), lambda r: how.correlation(r, run)))

    # ---------------------------------------------------------------- report files
    async def report(self, request: Request) -> Response:
        kind = request.path_params["kind"]
        d = self.settings.reports_dir
        if kind == "perception":
            return Json(reports.perception_rows(d))
        if kind == "live":
            return Json(reports.live_rows(d))
        if kind == "bench":
            return Json(reports.bench_rows(d))
        if kind == "triage":
            return Json([{"file": r.name, "mode": r.data.get("mode"), "condition": r.condition,
                          "table": sources.priority_table(r)} for r in sources.triage_runs(d)])
        if kind == "score":
            return Json(self._score(d))
        raise HTTPException(404, f"no report kind {kind}")

    def _score(self, d: Path) -> dict | None:
        """The strict score of the reference (CPU) recording, one-to-one correlation, plus the answer key itself."""
        rep = sources.load(sources.latest(d, "score_stepped_cpu_*_one_to_one.json"))
        if rep is None:
            return None
        key = sources.clip_set(self.settings.clip_set_path)
        sc = rep.data["score"]
        return {"file": rep.name, "condition": rep.condition, "per_type": sc["per_type"], "incidents": sc["incidents"],
                "incident_recall": sc.get("incident_recall"), "provenance": rep.data.get("provenance"),
                "detector": _score_detector(rep.data.get("provenance") or {}),
                "answer_key": {"file": Path(self.settings.clip_set_path).name,
                               "events": [{k: e.get(k) for k in ("event_id", "type", "camera_ids", "t_start", "t_end",
                                                                 "object_ids", "zone_id", "notes")}
                                          for e in key.get("events", [])],
                               "incidents": key.get("incidents", [])}}


def _score_detector(prov: dict) -> str | None:
    """Weights file behind a score: predictions dir -> its recording -> that recording's meta.json (D-065). Recordings
    made before the setting was stored came from yolo11n.pt. None when the chain is broken."""
    from config import PROJECT_ROOT

    pred = prov.get("predictions")
    if not pred:
        return None
    meta = PROJECT_ROOT / pred / "meta.json"
    if not meta.is_file():
        return None
    run = json.loads(meta.read_text(encoding="utf-8")).get("run")
    rmeta = PROJECT_ROOT / run / "meta.json" if run else None
    if rmeta is None or not rmeta.is_file():
        return None
    sub = (json.loads(rmeta.read_text(encoding="utf-8")).get("config") or {}).get("weights_subpath") or "weights/yolo11n.pt"
    return Path(sub).name


def _phraser_available(settings: Settings) -> bool:
    from services.chatbot_service import make_phraser
    return make_phraser(settings) is not None


_REGISTRY: dict[tuple, Any] = {}


def _registry(settings: Settings):  # type: ignore[no-untyped-def]
    key = (str(settings.calibration_path), settings.working_width, settings.working_height)
    if key not in _REGISTRY:
        from infrastructure.camera_manager import CameraRegistry
        from services.correlation import HomographyGroundProjector

        reg = CameraRegistry.from_file(Path(settings.calibration_path))
        _REGISTRY[key] = (reg, HomographyGroundProjector(reg, (settings.working_width, settings.working_height)),
                          reg.ground_overlap())
    return _REGISTRY[key]


# ------------------------------------------------------------------------------------------- the app

def create_app(db_path: Path | None = None, web_dist: Path | None = None, launcher: Any = None) -> Starlette:
    """db_path None → VS_APP_DB or the demo manifest's database (server.data.db.resolve_db). `launcher` (main.py demo
    only) enables PLAY: runs written into this app's database."""
    api = Api(db_path if db_path is not None else db.resolve_db(), launcher=launcher)
    dist = web_dist or WEB_DIST
    r = "/api/runs/{run}"
    routes = [
        Route("/api/meta", api.meta),
        Route("/api/play", api.play_status, methods=["GET"]),
        Route("/api/play", api.play_start, methods=["POST"]),
        Route(r, api.run),
        Route(r + "/events", api.events),
        Route(r + "/events/{event}", api.event),
        Route(r + "/incidents", api.incidents),
        Route(r + "/overlays", api.overlays),
        Route(r + "/map", api.map),
        Route(r + "/agents", api.agents),
        Route(r + "/routing", api.routing),
        Route(r + "/traces", api.traces),
        Route(r + "/chat", api.chat, methods=["POST"]),
        Route(r + "/how", api.how),
        Route(r + "/how/bus", api.how_bus),
        Route(r + "/how/tour/{event}", api.how_tour),
        Route(r + "/how/perception", api.how_perception),
        Route(r + "/how/trigger", api.how_trigger),
        Route(r + "/how/reasoning", api.how_reasoning),
        Route(r + "/how/memory", api.how_memory),
        Route(r + "/how/correlation", api.how_correlation),
        Route("/api/reports/{kind}", api.report),
        Mount("/frames", app=StaticFiles(directory=db.frames_dir(), check_dir=False), name="frames"),
    ]

    async def spa(request: Request) -> Response:
        """The built React app; any client route falls back to index.html."""
        rel = request.path_params.get("path", "")
        if rel == "api" or rel.startswith("api/"):  # an unknown API path is an error, never the app's index page
            return _error(404, f"no API route /{rel}", "http")
        target = (dist / rel).resolve()
        if rel and target.is_file() and dist.resolve() in target.parents:
            return FileResponse(target)
        index = dist / "index.html"
        if index.is_file():
            return FileResponse(index)
        return Response("The web app is not built. Run: npm --prefix web ci && npm --prefix web run build",
                        media_type="text/plain", status_code=503)

    routes.append(Route("/{path:path}", spa))

    async def http_error(request: Request, exc: HTTPException) -> Response:
        return _error(exc.status_code, str(exc.detail), "http")

    async def any_error(request: Request, exc: Exception) -> Response:
        log.exception("request failed: %s", request.url.path)
        return _error(500, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}".rstrip(": "),
                      type(exc).__name__)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):  # type: ignore[no-untyped-def]
        try:
            yield
        finally:  # a run the app started does not outlive the app
            if api.launcher is not None:
                api.launcher.stop()

    app = Starlette(routes=routes, exception_handlers={HTTPException: http_error, Exception: any_error},
                    lifespan=lifespan)
    app.state.api = api
    app.state.started = time.time()
    return app
