"""Read-only access to a memory database for the JSON API (Review Phase 2 Step 4b).

Every function opens nothing itself: it takes an open read-only SqliteRepository (`open_db`) and returns plain
dicts and lists, so the API can cache them and tests can call them on the fixture database. A value the database
does not hold comes back as None (JSON null), which the front end renders as "not measured"; nothing is filled with 0.
Scene seconds are `t_unix - scene_t0`, where scene_t0 is derived from a stored track observation
(t_unix - frame_index / fps), so seconds line up with player frames.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from config import PROJECT_ROOT, Settings
from database.sqlite_repository import SqliteRepository, open_read_only

AGENT_ORDER = ("perception", "trigger", "router", "reasoner", "verifier", "memory")


def demo_dir() -> Path:
    """The demo bundle written by `main.py precompute` (read per call, so VS_DATA_ROOT in tests applies)."""
    return Settings().data_path("proc/demo")


def manifest() -> dict | None:
    p = demo_dir() / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def frames_dir() -> Path:
    """Where `main.py precompute` put the player frames (the manifest says; default proc/demo/frames)."""
    m = manifest()
    return PROJECT_ROOT / m["frames_dir"] if m and m.get("frames_dir") else demo_dir() / "frames"


def resolve_db() -> Path | None:
    """VS_APP_DB if set (main.py app --db, tests), else the demo database from `main.py precompute`."""
    env = os.environ.get("VS_APP_DB")
    if env:
        return Path(env)
    m = manifest()
    return PROJECT_ROOT / m["db"] if m else None


def open_db(path: Path) -> SqliteRepository:
    return open_read_only(path)


def db_stamp(path: Path) -> float:
    """Cache key part: changes whenever a run writes (the WAL file moves first)."""
    stamps = [p.stat().st_mtime for p in (path, Path(str(path) + "-wal")) if p.exists()]
    return max(stamps) if stamps else 0.0


# ------------------------------------------------------------------------------------------------ runs

def runs(repo: SqliteRepository) -> list[dict]:
    return repo.runs()


def run_info(repo: SqliteRepository, run_id: str) -> dict:
    """What every page header states: mode, machine, condition, slow-loop models, code version."""
    row = next((r for r in repo.runs() if r["run_id"] == run_id), None)
    if row is None:
        raise KeyError(run_id)
    cfg = json.loads(row["config_json"] or "{}")
    art = repo.artifact(run_id, "run") or {}
    cond = art.get("condition") or {}
    machine = (art.get("machine") or {}).get("label")
    models = [r[0] for r in repo.con.execute(
        "SELECT DISTINCT backend || ':' || model FROM reasoning_results r JOIN events e ON e.event_id = r.event_id "
        "WHERE e.run_id=? ORDER BY 1", (run_id,))]
    if not cond:
        condition = None
    elif cond.get("controlled"):
        condition = "controlled"
    else:
        condition = f"uncontrolled ({', '.join(cond.get('interfering') or [])} running)"
    return {"run_id": run_id, "playback_mode": row["playback_mode"], "started_wall": row["started_wall"],
            "ended_wall": row["ended_wall"], "code_version": row["code_version"], "machine": machine,
            "condition": condition, "models": models, "fps": cfg.get("working_fps"),
            "configured_local_model": cfg.get("vlm_local_model"), "source_run": art.get("source_run"),
            "finished": row["ended_wall"] is not None,
            # Where the run's frames came from: `main.py live` decodes the video files at 1x (live_*); every other
            # run replays recorded SceneStates. replay_recorded_* runs also replay recorded model answers (D-063).
            "live": run_id.startswith("live_"), "recorded_answers": run_id.startswith("replay_recorded"),
            "replay": art.get("replay"), "detector": _detector(art, cfg, run_id)}


def _detector(art: dict, cfg: dict, run_id: str) -> str | None:
    """The detector weights file a run's tracks came from (D-065), or None when nothing records it. Runs written
    before Step 7 name no detector; their recording's meta.json does (no setting there means yolo11n.pt)."""
    if art.get("detector"):
        return str(art["detector"])
    if run_id.startswith("live_"):
        sub = cfg.get("weights_subpath")
        return Path(sub).name if sub else None
    src = art.get("source_run")
    if not src:
        return None
    meta = PROJECT_ROOT / src / "meta.json"
    if not meta.is_file():
        return None
    sub = (json.loads(meta.read_text(encoding="utf-8")).get("config") or {}).get("weights_subpath") or "weights/yolo11n.pt"
    return Path(sub).name


def scene_t0(repo: SqliteRepository, run_id: str, fps: float) -> float | None:
    row = repo.con.execute("SELECT t_unix, frame_index FROM track_observations WHERE run_id=? ORDER BY t_unix LIMIT 1",
                           (run_id,)).fetchone()
    if row is not None:
        return float(row[0]) - int(row[1]) / fps
    span = repo.run_time_range(run_id)
    if span:
        return span[0]
    # A run that has only just started (PLAY) has stored nothing yet: its clock origin is the configured scene start,
    # the same t0_unix the clock gives frame 0 (and the value the first observation would give above).
    run = next((r for r in repo.runs() if r["run_id"] == run_id), None)
    t0 = json.loads(run["config_json"] or "{}").get("t0_unix") if run else None
    return float(t0) if t0 is not None else None


# ---------------------------------------------------------------------------------------------- events

def ground_tracks(repo: SqliteRepository, run_id: str) -> dict | None:
    """The run's floor-plane tracks (D-066), as stored with its incidents; None when the run has none."""
    return repo.artifact(run_id, "ground_tracks")


def global_ids(repo: SqliteRepository, run_id: str) -> dict[str, str]:
    """Local track id -> floor-plane global id ("G3"); identity tentative. Empty when the run has no ground tracks."""
    doc = ground_tracks(repo, run_id) or {}
    return {m["track_id"]: g["gid"] for g in doc.get("global_tracks", []) for m in g.get("members", [])}


def events(repo: SqliteRepository, run_id: str, t0: float) -> list[dict]:
    """One row per event: trigger facts, the last routing decision, the reasoning answer and the verdict."""
    rows = repo.con.execute(
        "SELECT e.event_id, e.event_type, e.status, e.primary_camera_id, e.t_start_unix, e.t_end_unix, "
        "e.detected_unix, e.trigger_reason, e.priority, e.zone_id, "
        "(SELECT route FROM routing_decisions d WHERE d.event_id=e.event_id ORDER BY decided_wall DESC LIMIT 1), "
        "(SELECT reason_code FROM routing_decisions d WHERE d.event_id=e.event_id ORDER BY decided_wall DESC LIMIT 1), "
        "(SELECT backend || ':' || model FROM reasoning_results r WHERE r.event_id=e.event_id AND r.error IS NULL "
        " ORDER BY created_wall DESC LIMIT 1), "
        "(SELECT description FROM reasoning_results r WHERE r.event_id=e.event_id AND r.error IS NULL "
        " ORDER BY created_wall DESC LIMIT 1), "
        "(SELECT verdict FROM verification_results v WHERE v.event_id=e.event_id ORDER BY created_wall DESC LIMIT 1), "
        "(SELECT group_concat(track_id, ' ') FROM event_objects o WHERE o.event_id=e.event_id), "
        "(SELECT incident_id FROM incident_events i WHERE i.event_id=e.event_id LIMIT 1) "
        "FROM events e WHERE e.run_id=? ORDER BY e.t_start_unix, e.event_id", (run_id,)).fetchall()
    out = []
    gids = global_ids(repo, run_id)
    for (eid, typ, status, cam, ts, te, det, reason, prio, zone, route, code, model, desc, verdict, objs,
         inc) in rows:
        out.append({"event_id": eid, "type": typ, "status": status, "camera": cam, "t_start": ts - t0,
                    "t_end": te - t0, "detected": det - t0, "reason": reason, "priority": prio, "zone": zone,
                    "route": route, "reason_code": code, "model": model, "description": desc, "verdict": verdict,
                    "tracks": (objs or "").split(), "incident_id": inc,
                    "global_ids": sorted({gids[t] for t in (objs or "").split() if t in gids}, key=lambda g: int(g[1:]))})
    return out


def event_detail(repo: SqliteRepository, event_id: str) -> dict | None:
    rec = repo.get_event(event_id)
    if rec is None:
        return None
    return {"record": rec, "routing": repo.routing_history(event_id), "reasoning": repo.reasoning_attempts(event_id),
            "verifications": repo.verifications(event_id)}


def incidents(repo: SqliteRepository, run_id: str, t0: float) -> list[dict]:
    by_id = {e["event_id"]: e for e in events(repo, run_id, t0)}
    out = []
    for inc in repo.incidents(run_id):
        members = sorted((by_id[e] for e in inc.event_ids if e in by_id), key=lambda e: (e["t_start"], e["camera"]))
        gids = sorted({g for e in members for g in e["global_ids"]}, key=lambda g: int(g[1:]))
        out.append({"incident_id": inc.message_id, "identity_status": inc.identity_status.value,
                    "same_object": inc.same_object, "cameras": inc.camera_ids, "rationale": inc.rationale,
                    "events": members, "global_ids": gids})
    return out


# ------------------------------------------------------------------------------------------- overlays

def overlays(repo: SqliteRepository, run_id: str) -> dict[str, dict[int, list]]:
    """Per camera, per frame index: [track number, label, x1, y1, x2, y2, state, global id or None] in
    working-resolution pixels. The global id is the floor-plane track (D-066), identity tentative."""
    out: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    gids = global_ids(repo, run_id)
    for tid, label, fi, x1, y1, x2, y2, state in repo.con.execute(
            "SELECT o.track_id, t.label, o.frame_index, o.x1, o.y1, o.x2, o.y2, o.state FROM track_observations o "
            "JOIN tracks t ON t.run_id=o.run_id AND t.track_id=o.track_id WHERE o.run_id=? ORDER BY o.frame_index",
            (run_id,)):
        cam, num = tid.rsplit(":", 1)
        out[cam][int(fi)].append([int(num), label, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), state,
                                  gids.get(tid)])
    return {c: dict(v) for c, v in out.items()}


def frames_available(camera_ids: list[str], n: int | None = None) -> dict[str, int]:
    """JPEG frames on disk per camera (main.py precompute); 0 when not extracted."""
    root = frames_dir()
    return {c: len(list((root / c).glob("*.jpg"))) if (root / c).is_dir() else 0 for c in camera_ids}


# -------------------------------------------------------------------------------------- agents and hops

def agent_status(repo: SqliteRepository, run_id: str) -> list[dict]:
    """The latest status sample per agent, in pipeline order."""
    rows = repo.con.execute(
        "SELECT agent, loop, state, detail, counters_json, metrics_json, scene_unix, seq FROM agent_status_log s "
        "WHERE run_id=? AND seq = (SELECT max(seq) FROM agent_status_log WHERE run_id=s.run_id AND agent=s.agent)",
        (run_id,)).fetchall()
    by = {r[0]: {"agent": r[0], "loop": r[1], "state": r[2], "detail": r[3], "counters": json.loads(r[4]),
                 "metrics": json.loads(r[5]), "scene_unix": r[6], "seq": r[7]} for r in rows}
    return [by[a] for a in AGENT_ORDER if a in by] + [v for k, v in by.items() if k not in AGENT_ORDER]


def routing_rows(repo: SqliteRepository, run_id: str, t0: float) -> list[dict]:
    rows = repo.con.execute(
        "SELECT d.event_id, e.event_type, e.primary_camera_id, e.t_start_unix, d.route, d.reason_code, d.reason, "
        "d.fallback_from, (SELECT latency_ms FROM reasoning_results r WHERE r.event_id=d.event_id "
        " ORDER BY created_wall DESC LIMIT 1), (SELECT CASE WHEN error IS NULL THEN 'answered' ELSE error END "
        " FROM reasoning_results r WHERE r.event_id=d.event_id ORDER BY created_wall DESC LIMIT 1) "
        "FROM routing_decisions d JOIN events e ON e.event_id=d.event_id WHERE e.run_id=? ORDER BY d.decided_wall",
        (run_id,)).fetchall()
    return [{"event_id": r[0], "type": r[1], "camera": r[2], "t_start": r[3] - t0, "route": r[4], "reason_code": r[5],
             "reason": r[6], "fallback_from": r[7], "latency_ms": r[8], "outcome": r[9]} for r in rows]


def hops(repo: SqliteRepository, run_id: str, event_id: str) -> list[dict]:
    rows = repo.con.execute("SELECT hop_index, agent, action, message_type, ms_since_prev FROM trace_hops "
                            "WHERE run_id=? AND event_id=? ORDER BY hop_index", (run_id, event_id)).fetchall()
    return [{"hop": r[0], "agent": r[1], "action": r[2], "message_type": r[3], "ms_since_prev": r[4]} for r in rows]


def traced_events(repo: SqliteRepository, run_id: str) -> list[tuple[str, int]]:
    """Events with a stored trace, longest first (the ones that reached the slow loop come first)."""
    return [(r[0], r[1]) for r in repo.con.execute(
        "SELECT event_id, count(*) n FROM trace_hops WHERE run_id=? GROUP BY event_id ORDER BY n DESC, event_id",
        (run_id,))]


def ground_points(repo: SqliteRepository, run_id: str, projector, every: int = 5) -> list[dict]:
    """Bottom-centre of each track box projected to the ground, every `every` frames (calibration homography)."""
    from models.messages import BoundingBox

    out = []
    for tid, label, fi, x1, y1, x2, y2 in repo.con.execute(
            "SELECT o.track_id, t.label, o.frame_index, o.x1, o.y1, o.x2, o.y2 FROM track_observations o JOIN tracks t "
            "ON t.run_id=o.run_id AND t.track_id=o.track_id WHERE o.run_id=? AND o.frame_index % ? = 0",
            (run_id, every)):
        p = projector.to_world(tid.rsplit(":", 1)[0], BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2))
        if p is not None:
            out.append({"track_id": tid, "label": label, "frame": fi, "x": p[0], "y": p[1]})
    return out


def status_series(repo: SqliteRepository, run_id: str, t0: float) -> list[dict]:
    """Every stored status sample: wall seconds since the first sample (`wall_s`), scene time (`t`, None before the
    first frame), agent, state and counters. In a stepped replay the scene finishes in seconds while the slow loop
    keeps working, so wall time is the axis that shows the work."""
    rows = repo.con.execute("SELECT emitted_at_unix, scene_unix, agent, state, counters_json FROM agent_status_log "
                            "WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    w0 = rows[0][0] if rows else 0.0
    return [{"wall_s": r[0] - w0, "t": (r[1] - t0) if r[1] is not None else None, "agent": r[2], "state": r[3],
             "counters": json.loads(r[4])} for r in rows]
