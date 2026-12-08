"""Data for the "How it works" visualizer (/how, Review Phase 2 Step 5). Pure functions over one run's stored rows.

Every figure here is a stored row or a count of stored rows; nothing is estimated. What is not stored says so:
`None` for a value, or a `note` naming the table that would hold it. The channel table comes from the code itself
(infrastructure/event_bus.CHANNELS), so the diagram cannot drift from the bus it draws.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from database.sqlite_repository import SqliteRepository
from infrastructure.event_bus import CHANNELS

AGENTS = ("perception", "trigger", "router", "reasoner", "verifier", "memory")
FILES = {
    "perception": "agents/perception_agent.py", "trigger": "agents/trigger_agent.py",
    "router": "agents/router_agent.py", "reasoner": "agents/reasoner_agent.py",
    "verifier": "agents/verifier_agent.py", "memory": "agents/memory_agent.py",
}
SKIP_FIRST = ("stale", "low_track_quality", "coalesced", "no_backend")


# ------------------------------------------------------------------------------------------------ topology

def topology() -> dict:
    """The bus channels between the six pipeline agents, straight from CHANNELS, and the ones left out (and why)."""
    shown, left_out = [], []
    for s in CHANNELS:
        producers = [p.value for p in s.producers]
        consumers = [c.value for c in s.consumers]
        if all(p in AGENTS for p in producers) and all(c in AGENTS for c in consumers):
            shown.append({"name": s.name, "message_type": s.message_type, "from": producers[0], "to": consumers,
                          "capacity": s.capacity, "policy": s.policy.value, "loop": s.producer_side.value,
                          "note": s.note})
        else:
            who = sorted(set(producers + consumers) - set(AGENTS))
            left_out.append({"name": s.name, "why": f"connects {', '.join(who)}, outside the six pipeline agents"})
    return {"agents": [{"agent": a, "file": FILES[a]} for a in AGENTS], "channels": shown, "left_out": left_out,
            "source": "infrastructure/event_bus.py CHANNELS"}


# --------------------------------------------------------------------------------------------------- bus log

def bus(repo: SqliteRepository, run_id: str) -> dict:
    """The run's bus log as compact columns for the replay: seconds since the first publish (perf_counter), channel,
    consumer, accepted, and the event the message belongs to. A fan-out publish is logged once per consumer queue in
    the spec's consumer order, so the k-th entry of one message on a topic went to the k-th consumer."""
    topo = topology()
    chans = {c["name"]: c for c in topo["channels"]}
    names = list(chans)
    rows = repo.con.execute(
        "SELECT topic, message_id, published_perf, accepted, event_id FROM bus_log WHERE run_id=? ORDER BY seq",
        (run_id,)).fetchall()
    if not rows:
        return {"channels": names, "t": [], "c": [], "to": [], "ok": [], "ev": [], "events": [], "span_s": None,
                "left_out": {}, "n": 0}
    p0 = min(r[2] for r in rows)
    seen: Counter = Counter()
    ev_index: dict[str, int] = {}
    t, c, to, ok, ev = [], [], [], [], []
    left: Counter = Counter()
    for topic, mid, perf, accepted, eid in rows:
        if topic not in chans:
            left[topic] += 1
            continue
        k = seen[(topic, mid)]
        seen[(topic, mid)] += 1
        consumers = chans[topic]["to"]
        t.append(round(perf - p0, 4))
        c.append(names.index(topic))
        to.append(consumers[min(k, len(consumers) - 1)])
        ok.append(int(accepted))
        ev.append(ev_index.setdefault(eid, len(ev_index)) if eid else -1)
    return {"channels": names, "t": t, "c": c, "to": to, "ok": ok, "ev": ev, "events": list(ev_index),
            "span_s": round(max(r[2] for r in rows) - p0, 3), "left_out": dict(left), "n": len(t),
            "clock": "perf_counter seconds since the run's first publish (bus_log.published_perf)"}


# ------------------------------------------------------------------------------------------------- triage

def _routing_log(repo: SqliteRepository, run_id: str) -> list[dict]:
    return repo.artifact(run_id, "routing_log") or []


def triage(repo: SqliteRepository, run_id: str) -> dict:
    """The funnel (every candidate, the router's first decision, what happened to each one sent), arrival of sends
    against answers over wall time, and the per-priority table, all from routing_decisions, reasoning_results,
    verification_results and the run's routing log."""
    events = [r[0] for r in repo.con.execute("SELECT event_id FROM events WHERE run_id=? ORDER BY t_start_unix",
                                             (run_id,))]
    decisions: dict[str, list[tuple]] = defaultdict(list)
    for eid, route, code, wall in repo.con.execute(
            "SELECT d.event_id, d.route, d.reason_code, d.decided_wall FROM routing_decisions d "
            "JOIN events e ON e.event_id=d.event_id WHERE e.run_id=? ORDER BY d.decided_wall", (run_id,)):
        decisions[eid].append((route, code, wall))
    answered = {eid: wall for eid, wall in repo.con.execute(
        "SELECT r.event_id, min(r.created_wall) FROM reasoning_results r JOIN events e ON e.event_id=r.event_id "
        "WHERE e.run_id=? AND r.error IS NULL GROUP BY r.event_id", (run_id,))}
    failed = {r[0] for r in repo.con.execute(
        "SELECT r.event_id FROM reasoning_results r JOIN events e ON e.event_id=r.event_id "
        "WHERE e.run_id=? AND r.error IS NOT NULL", (run_id,))}
    verified = {r[0] for r in repo.con.execute(
        "SELECT v.event_id FROM verification_results v JOIN events e ON e.event_id=v.event_id WHERE e.run_id=?",
        (run_id,))}

    first: Counter = Counter()
    after: Counter = Counter()
    sent_at, dropped_at = [], []
    for eid in events:
        ds = decisions.get(eid, [])
        if not ds:
            first["no_decision"] += 1
            continue
        route, code, wall = ds[0]
        if route in ("local", "cloud"):
            first[f"sent_{route}"] += 1
            sent_at.append(wall)
            if eid in answered:
                after["answered"] += 1
            else:
                later = next((d for d in ds[1:] if d[0] == "skip"), None)
                if later:
                    after[later[1]] += 1
                    dropped_at.append(later[2])
                else:
                    after["failed" if eid in failed else "no_answer_stored"] += 1
        else:
            first[code] += 1
    sent_n = sum(v for k, v in first.items() if k.startswith("sent_"))

    walls = sent_at + list(answered.values()) + dropped_at
    w0 = min(walls) if walls else 0.0

    def cumulative(ts: list[float]) -> list[list[float]]:
        return [[round(w - w0, 3), i + 1] for i, w in enumerate(sorted(ts))]

    log = _routing_log(repo, run_id)
    sent_p: dict[int, set] = defaultdict(set)
    ans_p: dict[int, set] = defaultdict(set)
    for row in log:
        sent_p[row["priority"]].add(row["event_id"])
        if row.get("outcome") == "ok":
            ans_p[row["priority"]].add(row["event_id"])
    return {
        "candidates": len(events), "first": dict(first), "sent": sent_n, "after_send": dict(after),
        "verified": len(verified & set(events)),
        "arrival": {"sent": cumulative(sent_at), "answered": cumulative(list(answered.values())),
                    "dropped": cumulative(dropped_at),
                    "clock": "wall seconds since the first send (routing_decisions.decided_wall, "
                             "reasoning_results.created_wall)"},
        "priority": [{"priority": p, "sent": len(sent_p[p]), "answered": len(ans_p[p])} for p in sorted(sent_p)],
        "source": "routing_decisions, reasoning_results, verification_results, run_artifacts.routing_log",
    }


# ------------------------------------------------------------------------------------------- calculator basis

def local_call_ms(repo: SqliteRepository, run_id: str) -> dict:
    """Median and count of this run's answered local model calls (routing log latency_ms); None when none was
    measured. The stub slow loop is not a model, and a replayed answer (model "recorded:…", D-063) only waited out a
    recorded latency, so neither counts as a model latency."""
    rows = [r for r in _routing_log(repo, run_id) if r.get("backend") == "local" and r.get("outcome") == "ok"
            and r.get("model") not in (None, "stub") and not str(r.get("model")).startswith("recorded:")]
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    models = sorted({r["model"] for r in rows})
    return {"p50_ms": statistics.median(lat) if lat else None, "n": len(lat), "models": models}


def scene_seconds(repo: SqliteRepository, run_id: str, fps: float) -> float | None:
    """Scene length the run covered: (highest frame index + 1) / fps from track_observations."""
    row = repo.con.execute("SELECT max(frame_index) FROM track_observations WHERE run_id=?", (run_id,)).fetchone()
    return None if row is None or row[0] is None else (int(row[0]) + 1) / fps


# ------------------------------------------------------------------------------------------------ the tour

def answer_key_overlaps(event: dict, key_events: list[dict]) -> list[str]:
    """Answer-key events of the same type, camera and zone whose time span overlaps this event's. An overlap, not
    the scoring rule's match (that is temporal IoU, on the Scoreboard)."""
    out = []
    for k in key_events:
        if (k.get("type") == event["type"] and event["camera"] in (k.get("camera_ids") or [])
                and (k.get("zone_id") or None) == (event.get("zone") or None)
                and k["t_start"] <= event["t_end"] and event["t_start"] <= k["t_end"]):
            out.append(k["event_id"])
    return out


def tour_choices(events: list[dict], traced: list[tuple[str, int]], key_events: list[dict]) -> dict:
    """Events with a stored trace, longest trace first. Default: the earliest zone entry among the longest traces
    (zone_entry is the exhaustive type), else the earliest of the longest."""
    hops = dict(traced)
    rows = [{**{k: e[k] for k in ("event_id", "type", "camera", "t_start", "t_end", "zone", "verdict", "tracks")},
             "hops": hops[e["event_id"]], "answer_key": answer_key_overlaps(e, key_events)}
            for e in events if e["event_id"] in hops]
    rows.sort(key=lambda r: (-r["hops"], r["t_start"]))
    longest = rows[0]["hops"] if rows else 0
    top = [r for r in rows if r["hops"] == longest]
    zone = [r for r in top if r["type"] == "zone_entry"]
    default = (zone or top)[0]["event_id"] if top else None
    return {"default": default, "events": rows}


def tour(repo: SqliteRepository, run_id: str, event_id: str, t0: float, fps: float) -> list[dict]:
    """Each stored hop of one event with the message behind it, as stored. SceneState and ReasoningRequest are not
    stored whole: their hop shows the stored row that carries the same facts, and says which."""
    hops = repo.con.execute(
        "SELECT hop_index, agent, action, message_id, message_type, ms_since_prev FROM trace_hops "
        "WHERE run_id=? AND event_id=? ORDER BY hop_index", (run_id, event_id)).fetchall()
    cand = repo.con.execute("SELECT candidate_json, t_start_unix FROM events WHERE event_id=?", (event_id,)).fetchone()
    log = {r.get("request_id"): r for r in _routing_log(repo, run_id)}
    out = []
    for hop, agent, action, mid, mtype, ms in hops:
        message, table, note = None, None, None
        if mtype == "EventCandidate" and cand:
            message, table = json.loads(cand[0]), "events.candidate_json"
        elif mtype in ("RoutingDecision", "ReasoningResult", "VerificationResult", "IncidentRecord"):
            row = repo.con.execute("SELECT json FROM message_json WHERE message_id=?", (mid,)).fetchone()
            if row:
                message, table = json.loads(row[0]), "message_json"
        elif mtype == "ReasoningRequest" and mid in log:
            message, table = log[mid], "run_artifacts.routing_log"
            note = "The request itself is not stored; this is its routing-log row (same request_id)."
        elif mtype == "SceneState" and cand:
            tracks = [r[0] for r in repo.con.execute("SELECT track_id FROM event_objects WHERE event_id=? "
                                                     "ORDER BY track_id", (event_id,))]
            row = None
            if tracks:
                row = repo.con.execute(
                    "SELECT track_json, frame_index FROM track_observations WHERE run_id=? AND track_id=? "
                    "ORDER BY abs(t_unix - ?) LIMIT 1", (run_id, tracks[0], cand[1])).fetchone()
            if row:
                message, table = json.loads(row[0]), "track_observations.track_json"
                note = (f"SceneState messages are not stored whole; this is the stored track {tracks[0]} at frame "
                        f"{row[1]}, as the SceneState carried it.")
        if message is None:
            note = note or f"No stored copy of this {mtype}."
        out.append({"hop": hop, "agent": agent, "action": action, "message_type": mtype, "message_id": mid,
                    "ms_since_prev": ms, "message": message, "table": table, "note": note})
    return out


def key_events(path: Path) -> list[dict]:
    """The answer key's events (data/annotations/wh026.json), read as stored; [] when the file is absent."""
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8")).get("events", [])


# ---------------------------------------------------------------------------------- chapter 3: perception

def source_run_dir(repo: SqliteRepository, run_id: str, project_root: Path) -> Path | None:
    """The recorded perception run this run replayed (run artifact `source_run`), if it is on disk."""
    src = (repo.artifact(run_id, "run") or {}).get("source_run")
    if not src:
        return None
    p = Path(src) if Path(src).is_absolute() else project_root / src
    return p if p.is_dir() else None


def perception(repo: SqliteRepository, run_id: str, camera: str, frame: int, fps: float, t0: float,
               project_root: Path, reports_dir: Path) -> dict:
    """One frame through perception. With the recorded SceneStates on disk (stepped replays): the detector's raw
    boxes, the tracks, and the SceneState exactly as stored. Without them: the stored tracks only, and the raw
    detections are reported as not stored. A filmstrip of the tracks one second apart around the frame."""
    out: dict = {"camera": camera, "frame": frame, "t_s": frame / fps, "detections": None, "scene_state": None,
                 "file": None, "detector": None, "timing": None}
    src = source_run_dir(repo, run_id, project_root)
    if src is not None and (src / f"{camera}.jsonl").is_file():
        for line in (src / f"{camera}.jsonl").read_text(encoding="utf-8").splitlines():
            s = json.loads(line)
            if s["frame"]["frame_index"] == frame:
                out["scene_state"] = s
                out["detections"] = [{"label": d["label"], "confidence": d["confidence"], "bbox": d["bbox"]}
                                     for d in s["frame"]["detections"]]
                break
        out["file"] = str((src / f"{camera}.jsonl").relative_to(project_root)) if src.is_relative_to(project_root) \
            else str(src / f"{camera}.jsonl")
        meta_path = src / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cfg, args = meta.get("config") or {}, meta.get("args") or {}
            out["detector"] = {"weights": Path(cfg.get("weights_subpath") or "").name or None,
                               "imgsz": args.get("imgsz", cfg.get("detector_imgsz")), "conf": cfg.get("detector_conf"),
                               "device": args.get("device", cfg.get("detector_device")),
                               "tracker": Path(meta.get("tracker_config_path") or "").name or None,
                               "tracker_text": meta.get("tracker_config_text"), "source": f"{src.name}/meta.json"}
        stamp = src.name.split("_")[-1]
        from server.data import reports  # local import: reports imports sources, no cycle with how
        for row in reports.perception_rows(reports_dir):
            if stamp in row["file"]:
                out["timing"] = {k: row[k] for k in ("file", "device", "detect_p50_ms", "detect_p99_ms", "machine",
                                                     "condition")}
    tracks = repo.con.execute(
        "SELECT o.track_id, t.label, o.confidence, o.x1, o.y1, o.x2, o.y2, o.state FROM track_observations o "
        "JOIN tracks t ON t.run_id=o.run_id AND t.track_id=o.track_id "
        "WHERE o.run_id=? AND o.frame_index=? AND t.camera_id=? ORDER BY o.track_id", (run_id, frame, camera)).fetchall()
    out["tracks"] = [{"track_id": r[0], "label": r[1], "confidence": r[2], "bbox": [r[3], r[4], r[5], r[6]],
                      "state": r[7]} for r in tracks]
    step = max(1, round(fps))
    strip = []
    for f in range(frame - 2 * step, frame + 2 * step + 1, step):
        if f < 0:
            continue
        rows = repo.con.execute(
            "SELECT o.track_id, t.label, o.x1, o.y1, o.x2, o.y2, o.state FROM track_observations o "
            "JOIN tracks t ON t.run_id=o.run_id AND t.track_id=o.track_id "
            "WHERE o.run_id=? AND o.frame_index=? AND t.camera_id=?", (run_id, f, camera)).fetchall()
        strip.append({"frame": f, "t_s": f / fps,
                      "tracks": [{"track_id": r[0], "label": r[1], "bbox": [r[2], r[3], r[4], r[5]], "state": r[6]}
                                 for r in rows]})
    out["filmstrip"] = strip
    return out


# ------------------------------------------------------------------------------------- chapter 4: trigger

def trigger(repo: SqliteRepository, run_id: str, t0: float, fps: float, triggers_path: Path, clip_set_path: Path,
            data_root: Path) -> dict:
    """The rules as configured (config/triggers.yaml through TriggerConfig), the zones (the clip set's scene, the
    only part of it agents may read), every track's life per camera, and for each zone event's track its
    bottom-centre path with the inside/outside test the Trigger uses (agents.trigger_agent.point_in_polygon)."""
    from agents.trigger_agent import TriggerConfig, point_in_polygon
    from infrastructure.annotations import FileAnnotationSource

    cfg = TriggerConfig.from_file(triggers_path).model_dump(mode="json")
    scene = FileAnnotationSource(clip_set_path, data_root, verify_videos=False).load_scene()
    zones = {c.camera_id: [{"zone_id": z.zone_id, "name": getattr(z, "name", None), "polygon": [list(p) for p in z.polygon]}
                           for z in c.zones] for c in scene.cameras}
    tracks = [{"track_id": r[0], "camera": r[1], "label": r[2], "t_first": r[3] - t0, "t_last": r[4] - t0, "n": r[5]}
              for r in repo.con.execute(
                  "SELECT track_id, camera_id, label, first_seen_unix, last_seen_unix, n_observations FROM tracks "
                  "WHERE run_id=? ORDER BY camera_id, first_seen_unix", (run_id,))]
    paths: dict[str, dict] = {}
    for eid, tid, cam, zid in repo.con.execute(
            "SELECT e.event_id, o.track_id, e.primary_camera_id, e.zone_id FROM events e "
            "JOIN event_objects o ON o.event_id=e.event_id WHERE e.run_id=? AND e.zone_id IS NOT NULL", (run_id,)):
        poly = next((z["polygon"] for z in zones.get(cam, []) if z["zone_id"] == zid), None)
        if poly is None or tid in paths:
            continue
        pts = [[fi / fps, (x1 + x2) / 2, y2, point_in_polygon((x1 + x2) / 2, y2, poly)]
               for fi, x1, x2, y2 in repo.con.execute(
                   "SELECT frame_index, x1, x2, y2 FROM track_observations WHERE run_id=? AND track_id=? "
                   "ORDER BY frame_index", (run_id, tid))]
        paths[tid] = {"camera": cam, "zone_id": zid, "points": pts}
    return {"config": cfg, "zones": zones, "tracks": tracks, "zone_paths": paths,
            "source": f"{Path(triggers_path).name}, {Path(clip_set_path).name} (scene: cameras and zones only)"}


# ---------------------------------------------------------------------------- chapter 6: reasoner, verifier

def reasoning_setup(repo: SqliteRepository, run_id: str) -> dict:
    """What the Reasoner sends besides the frames, as the code has it: the system prompt the run's mode used and
    the question per event type. The per-request context facts are not stored."""
    from agents.reasoner_agent import SYSTEM_PROMPT, TEXT_SYSTEM_PROMPT
    from agents.router_agent import _QUESTIONS

    cfg = json.loads(repo.con.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0] or "{}")
    json_mode = cfg.get("vlm_local_json")
    return {"json_mode": json_mode,
            "system_prompt": None if json_mode is None else (SYSTEM_PROMPT if json_mode else TEXT_SYSTEM_PROMPT),
            "questions": dict(_QUESTIONS), "image_long_edge_px": cfg.get("vlm_image_long_edge_px"),
            "max_frames": cfg.get("vlm_local_max_images"),
            "verified_events": [r[0] for r in repo.con.execute(
                "SELECT v.event_id FROM verification_results v JOIN events e ON e.event_id=v.event_id "
                "WHERE e.run_id=? ORDER BY e.t_start_unix", (run_id,))]}


# ------------------------------------------------------------------------------------ chapter 7: memory

MEMORY_TABLES = ("events", "routing_decisions", "reasoning_results", "verification_results", "incidents",
                 "tracks", "track_observations", "bus_log", "trace_hops", "agent_status_log", "message_json")


def memory_counts(repo: SqliteRepository, run_id: str) -> list[dict]:
    """Rows per table for this run (joined through events where a table has no run_id)."""
    q = {
        "routing_decisions": "SELECT count(*) FROM routing_decisions d JOIN events e ON e.event_id=d.event_id WHERE e.run_id=?",
        "reasoning_results": "SELECT count(*) FROM reasoning_results r JOIN events e ON e.event_id=r.event_id WHERE e.run_id=?",
        "verification_results": "SELECT count(*) FROM verification_results v JOIN events e ON e.event_id=v.event_id WHERE e.run_id=?",
    }
    return [{"table": t, "rows": repo.con.execute(q.get(t, f"SELECT count(*) FROM {t} WHERE run_id=?"), (run_id,)).fetchone()[0]}
            for t in MEMORY_TABLES]


# ------------------------------------------------------------------------------- chapter 8: across cameras

_RATIONALE = re.compile(r"gap ([+-]?\d+(?:\.\d+)?) s, ground distance (\d+(?:\.\d+)?)")


def correlation(repo: SqliteRepository, run_id: str) -> dict:
    """The one-to-one correlator's settings (services.correlation.OneToOneConfig, the defaults the precompute uses)
    and each stored incident's gap and ground distance, read from its stored rationale (None if not in it)."""
    from services.correlation import OneToOneConfig

    incs = []
    for inc in repo.incidents(run_id):
        m = _RATIONALE.search(inc.rationale)
        incs.append({"incident_id": inc.message_id, "rationale": inc.rationale, "identity_status": inc.identity_status.value,
                     "gap_s": float(m.group(1)) if m else None, "distance": float(m.group(2)) if m else None})
    return {"config": OneToOneConfig().model_dump(), "incidents": incs, "source": "services/correlation.py OneToOneConfig"}
