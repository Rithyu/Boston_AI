"""Measured figures for the Performance page, read from the report JSON files (data/proc/reports). Pure functions,
no Streamlit. A value a report does not hold is None, shown as "not measured" or "not recorded"; nothing is filled
in from elsewhere. Every row carries the file it came from, the machine and the run condition."""

from __future__ import annotations

import re
from pathlib import Path

from server.data.sources import Report, load


def _reports(reports_dir: Path, pattern: str) -> list[Report]:
    out = [load(p) for p in sorted(Path(reports_dir).glob(pattern), key=lambda p: p.name)]
    return [r for r in out if r is not None]


def _machine(r: Report) -> str | None:
    m = r.data.get("machine")
    return m.get("label") if isinstance(m, dict) else None


def _common(r: Report) -> dict:
    return {"file": r.name, "machine": _machine(r), "condition": r.condition, "suspend_ok": r.suspend_ok}


def perception_rows(reports_dir: Path) -> list[dict]:
    """main.py perceive reports: detector batch time and throughput per device (stepped: every frame processed)."""
    rows = []
    for r in _reports(reports_dir, "perception_*.json"):
        rep = r.data.get("report") or {}
        det = rep.get("detect_batch_ms") or {}
        cams = rep.get("cameras") or []
        rows.append({**_common(r), "mode": rep.get("mode"), "device": rep.get("device"),
                     "torch_threads": rep.get("torch_threads"), "batches": rep.get("batches_total"),
                     "detect_p50_ms": det.get("p50"), "detect_p99_ms": det.get("p99"), "detect_n": det.get("n"),
                     "images_per_s": rep.get("aggregate_end_to_end_images_per_s"),
                     "per_camera_fps": {c["camera_id"]: c.get("end_to_end_fps") for c in cams},
                     "recorded": bool((r.data.get("args") or {}).get("record"))})
    return rows


def _slow_loop(r: Report) -> str | None:
    m = re.search(r"slow loop '([a-z]+)'", str(r.data.get("mode", "")))
    return m.group(1) if m else None


def live_rows(reports_dir: Path) -> list[dict]:
    """main.py live reports: real video at 1x with the slow loop beside it (the contention measurement).
    The device comes from the report's own detector block; older reports did not record it (None)."""
    rows = []
    for r in _reports(reports_dir, "live_*.json"):
        p = r.data.get("perception") or {}
        det = p.get("detect_batch_ms") or {}
        local = ((r.data.get("routing") or {}).get("latency_ms") or {}).get("local") or {}
        slow = _slow_loop(r)
        dropped = p.get("dropped_per_camera")
        decoded = p.get("decoded_per_camera")  # dropped = decoded - emitted, so dropped is a part of decoded
        cfg = r.data.get("config") or {}
        rows.append({**_common(r), "slow_loop": slow, "device": (r.data.get("detector") or {}).get("device"),
                     "local_model": cfg.get("vlm_local_model") if slow == "vlm" else None,
                     "detect_p50_ms": det.get("p50"), "detect_p99_ms": det.get("p99"),
                     "dropped_total": sum(dropped.values()) if isinstance(dropped, dict) else None,
                     "dropped_per_camera": dropped,
                     "decoded_total": sum(decoded.values()) if isinstance(decoded, dict) else None,
                     "vlm_p50_ms": local.get("p50") if slow == "vlm" else None,
                     "vlm_p99_ms": local.get("p99") if slow == "vlm" else None,
                     "vlm_n": local.get("n") if slow == "vlm" else None,
                     "requests": (r.data.get("routing") or {}).get("requests") or {},
                     "local_latencies_ms": [x["latency_ms"] for x in r.data.get("routing_log") or []
                                            if x.get("backend") == "local" and x.get("outcome") == "ok"
                                            and x.get("latency_ms") is not None] if slow == "vlm" else []})
    return rows


def bench_rows(reports_dir: Path) -> list[dict]:
    """main.py vlm-bench reports: sequential local calls with nothing else running."""
    rows = []
    for r in _reports(reports_dir, "vlm_bench_*.json"):
        s = r.data.get("summary") or {}
        rows.append({**_common(r), "model": r.data.get("model"), "n_calls": s.get("n_calls"), "n_ok": s.get("n_ok"),
                     "n_structured": s.get("n_structured"), "cold_ms": s.get("cold_start_backend_ms"),
                     "warm_p50_ms": s.get("warm_backend_ms_p50"), "warm_min_ms": s.get("warm_backend_ms_min"),
                     "warm_max_ms": s.get("warm_backend_ms_max"), "ollama_rss_mb_peak": s.get("ollama_rss_mb_peak")})
    return rows


def machines(*row_lists: list[dict]) -> list[str]:
    """Distinct machine labels among the reports found on this machine."""
    return sorted({r["machine"] for rows in row_lists for r in rows if r["machine"]})
