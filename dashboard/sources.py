"""Everything the results view shows, read from files on disk (rule 8). Nothing here is typed in.

Each loader returns the value together with where it came from: the file name and, for timed runs, whether
the run was controlled per docs/TESTING.md 4a. A value a file does not hold is returned as None and shown as
"not measured" (or "not in any report"); it is never computed from elsewhere or filled with zero.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class Report:
    path: Path
    data: dict

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def condition(self) -> str:
        """Controlled / uncontrolled per TESTING.md 4a, as recorded in the report itself."""
        c = self.data.get("condition")
        if not isinstance(c, dict):
            return "condition not recorded (run predates TESTING.md 4a)"
        if c.get("controlled"):
            return "controlled"
        return f"uncontrolled ({', '.join(c.get('interfering') or [])} running)"

    @property
    def suspend_ok(self) -> bool | None:
        s = self.data.get("suspend")
        return None if not isinstance(s, dict) or s.get("run_invalid") is None else not s["run_invalid"]


def latest(directory: Path, pattern: str) -> Path | None:
    files = sorted(Path(directory).glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load(path: Path | None) -> Report | None:
    if path is None or not path.is_file():
        return None
    return Report(path, json.loads(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ header

def tests_summary(reports_dir: Path) -> dict | None:
    """From the newest pytest JUnit XML in the reports folder (`pytest --junitxml`)."""
    p = latest(reports_dir, "pytest_*.xml")
    if p is None:
        return None
    suite = ET.parse(p).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    a = suite.attrib  # type: ignore[union-attr]
    return {"tests": int(a["tests"]), "failures": int(a["failures"]), "errors": int(a["errors"]),
            "skipped": int(a["skipped"]), "timestamp": a.get("timestamp", ""), "source": p.name}


def commit(root: Path = PROJECT_ROOT) -> dict | None:
    """HEAD read from .git; uncommitted paths from `git status --porcelain` (the working tree on disk)."""
    git = root / ".git"
    head = git / "HEAD"
    if not head.is_file():
        return None
    ref = head.read_text(encoding="utf-8").strip()
    sha, branch = ref, None
    if ref.startswith("ref: "):
        branch = ref[5:].split("/")[-1]
        ref_file = git / ref[5:]
        if ref_file.is_file():
            sha = ref_file.read_text(encoding="utf-8").strip()
        else:
            packed = (git / "packed-refs").read_text(encoding="utf-8") if (git / "packed-refs").is_file() else ""
            m = re.search(rf"^([0-9a-f]{{40}}) {re.escape(ref[5:])}$", packed, re.M)
            sha = m.group(1) if m else None  # type: ignore[assignment]
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                               timeout=10).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        dirty = None
    return {"sha": sha, "branch": branch, "uncommitted": None if dirty is None else len(dirty), "source": ".git/HEAD"}


def phases(progress: Path) -> list[dict]:
    """Each '## Phase ...' heading of docs/PROGRESS.md with its status, verbatim."""
    out = []
    for line in progress.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (Phase [^.]*?)(?: \([^)]*\))?\.\s*Status:\s*(.+)$", line)
        if m:
            out.append({"phase": m.group(1), "status": m.group(2).strip()})
    return out


# ------------------------------------------------------------------ videos and labels

def clip_set(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def annotated_videos(annotated_dir: Path, camera_ids: list[str]) -> dict[str, Path]:
    return {c: annotated_dir / f"{c}_annotated.mp4" for c in camera_ids if (annotated_dir / f"{c}_annotated.mp4").is_file()}


def annotating_run(reports_dir: Path) -> Report | None:
    """The newest perception report written with --annotate: the run that produced the annotated clips."""
    for p in sorted(Path(reports_dir).glob("perception_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        r = load(p)
        if r is not None and r.data.get("annotated") is True:
            return r
    return None


# ------------------------------------------------------------------ contention (live runs)

def live_runs(reports_dir: Path) -> tuple[Report | None, Report | None]:
    return load(latest(reports_dir, "live_stub_*.json")), load(latest(reports_dir, "live_vlm_*.json"))


def has_vlm(r: Report) -> bool:
    used = (r.data.get("routing") or {}).get("models_used") or {}
    return any(not k.endswith(":stub") for k in used)


# ------------------------------------------------------------------ triage (routing log)

def triage_runs(reports_dir: Path) -> list[Report]:
    out = [load(latest(reports_dir, "pipeline_vlm_realtime_*.json")), load(latest(reports_dir, "live_vlm_*.json"))]
    return [r for r in out if r is not None and r.data.get("routing_log") is not None]


def priority_table(r: Report) -> list[dict]:
    """Per priority: distinct events sent to a VLM, and how many got at least one answer."""
    sent: dict[int, set] = defaultdict(set)
    answered: dict[int, set] = defaultdict(set)
    for row in r.data["routing_log"]:
        sent[row["priority"]].add(row["event_id"])
        if row["outcome"] == "ok":
            answered[row["priority"]].add(row["event_id"])
    return [{"priority": p, "answered": len(answered[p]), "sent": len(sent[p])} for p in sorted(sent)]


def answered_latency_ms(r: Report, backend: str) -> list[float]:
    return [row["latency_ms"] for row in r.data["routing_log"]
            if row["backend"] == backend and row["outcome"] == "ok" and row["latency_ms"] is not None]


def first_requests(r: Report) -> int:
    """Requests that passed the gate and coalescing (fallback and escalation re-sends excluded)."""
    return len({row["event_id"] for row in r.data["routing_log"]})


def calls_per_s(latencies_ms: list[float]) -> float | None:
    """Serial capacity of one backend: 1 / median measured call latency. None when nothing was measured."""
    return 1000.0 / statistics.median(latencies_ms) if latencies_ms else None


def reported_cloud_rpm(progress: Path) -> int | None:
    """The owner's note of the free-tier limit, as written in docs/PROGRESS.md. Reported, not measured."""
    m = re.search(r"reported ~(\d+) requests per minute", progress.read_text(encoding="utf-8"))
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------ scoring

def score_report(reports_dir: Path) -> Report | None:
    return load(latest(reports_dir, "score_*.json"))
