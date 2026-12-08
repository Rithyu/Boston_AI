"""Report files on disk (data/proc/reports): each loader returns the value with the file it came from. A value a file
does not hold is None ("not measured"); it is never computed from elsewhere or filled with zero."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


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


def clip_set(path: Path) -> dict:
    """The answer key (data/annotations/wh026.json), read as stored."""
    return json.loads(path.read_text(encoding="utf-8"))


def triage_runs(reports_dir: Path) -> list[Report]:
    """The newest realtime replay and the newest live VLM run: the runs whose routing log shows triage at work."""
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
