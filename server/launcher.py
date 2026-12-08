"""Starts a run from the demo app's PLAY button (Review Phase 2 Step 6, D-064).

Only an app started by `main.py demo` has one: it writes into that app's own database (a fresh copy of the demo
database, never demo.db itself). One run at a time, as a subprocess of this machine's Python:

  replay  `main.py replay --db <db>`: the recorded SceneStates through the real agents at 1x, model answers replayed
          from the recording (no model, no network). The default.
  live    `main.py live --slow vlm --db <db>`: the video files through YOLO and the configured local model at 1x.

The command line is fixed here; a request only picks one of the two modes. The subprocess's output goes to a log file
next to the database; the page shows only whether the run is going and its exit code, never the log or a traceback.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from config import PROJECT_ROOT

MODES = ("replay", "live")


def default_argv(mode: str, db: Path) -> list[str]:
    main = str(PROJECT_ROOT / "main.py")
    if mode == "replay":
        return [sys.executable, main, "replay", "--db", str(db)]
    return [sys.executable, main, "live", "--slow", "vlm", "--db", str(db)]


class RunLauncher:
    def __init__(self, db: Path, *, log_path: Path | None = None,
                 argv_for: Callable[[str, Path], list[str]] = default_argv):
        self.db = db
        self.log_path = log_path or db.with_name(db.stem + "_play.log")
        self.argv_for = argv_for
        self._proc: subprocess.Popen | None = None
        self._mode: str | None = None
        self._started: float | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict:
        code = None if self._proc is None else self._proc.poll()
        return {"enabled": True, "running": self.running, "mode": self._mode, "started_wall": self._started,
                "exit_code": code, "log": self.log_path.name, "modes": list(MODES)}

    def start(self, mode: str) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if self.running:
            raise RuntimeError(f"a {self._mode} run is already going")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("ab")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {mode}\n".encode())
        log.flush()
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # the log is complete even if the run is stopped
            self._proc = subprocess.Popen(self.argv_for(mode, self.db), cwd=PROJECT_ROOT, stdout=log,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        finally:
            log.close()  # the child holds its own handle
        self._mode, self._started = mode, time.time()
        return self.status()

    def stop(self) -> None:
        if self.running:
            assert self._proc is not None
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
