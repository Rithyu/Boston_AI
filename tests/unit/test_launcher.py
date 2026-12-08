"""PLAY (D-064): server.launcher.RunLauncher and the /api/play endpoints. The launched command is a tiny Python
one-liner here, so no test runs the pipeline, a model or the network."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from server.app import create_app
from server.launcher import RunLauncher, default_argv

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "wh026.db"


def quick(seconds: float):  # type: ignore[no-untyped-def]
    return lambda mode, db: [sys.executable, "-c", f"import time; print('{mode}'); time.sleep({seconds})"]


def wait_done(launcher: RunLauncher, timeout: float = 10.0) -> dict:
    end = time.time() + timeout
    while launcher.running and time.time() < end:
        time.sleep(0.05)
    return launcher.status()


def test_the_command_line_is_fixed_per_mode_and_writes_into_the_app_database(tmp_path):
    db = tmp_path / "replay.db"
    replay, live = default_argv("replay", db), default_argv("live", db)
    assert replay[0] == sys.executable and replay[2:] == ["replay", "--db", str(db)]
    assert live[2:] == ["live", "--slow", "vlm", "--db", str(db)]


def test_one_run_at_a_time_and_its_exit_code_is_reported(tmp_path):
    lz = RunLauncher(tmp_path / "replay.db", argv_for=quick(0.4))
    with pytest.raises(ValueError):
        lz.start("anything")
    s = lz.start("replay")
    assert s["running"] is True and s["mode"] == "replay" and s["started_wall"] is not None
    with pytest.raises(RuntimeError):
        lz.start("live")
    done = wait_done(lz)
    assert done["running"] is False and done["exit_code"] == 0
    assert "replay" in lz.log_path.read_text()  # the output goes to the log file, not to the page


def test_stop_ends_a_running_process(tmp_path):
    lz = RunLauncher(tmp_path / "replay.db", argv_for=quick(60))
    lz.start("replay")
    lz.stop()
    assert lz.running is False and lz.status()["exit_code"] is not None


def test_play_is_off_unless_the_app_was_started_by_demo(tmp_path):
    c = TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    s = c.get("/api/play").json()
    assert s["enabled"] is False and "main.py demo" in s["why"]
    r = c.post("/api/play", json={"mode": "replay"})
    assert r.status_code == 409 and r.json()["type"] == "http"


def test_play_starts_only_from_this_app_with_a_json_body(tmp_path):
    lz = RunLauncher(tmp_path / "replay.db", argv_for=quick(0.3))
    c = TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist", launcher=lz), raise_server_exceptions=False)
    assert c.get("/api/play").json()["enabled"] is True
    assert c.post("/api/play", json={"mode": "replay"}, headers={"origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/play", content="mode=replay",
                  headers={"content-type": "application/x-www-form-urlencoded"}).status_code == 415
    assert c.post("/api/play", json={"mode": "rm -rf"}).status_code == 400
    r = c.post("/api/play", json={"mode": "replay"}, headers={"origin": "http://testserver"})
    assert r.status_code == 202 and r.json()["running"] is True
    assert c.post("/api/play", json={"mode": "replay"}).status_code == 409  # one at a time
    wait_done(lz)
    assert c.get("/api/play").json()["exit_code"] == 0


def test_a_run_says_whether_it_is_live_or_replays_recorded_answers(tmp_path):
    c = TestClient(create_app(FIXTURE, web_dist=tmp_path / "no-dist"), raise_server_exceptions=False)
    run = c.get("/api/meta").json()["default_run"]
    r = c.get(f"/api/runs/{run}").json()
    assert r["live"] is False and r["recorded_answers"] is False and r["interrupted"] is False and r["replay"] is None
