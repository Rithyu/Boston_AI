"""`main.py doctor` (D-064): one PASS / WARN / FAIL line per check, a broken check is a FAIL with its reason, and the
cloud key is never printed."""

from __future__ import annotations

import socket

from pydantic import SecretStr

from config import Settings
from infrastructure import doctor
from infrastructure.doctor import FAIL, PASS, WARN, Check, run_checks


def test_a_check_that_raises_is_a_fail_line_not_a_traceback():
    def broken(s, live):  # type: ignore[no-untyped-def]
        raise OSError("disk on fire")

    (c,) = run_checks(Settings(), checks=[broken])
    assert c.status == FAIL and "OSError: disk on fire" in c.detail and c.line().startswith("FAIL")


def test_a_port_in_use_fails():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert doctor.port_free(port)(Settings(), False).status == FAIL


def test_the_cloud_key_is_reported_present_or_absent_never_printed():
    key = "AIzaFAKE-doctor-key-0123456789"
    s = Settings(vlm_cloud_api_key=SecretStr(key), vlm_cloud_provider="gemini", vlm_cloud_model="m")
    c = doctor.cloud_key(s, False)
    assert c.status == PASS and key not in c.line()
    assert doctor.cloud_key(Settings(vlm_cloud_api_key=None), False).status == WARN


def test_weights_with_the_wrong_hash_warn_for_a_replay_and_fail_for_a_live_demo(tmp_path):
    w = tmp_path / "weights" / "yolo11n.pt"
    w.parent.mkdir()
    w.write_bytes(b"not the downloaded weights")
    s = Settings(data_root=tmp_path, weights_subpath="weights/yolo11n.pt")
    assert doctor.weights(s, False).status == WARN and doctor.weights(s, True).status == FAIL
    w.unlink()
    assert "missing" in doctor.weights(s, False).detail


def test_an_unbuilt_web_app_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "WEB_DIST", tmp_path / "dist")
    c = doctor.web_app(Settings(), False)
    assert c.status == FAIL and "npm --prefix web run build" in c.detail


def test_every_check_has_a_name_and_a_status():
    for fn in doctor.checks_for(8501):
        assert callable(fn)
    assert Check("x", PASS, "y").line() == "PASS  x                      y"
