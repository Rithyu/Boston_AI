"""Rule 9: configuration from environment; the API key never appears in output."""

from __future__ import annotations

import json

from config import Settings

KEY = "sk-test-DO-NOT-LEAK-0123456789"


def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("VS_WORKING_FPS", "5")
    monkeypatch.setenv("VS_PLAYBACK_MODE", "realtime")
    s = Settings(_env_file=None)
    assert s.working_fps == 5.0 and s.playback_mode == "realtime"


def test_api_key_never_rendered(monkeypatch):
    monkeypatch.setenv("VS_VLM_CLOUD_API_KEY", KEY)
    s = Settings(_env_file=None)
    assert s.vlm_cloud_api_key.get_secret_value() == KEY
    for text in (repr(s), str(s), json.dumps(s.safe_dump()), s.model_dump_json()):
        assert KEY not in text
    assert s.safe_dump()["vlm_cloud_api_key_configured"] is True
    assert "vlm_cloud_api_key" not in s.safe_dump()


def test_relative_data_root_rejected(monkeypatch):
    import pytest
    from pydantic import ValidationError

    monkeypatch.setenv("VS_DATA_ROOT", "../data")
    with pytest.raises(ValidationError, match="absolute"):
        Settings(_env_file=None)


def test_paths_resolve_from_data_root_not_cwd(monkeypatch, tmp_path):
    import os

    import pytest

    from config import PathOutsideDataRoot

    root = tmp_path / "dataroot"
    monkeypatch.setenv("VS_DATA_ROOT", str(root))
    s = Settings(_env_file=None)
    a = s.video_path("Camera_0000")
    monkeypatch.chdir(tmp_path)  # changing the working directory changes nothing
    assert Settings(_env_file=None).video_path("Camera_0000") == a
    assert a == (root / "proc/wh026_60s_5fps/Camera_0000.mp4").resolve()
    assert s.data_rel(a) == "proc/wh026_60s_5fps/Camera_0000.mp4"
    assert s.data_path(s.data_rel(a)) == a
    with pytest.raises(PathOutsideDataRoot):
        s.data_rel(tmp_path / "elsewhere.mp4")
    with pytest.raises(ValueError):
        s.data_path("C:/absolute.mp4" if os.name == "nt" else "/absolute.mp4")
    assert s.repo_path("config/triggers.yaml").parent.name == "config"


def test_detector_device_is_validated(monkeypatch):
    import pytest
    from pydantic import ValidationError

    monkeypatch.setenv("VS_DETECTOR_DEVICE", "mps")
    assert Settings(_env_file=None).detector_device == "mps"
    monkeypatch.setenv("VS_DETECTOR_DEVICE", "gpu")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
