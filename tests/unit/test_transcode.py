"""data/scripts/transcode.py on short synthetic videos (needs ffmpeg on PATH)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import cv2
import pytest

from tests.synthetic import flat_frames, write_mp4

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")

_spec = importlib.util.spec_from_file_location(
    "transcode", Path(__file__).resolve().parents[2] / "data/scripts/transcode.py")
transcode = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(transcode)


@pytest.fixture()
def raw(tmp_path):
    # 3 s at 30 fps. Source frame i has grey level 4*i, so a working frame identifies its source frame.
    src = tmp_path / "raw"
    for cam in ("Camera_0000", "Camera_0001"):
        write_mp4(src / f"{cam}.mp4", flat_frames([4 * i for i in range(60)] + [240] * 30), fps=30)
    return src


def test_command_limits_input_and_sets_rate(tmp_path):
    cmd = transcode.build_command(Path("a.mp4"), Path("b.mp4"), duration_s=60, width=1280, height=720, fps=10, gop=10)
    assert cmd.index("-t") < cmd.index("-i")
    assert "fps=10,scale=1280:720:flags=area" in cmd
    assert cmd[cmd.index("-g") + 1] == "10"


def test_transcode_outputs_and_keeps_originals(raw, tmp_path):
    dst = tmp_path / "proc"
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    m = transcode.transcode_all(raw, dst, duration_s=2.0, width=80, height=60, fps=10)
    for cam in ("Camera_0000", "Camera_0001"):
        out = m["cameras"][cam]["output"]
        assert (out["width"], out["height"], out["frames"]) == (80, 60, 20)
        assert out["fps"] == 10
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == before
    assert m["originals_unchanged"] and (dst / "manifest.json").exists()
    # second run is idempotent
    m2 = transcode.transcode_all(raw, dst, duration_s=2.0, width=80, height=60, fps=10)
    assert m2["cameras"]["Camera_0000"]["action"] == "kept"


def test_working_frame_n_is_source_frame_3n(raw, tmp_path):
    dst = tmp_path / "proc"
    transcode.transcode_all(raw, dst, duration_s=2.0, width=80, height=60, fps=10)
    cap = cv2.VideoCapture(str(dst / "Camera_0000.mp4"))
    for n in range(20):
        ok, img = cap.read()
        assert ok
        assert abs(float(img.mean()) - 4 * 3 * n) <= 3, f"working frame {n} is not source frame {3 * n}"
    cap.release()


def test_source_shorter_than_duration_fails(raw, tmp_path):
    with pytest.raises(transcode.TranscodeError, match="shorter"):
        transcode.transcode_all(raw, tmp_path / "proc", duration_s=10, width=80, height=60, fps=10)


def test_missing_sources_fail(tmp_path):
    with pytest.raises(transcode.TranscodeError, match="no Camera_"):
        transcode.transcode_all(tmp_path, tmp_path / "out", duration_s=1, width=80, height=60, fps=10)
