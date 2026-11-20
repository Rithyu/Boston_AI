"""Calibration parsing and derived geometry, on synthetic cameras with known pose."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from config import Settings
from infrastructure.camera_manager import CalibrationError, CameraRegistry


def look_at(C, yaw_deg, pitch_deg):
    """World->camera rotation for a camera at C, looking along yaw (from +x, CCW) and pitched down."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])  # camera x right, y down, z forward
    t = -R @ np.asarray(C, float)
    return R, t


def sensor(cid, C, yaw, pitch, w=1920, h=1080):
    K = np.array([[1000.0, 0, w / 2], [0, 1000.0, h / 2], [0, 0, 1]])
    R, t = look_at(C, yaw, pitch)
    E = np.hstack([R, t[:, None]])
    P = K @ E
    H = np.linalg.inv(P[:, [0, 1, 3]])
    return {"type": "camera", "id": cid, "coordinates": {"x": 0, "y": 0},
            "attributes": [{"name": "fps", "value": "30"}, {"name": "direction", "value": ""},
                           {"name": "frameWidth", "value": str(w)}, {"name": "frameHeight", "value": str(h)}],
            "intrinsicMatrix": K.tolist(), "extrinsicMatrix": E.tolist(), "cameraMatrix": P.tolist(),
            "homography": H.tolist()}, P


@pytest.fixture()
def doc():
    s1, _ = sensor("Camera_0001", (5.0, -2.0, 3.0), 120.0, 30.0)
    s0, _ = sensor("Camera_0000", (0.0, 0.0, 3.5), 200.0, 25.0)
    return {"calibrationType": "cartesian", "sensors": [s1, s0, {"type": "lidar", "id": "L1"}]}


def test_parse_sorted_and_non_cameras_ignored(doc):
    reg = CameraRegistry.from_dict(doc)
    assert reg.ids == ["Camera_0000", "Camera_0001"] and len(reg) == 2
    c = reg["Camera_0000"]
    assert (c.fps, c.frame_width, c.frame_height) == (30.0, 1920, 1080)


def test_derived_pose(doc):
    c = CameraRegistry.from_dict(doc)["Camera_0001"]
    assert np.allclose(c.position, (5.0, -2.0, 3.0), atol=1e-9)
    assert c.world_xy == pytest.approx((5.0, -2.0))
    assert c.heading_deg == pytest.approx(120.0)
    assert c.pitch_deg == pytest.approx(30.0)


def test_image_to_world_rescales_working_resolution(doc):
    s, P = sensor("Camera_0002", (1.0, 1.0, 3.0), 45.0, 30.0)
    c = CameraRegistry.from_dict({"sensors": [s]})["Camera_0002"]
    world = np.array([3.0, 2.5, 0.0, 1.0])
    u, v, w = P @ world
    u, v = u / w, v / w  # pixel at 1920x1080
    got = c.image_to_world(u / 1.5, v / 1.5, (1280, 720))
    assert got == pytest.approx((3.0, 2.5), abs=1e-6)
    wrong = c.image_to_world(u / 1.5, v / 1.5, (1920, 1080))  # forgetting the rescale gives a different point
    assert wrong is None or not np.allclose(wrong, (3.0, 2.5), atol=0.1)


def test_point_above_horizon_is_rejected(doc):
    c = CameraRegistry.from_dict(doc)["Camera_0000"]
    assert c.image_to_world(640, 0, (1280, 720)) is None  # top of image, pitch 25 deg, vfov ~57 deg


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["sensors"][0]["attributes"].pop(0), "missing field"),
    (lambda d: d["sensors"][0].update(homography=[[0, 0, 0]] * 3), "singular"),
    (lambda d: d["sensors"][0].update(extrinsicMatrix=[[1, 0, 0, 0]] * 3), "det"),
    (lambda d: d.update(sensors=[]), "no 'sensors'"),
    (lambda d: d["sensors"][1].update(id="Camera_0001"), "duplicate"),
])
def test_malformed_calibration_rejected(doc, mutate, match):
    d = copy.deepcopy(doc)
    mutate(d)
    with pytest.raises(CalibrationError, match=match):
        CameraRegistry.from_dict(d)


_real = Settings().calibration_path


@pytest.mark.needs_data
@pytest.mark.skipif(not _real.exists(), reason=f"real calibration not at {_real}")
def test_real_warehouse_026_calibration():
    reg = CameraRegistry.from_file(_real)
    assert reg.ids == ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"]
    for c in reg:
        assert (c.frame_width, c.frame_height, c.fps) == (1920, 1080, 30.0)
        assert 2.0 < c.position[2] < 5.0, "camera height should be a few units above the floor"
        assert 10 < c.pitch_deg < 60, "cameras look down"
        # homography is image->ground: matches the inverse of the ground-plane projection of K[R|t]
        G = (c.intrinsic @ c.extrinsic)[:, [0, 1, 3]]
        Hi = np.linalg.inv(G)
        assert np.allclose(c.homography / c.homography[2, 2], Hi / Hi[2, 2], rtol=1e-2, atol=1e-4)
