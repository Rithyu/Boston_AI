"""Camera calibration: parse calibration.json, expose per-camera geometry.

Verified on Warehouse_026 (2026-11-19):
  * cameraMatrix == K @ [R|t] (up to scale), with det(R) = +1.
  * `homography` maps IMAGE pixels at the calibration resolution
    (frameWidth x frameHeight, here 1920x1080) to the WORLD ground plane z=0.
    It equals inv(P[:, [0, 1, 3]]).
  * `coordinates` is (0,0) and `direction` is empty for every sensor, so the
    position and heading are derived: centre C = -Rᵀt, optical axis = R[2].
  * World units are the calibration's own. Camera heights of 2.95-3.6
    suggest metres, but the file does not state a unit.

Working-resolution pixels (1280x720) are rescaled to calibration resolution
before the homography is applied. `image_to_world` takes the image size
explicitly so the caller cannot forget.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CalibrationError(ValueError):
    pass


def _mat(v: object, shape: tuple[int, int], name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise CalibrationError(f"{name} must be a finite {shape} matrix, got {a.shape}")
    return a


class CameraCalibration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    camera_id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    fps: float = Field(gt=0)
    frame_width: int = Field(gt=0, description="Calibration (source) resolution")
    frame_height: int = Field(gt=0)
    intrinsic: np.ndarray   # K, 3x3
    extrinsic: np.ndarray   # [R|t], 3x4, world -> camera
    homography: np.ndarray  # 3x3, image(calibration px) -> world ground plane

    @field_validator("intrinsic", mode="before")
    @classmethod
    def _k(cls, v: np.ndarray) -> np.ndarray:
        return _mat(v, (3, 3), "intrinsic")

    @field_validator("extrinsic", mode="before")
    @classmethod
    def _e(cls, v: np.ndarray) -> np.ndarray:
        e = _mat(v, (3, 4), "extrinsic")
        if not math.isclose(float(np.linalg.det(e[:, :3])), 1.0, abs_tol=1e-3):
            raise CalibrationError("extrinsic rotation must have det(R) = 1")
        return e

    @field_validator("homography", mode="before")
    @classmethod
    def _h(cls, v: np.ndarray) -> np.ndarray:
        h = _mat(v, (3, 3), "homography")
        if abs(np.linalg.det(h)) < 1e-15:
            raise CalibrationError("homography is singular")
        return h

    # ---- derived geometry -------------------------------------------------

    @property
    def rotation(self) -> np.ndarray:
        return self.extrinsic[:, :3]

    @property
    def position(self) -> tuple[float, float, float]:
        """Camera centre in world coordinates, C = -Rᵀt."""
        c = -self.rotation.T @ self.extrinsic[:, 3]
        return (float(c[0]), float(c[1]), float(c[2]))

    @property
    def world_xy(self) -> tuple[float, float]:
        x, y, _ = self.position
        return (x, y)

    @property
    def optical_axis(self) -> tuple[float, float, float]:
        """Unit viewing direction in world coordinates (third row of R)."""
        a = self.rotation[2]
        a = a / np.linalg.norm(a)
        return (float(a[0]), float(a[1]), float(a[2]))

    @property
    def heading_deg(self) -> float:
        """Viewing direction projected onto the ground plane, degrees
        counter-clockwise from world +x, in [0, 360)."""
        ax, ay, _ = self.optical_axis
        return math.degrees(math.atan2(ay, ax)) % 360.0

    @property
    def pitch_deg(self) -> float:
        """Angle of the optical axis below the horizon (positive = looking down)."""
        _, _, az = self.optical_axis
        return -math.degrees(math.asin(max(-1.0, min(1.0, az))))

    def image_to_world(self, u: float, v: float, image_size: tuple[int, int]) -> tuple[float, float] | None:
        """Project pixel (u, v) of an image of `image_size` = (width, height)
        onto the ground plane. Returns None for points at or above the horizon."""
        w, h = image_size
        sx, sy = self.frame_width / w, self.frame_height / h
        p = self.homography @ np.array([u * sx, v * sy, 1.0])
        if abs(p[2]) < 1e-12:
            return None
        x, y = p[0] / p[2], p[1] / p[2]
        # A point behind the camera projects "through" the plane: reject it.
        cx, cy, _ = self.position
        ax, ay, _ = self.optical_axis
        if (x - cx) * ax + (y - cy) * ay <= 0:
            return None
        return (float(x), float(y))


class CameraRegistry:
    """All cameras of a scene, keyed by camera_id, in sorted id order."""

    def __init__(self, cameras: list[CameraCalibration]):
        ids = [c.camera_id for c in cameras]
        if len(ids) != len(set(ids)):
            raise CalibrationError("duplicate camera ids in calibration")
        self._cams = {c.camera_id: c for c in sorted(cameras, key=lambda c: c.camera_id)}

    @classmethod
    def from_file(cls, path: Path) -> CameraRegistry:
        try:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise CalibrationError(f"cannot read {path}: {e}") from e
        return cls.from_dict(doc)

    @classmethod
    def from_dict(cls, doc: dict) -> CameraRegistry:
        sensors = doc.get("sensors")
        if not isinstance(sensors, list) or not sensors:
            raise CalibrationError("calibration has no 'sensors' list")
        cams = []
        for s in sensors:
            if s.get("type") != "camera":
                continue
            sid = s.get("id", "<missing id>")
            attrs = {a.get("name"): a.get("value") for a in s.get("attributes", [])}
            try:
                cams.append(CameraCalibration(
                    camera_id=s["id"],
                    fps=float(attrs["fps"]),
                    frame_width=int(attrs["frameWidth"]),
                    frame_height=int(attrs["frameHeight"]),
                    intrinsic=s["intrinsicMatrix"],
                    extrinsic=s["extrinsicMatrix"],
                    homography=s["homography"],
                ))
            except KeyError as e:
                raise CalibrationError(f"{sid}: missing field {e}") from e
            except (TypeError, ValueError) as e:
                raise CalibrationError(f"{sid}: {e}") from e
        if not cams:
            raise CalibrationError("calibration has no camera sensors")
        return cls(cams)

    def __getitem__(self, camera_id: str) -> CameraCalibration:
        return self._cams[camera_id]

    def __iter__(self):
        return iter(self._cams.values())

    def __len__(self) -> int:
        return len(self._cams)

    @property
    def ids(self) -> list[str]:
        return list(self._cams)

    def summary(self) -> list[dict[str, object]]:
        return [
            {"camera_id": c.camera_id, "fps": c.fps, "frame_size": (c.frame_width, c.frame_height),
             "world_xy": tuple(round(v, 3) for v in c.world_xy), "height": round(c.position[2], 3),
             "heading_deg": round(c.heading_deg, 1), "pitch_deg": round(c.pitch_deg, 1)}
            for c in self
        ]
