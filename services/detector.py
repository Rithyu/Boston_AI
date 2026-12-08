"""Object detector: interface plus an Ultralytics YOLO implementation.

Detection is synchronous and CPU-bound. Perception calls it on the
dedicated detector thread with one image per camera (a batch of 4).

Process-level safety for Ultralytics, set before it is imported:
  YOLO_AUTOINSTALL=false  never pip-install packages at runtime
  YOLO_OFFLINE=1          no network: weights must already be on disk;
                          disables Ultralytics analytics for this process
Both are set with setdefault, so an explicit environment value wins.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from models.messages import BoundingBox


def coco_labels() -> list[str]:
    """The 80 COCO class names in class-id order, read from the Ultralytics package's own coco.yaml.

    No weights are loaded and nothing is downloaded. yolo11n.pt is COCO-trained; that its names equal this
    list is checked by a test against the real weights (tests/unit/test_verifier.py). The Verifier uses it to
    tell "no track of a class the detector knows" (evidence of absence) from "a class the detector cannot see".
    """
    import importlib.util

    import yaml

    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("ultralytics is not installed")
    names = yaml.safe_load((Path(spec.submodule_search_locations[0]) / "cfg/datasets/coco.yaml").read_text())["names"]
    return [names[k] for k in sorted(names)]


def weights_labels(weights: Path) -> list[str]:
    """Every class name a weights file can output, in class-id order (D-065).

    The Verifier needs the vocabulary of the detector that produced the recorded tracks, not of today's default:
    a run recorded with yolo11n.pt is checked against COCO, one recorded with the YOLOE weights against the baked
    vocabulary. Reads the names stored in the weights; for yolo11n.pt (COCO-trained, test_verifier checks the
    equality) the package's coco.yaml stands in when the file is not on this machine. Nothing is downloaded."""
    weights = Path(weights)
    if weights.is_file():
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import YOLO

        names = YOLO(str(weights), task="detect").names
        return [names[k] for k in sorted(names)]
    if weights.name == "yolo11n.pt":
        return coco_labels()
    raise FileNotFoundError(f"weights not found at {weights}; their class names cannot be read")


class RawDetection(BaseModel):
    """Detector output before Perception wraps it in an ObjectDetection message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bbox: BoundingBox
    label: str
    class_id: int = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


class Detector(ABC):
    @property
    @abstractmethod
    def labels(self) -> Sequence[str]: ...

    @abstractmethod
    def detect_batch(self, images: Sequence[np.ndarray]) -> list[list[RawDetection]]:
        """One inference over the images (one per camera). Synchronous.
        Boxes are in each input image's pixel coordinates."""

    @abstractmethod
    def warmup(self) -> None:
        """Run before timing so first-call overhead is not measured as latency."""


def boxes_to_detections(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, names: dict[int, str],
                        width: int, height: int) -> list[RawDetection]:
    """Convert detector arrays to RawDetections. Boxes are clipped to the image,
    and boxes that become degenerate after clipping are discarded."""
    out: list[RawDetection] = []
    for (x1, y1, x2, y2), c, k in zip(xyxy.tolist(), conf.tolist(), cls.tolist()):
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            continue
        k = int(k)
        out.append(RawDetection(bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2), label=names.get(k, str(k)),
                                class_id=k, confidence=float(min(1.0, max(0.0, c)))))
    return out


class DeviceUnavailable(RuntimeError):
    """The configured detector device does not exist on this machine. Never silently fall back: a
    report labelled mps must have run on mps."""


def check_device(device: str) -> None:
    """Raise DeviceUnavailable unless torch can run on `device` here."""
    import torch

    if device == "cpu":
        return
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise DeviceUnavailable("VS_DETECTOR_DEVICE=mps but torch reports MPS unavailable on this machine")
        return
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise DeviceUnavailable(f"VS_DETECTOR_DEVICE={device} but torch.cuda.is_available() is False")
        return
    raise DeviceUnavailable(f"unknown detector device {device!r}; use cpu, mps or cuda")


class YoloDetector(Detector):
    """Ultralytics YOLO in predict mode. Tracking is done separately per
    camera (services/tracker.py); see docs/DECISIONS.md D-022 for why
    model.track() is not used."""

    def __init__(self, weights: Path, *, imgsz: int = 640, conf: float = 0.25, device: str = "cpu",
                 torch_threads: int | None = None, classes: Sequence[int] | None = None):
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "1")
        weights = Path(weights)
        if not weights.is_file():
            how = ("bake them once with data/scripts/bake_yoloe.py, or copy the file from the machine that baked it"
                   if weights.name.startswith("yoloe") else
                   f"download once with: python -c \"from ultralytics import YOLO; YOLO('{weights.name}')\" "
                   f"(run in {weights.parent})")
            raise FileNotFoundError(f"YOLO weights not found at {weights}: {how}")
        import torch
        from ultralytics import YOLO

        check_device(device)
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        self._model = YOLO(str(weights), task="detect")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.classes = list(classes) if classes is not None else None
        self._names: dict[int, str] = {int(k): v for k, v in self._model.names.items()}
        self.weights_name = weights.name
        self.last_batch_s: float | None = None  # wall time of the latest detect_batch

    @property
    def labels(self) -> Sequence[str]:
        return [self._names[k] for k in sorted(self._names)]

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[list[RawDetection]]:
        if not images:
            return []
        t = time.perf_counter()
        results = self._model.predict(list(images), imgsz=self.imgsz, conf=self.conf, device=self.device,
                                      classes=self.classes, verbose=False)
        out = []
        for img, r in zip(images, results):
            b = r.boxes
            out.append(boxes_to_detections(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(),
                                           self._names, img.shape[1], img.shape[0]))
        self.last_batch_s = time.perf_counter() - t
        return out

    def warmup(self, n_images: int = 4, size: tuple[int, int] = (720, 1280)) -> None:
        blank = np.zeros((*size, 3), dtype=np.uint8)
        for _ in range(2):
            self.detect_batch([blank] * n_images)
        self.last_batch_s = None
