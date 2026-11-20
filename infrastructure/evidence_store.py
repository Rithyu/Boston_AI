"""Turns EvidenceRefs into pixels on the slow loop.

For prerecorded sources a FRAME/CLIP ref already identifies its pixels
(video file + frame index), so the fast loop creates refs at zero cost and
never encodes images. The slow loop calls `load_jpegs` when a VLM needs
the pixels, and `persist` when an event is recorded, so the dashboard and
chatbot can show a still without re-decoding video. A future live-camera
store must persist at capture time instead. Agents are unaffected because
they only see this interface.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models.events import EvidenceKind
from models.messages import EvidenceRef


class EvidenceStore(ABC):
    @abstractmethod
    async def load_jpegs(self, refs: Sequence[EvidenceRef], max_side_px: int) -> list[bytes]:
        """JPEG bytes for each ref (a CLIP is sampled to a few frames).
        Runs decoding in an executor."""

    @abstractmethod
    async def persist(self, ref: EvidenceRef) -> EvidenceRef:
        """Materialise a still to disk; returns an IMAGE_FILE ref."""

    @abstractmethod
    def exists(self, ref: EvidenceRef) -> bool:
        """The referenced file exists and the frame index is in range.
        Used by the Verifier."""


class VideoEvidenceStore(EvidenceStore):
    """Prerecorded sources: seeks the source video by frame index (Phase 4).

    Decoding runs on this store's own single-thread executor, never the detector's and never the shared
    default executor, so evidence loading cannot queue ahead of perception (ARCHITECTURE section 3).
    `uri` is relative to the data root. Images are downscaled so the long edge is at most max_side_px.
    """

    def __init__(self, data_root: Path, *, jpeg_quality: int = 85, persist_dir: Path | None = None):
        self.data_root = Path(data_root)
        self.jpeg_quality = jpeg_quality
        self.persist_dir = persist_dir
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
        self.frames_loaded = 0

    def _path(self, ref: EvidenceRef) -> Path:
        return self.data_root / ref.uri

    def _read_many(self, refs: Sequence[EvidenceRef], max_side_px: int) -> list[bytes]:
        """One VideoCapture per video file, frames read in index order: sequential reads replace a seek when the
        next wanted frame is close ahead (a seek decodes from the previous keyframe anyway)."""
        import cv2

        out: dict[int, bytes] = {}
        by_uri: dict[str, list[tuple[int, EvidenceRef]]] = {}
        for i, r in enumerate(refs):
            if r.kind is EvidenceKind.IMAGE_FILE:
                img = cv2.imread(str(self._path(r)))
                if img is None:
                    raise FileNotFoundError(f"cannot read {r.uri}")
                out[i] = self._encode(img, r, max_side_px)
            else:
                by_uri.setdefault(r.uri, []).append((i, r))
        for uri, items in by_uri.items():
            cap = cv2.VideoCapture(str(self.data_root / uri))
            try:
                pos = None  # index of the frame the next read() returns
                for i, r in sorted(items, key=lambda x: x[1].frame_index or 0):
                    want = int(r.frame_index or 0)
                    if pos is None or want < pos or want - pos > 12:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, want)
                        pos = want
                    while pos < want:
                        if not cap.grab():
                            break
                        pos += 1
                    ok, img = cap.read()
                    pos += 1
                    if not ok or img is None:
                        raise FileNotFoundError(f"cannot read frame {want} of {uri}")
                    out[i] = self._encode(img, r, max_side_px)
            finally:
                cap.release()
        return [out[i] for i in range(len(refs))]

    def _encode(self, img, ref: EvidenceRef, max_side_px: int) -> bytes:  # type: ignore[no-untyped-def]
        import cv2

        h, w = img.shape[:2]
        scale = max_side_px / max(h, w)
        if scale < 1.0:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise ValueError(f"JPEG encode failed for {ref.uri}#{ref.frame_index}")
        self.frames_loaded += 1
        return buf.tobytes()

    async def load_jpegs(self, refs: Sequence[EvidenceRef], max_side_px: int) -> list[bytes]:
        if any(r.kind is EvidenceKind.CLIP for r in refs):
            raise ValueError("pass FRAME refs (services/frame_selection.py); a whole clip is never sent")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._read_many, list(refs), max_side_px)

    async def persist(self, ref: EvidenceRef) -> EvidenceRef:
        if self.persist_dir is None:
            raise RuntimeError("persist_dir not configured")
        data = (await self.load_jpegs([ref], max_side_px=4096))[0]
        rel = Path(self.persist_dir) / f"{ref.camera_id}_{ref.frame_index:06d}.jpg"
        out = self.data_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return EvidenceRef(kind=EvidenceKind.IMAGE_FILE, camera_id=ref.camera_id, uri=rel.as_posix(),
                           t_start_unix=ref.t_start_unix, t_end_unix=ref.t_end_unix)

    def exists(self, ref: EvidenceRef) -> bool:
        p = self._path(ref)
        if not p.is_file():
            return False
        if ref.kind is EvidenceKind.IMAGE_FILE:
            return True
        import cv2

        cap = cv2.VideoCapture(str(p))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        last = ref.frame_end_index if ref.frame_end_index is not None else ref.frame_index
        return last is not None and 0 <= last < n

    def close(self) -> None:
        self._executor.shutdown(wait=True)
