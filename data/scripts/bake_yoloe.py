"""Bake the detector vocabulary into YOLOE weights, once (D-065).

YOLOE is open-vocabulary: it matches image regions against text embeddings of class names. The embeddings need the
MobileCLIP text encoder (data/weights/mobileclip_blt.ts) and the CLIP tokenizer package, which only this script
uses. They are installed outside the project's .venv, in data/weights/.bake_deps (pip install --target), so the
run-time environment equals requirements.txt. The baked weights carry the class names and their embeddings, so the
detector needs neither the encoder nor the network at run time (D-026).

    .venv/bin/python data/scripts/bake_yoloe.py
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WEIGHTS = ROOT / "data" / "weights"
DEPS = WEIGHTS / ".bake_deps"
BASE, OUT, ENCODER = WEIGHTS / "yoloe-11s-seg.pt", WEIGHTS / "yoloe-11s-wh026.pt", WEIGHTS / "mobileclip_blt.ts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    from infrastructure.detector_vocab import load_vocabulary

    missing = [p for p in (BASE, ENCODER, DEPS) if not p.exists()]
    if missing:
        print("missing: " + ", ".join(str(p.relative_to(ROOT)) for p in missing))
        return 2
    os.environ["YOLO_OFFLINE"] = "1"       # never download: the encoder is already in data/weights
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(DEPS))
    names = load_vocabulary()
    from ultralytics import YOLOE

    model = YOLOE(str(BASE))
    cwd = Path.cwd()
    os.chdir(WEIGHTS)  # the text model resolves the bare file name mobileclip_blt.ts from here
    try:
        model.set_classes(names, model.get_text_pe(names))
    finally:
        os.chdir(cwd)
    model.save(str(OUT))
    print(f"baked {names} into {OUT.relative_to(ROOT)}")
    for p in (BASE, ENCODER, OUT):
        print(f"  {p.name}: {p.stat().st_size:,} bytes, sha256 {sha256(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
