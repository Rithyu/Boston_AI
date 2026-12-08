"""The detector vocabulary file (config/detector_classes.yaml, D-065): the class names baked into the YOLOE weights.

Read by the bake script and by the Reasoner's label hint. The detector itself reads its names from the weights, so
a weights file baked with another list is still described correctly at run time."""

from __future__ import annotations

from pathlib import Path

import yaml

from config import PROJECT_ROOT

VOCAB_FILE = PROJECT_ROOT / "config" / "detector_classes.yaml"


def load_vocabulary(path: Path = VOCAB_FILE) -> list[str]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    names = [str(n).strip() for n in data.get("classes") or []]
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{path}: 'classes' must be a non-empty list of distinct names")
    return names
