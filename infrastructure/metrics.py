"""Measurement helpers. A statistic over zero samples is None ("not
measured"), never 0 (rule 8)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


@dataclass(frozen=True)
class Summary:
    n: int
    p50: float | None
    p99: float | None
    mean: float | None

    @classmethod
    def of(cls, values: Sequence[float]) -> Summary:
        return cls(n=len(values), p50=percentile(values, 50), p99=percentile(values, 99),
                   mean=float(np.mean(values)) if values else None)


def rate(count: int, seconds: float) -> float | None:
    """count / seconds, or None when nothing was timed."""
    return count / seconds if count > 0 and seconds > 0 else None


def fmt(v: float | None, digits: int = 1) -> str:
    return "not measured" if v is None else f"{v:.{digits}f}"
