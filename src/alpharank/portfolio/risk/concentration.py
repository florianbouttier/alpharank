"""Security concentration of long-only, fully invested portfolios."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_WEIGHT_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class WeightConcentration:
    """Herfindahl index in fractional units and equivalent equally funded holdings."""

    hhi: float
    effective_count: float


def weight_concentration(weights: NDArray[np.float64]) -> WeightConcentration:
    """Measure a single consolidated portfolio, retaining zero-weight candidates."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or not values.size:
        raise ValueError("Provide a nonempty vector of consolidated security weights.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Weights must be finite and long-only.")
    if abs(float(values.sum()) - 1.0) > _WEIGHT_TOLERANCE:
        raise ValueError("Weights must sum to one.")
    hhi = float(values @ values)
    return WeightConcentration(hhi, 1.0 / hhi)


def concentration_matrix(size: int, *, strength: float) -> NDArray[np.float64]:
    """Return Q such that w.T @ Q @ w is the chosen multiple of HHI."""
    if size < 1 or not math.isfinite(strength) or strength < 0.0:
        raise ValueError("Provide a positive security count and finite nonnegative strength.")
    penalty = np.eye(size, dtype=np.float64) * strength
    penalty.setflags(write=False)
    return penalty
