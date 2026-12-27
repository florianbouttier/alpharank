"""Contracts for allocation rules working on one frozen cross-section at a time."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from alpharank.portfolio.optimizers.max_sharpe import SharpeConfig, maximize_sharpe

_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class AllocationSample:
    """Trailing returns in ticker order, optional matching benchmark and reference weights."""

    returns: NDArray[np.float64]
    benchmark: NDArray[np.float64] | None = None
    anchor: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class WeightDecision:
    """A fully invested target in sample column order with a named audit status."""

    weights: NDArray[np.float64]
    status: str
    expected_sharpe: float | None = None

    def validate(self, size: int, cap: float) -> None:
        """Reject malformed solutions at the rule boundary without normalizing them."""
        if (
            self.weights.shape != (size,)
            or not np.isfinite(self.weights).all()
            or np.any(self.weights < 0)
            or np.any(self.weights > cap + _TOLERANCE)
            or abs(float(self.weights.sum()) - 1.0) > _TOLERANCE
        ):
            raise ValueError("Invalid allocation weights for the selected universe and cap.")
        if not self.status.strip():
            raise ValueError("Each allocation decision needs a nonempty status.")
        if self.expected_sharpe is not None and not math.isfinite(self.expected_sharpe):
            raise ValueError("Expected Sharpe must be finite when provided.")


class WeightRule(Protocol):
    """The allocator creates the sample. A rule only decides the target weights."""

    @property
    def max_weight(self) -> float: ...

    @property
    def benchmark_ticker(self) -> str | None: ...

    def solve(self, sample: AllocationSample) -> WeightDecision: ...


@dataclass(frozen=True, slots=True)
class SharpeRule:
    """Adapter preserving the historical Max Sharpe calculation and its fallback."""

    config: SharpeConfig = SharpeConfig()

    @property
    def max_weight(self) -> float:
        return self.config.max_weight

    @property
    def benchmark_ticker(self) -> None:
        return None

    def solve(self, sample: AllocationSample) -> WeightDecision:
        result = maximize_sharpe(sample.returns, self.config)
        return WeightDecision(result.weights, result.status, result.expected_sharpe)
