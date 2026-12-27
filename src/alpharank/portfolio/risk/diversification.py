"""Combine independent concentration and pair penalties on one observation panel."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from alpharank.portfolio.risk.concentration import concentration_matrix
from alpharank.portfolio.risk.correlations import correlation_matrix, return_correlations
from alpharank.portfolio.risk.redundancy import redundancy_matrix


@dataclass(frozen=True, slots=True, kw_only=True)
class DiversificationPenalties:
    """Quadratic costs on holdings, returns and returns relative to the market."""

    concentration: float = 0.25
    raw: float = 0.5
    active: float = 0.5
    threshold: float = 0.60

    def __post_init__(self) -> None:
        for value in (self.concentration, self.raw, self.active):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Diversification penalties must be finite and nonnegative.")
        if not 0.0 <= self.threshold < 1.0:
            raise ValueError("The correlation threshold must be in [0, 1).")

    def matrix(
        self, returns: NDArray[np.float64], benchmark: NDArray[np.float64] | None
    ) -> NDArray[np.float64]:
        """Build the cost matrix from aligned daily simple returns, one column per stock.

        A disabled term never requires an estimable correlation. Only the active
        term needs a benchmark, supplied as a separate vector on these same days.
        """
        panel = np.asarray(returns, dtype=np.float64)
        if panel.ndim != 2 or not panel.size or not np.isfinite(panel).all():
            raise ValueError("Provide a nonempty finite security return panel.")
        penalty: NDArray[np.float64] = concentration_matrix(
            panel.shape[1], strength=self.concentration
        ).copy()
        if self.active > 0:
            if (
                benchmark is None
                or benchmark.shape != (panel.shape[0],)
                or not np.isfinite(benchmark).all()
            ):
                raise ValueError("Active returns require an aligned finite benchmark vector.")
            raw, active = return_correlations(panel, benchmark)
            penalty += self.active * redundancy_matrix(active, threshold=self.threshold)
        elif self.raw > 0:
            raw = correlation_matrix(panel)
        if self.raw > 0:
            penalty += self.raw * redundancy_matrix(raw, threshold=self.threshold)
        if not np.isfinite(penalty).all():
            raise ValueError("Diversification penalties overflowed.")
        penalty.setflags(write=False)
        return penalty
