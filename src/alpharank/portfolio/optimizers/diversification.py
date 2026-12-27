"""Constrained diversification around the consolidated source weights."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize  # type: ignore[import-untyped]  # SciPy ships no type hints.

from alpharank.portfolio.optimizers.policy import AllocationSample, WeightDecision
from alpharank.portfolio.risk.concentration import weight_concentration
from alpharank.portfolio.risk.diversification import DiversificationPenalties

_WEIGHT_TOLERANCE = 1e-12
_OPTIMALITY_TOLERANCE = 1e-6


def _check_optimality(
    weights: NDArray[np.float64], gradient: NDArray[np.float64], cap: float
) -> None:
    """Bound suboptimality by minimizing the linearization over the capped simplex."""
    # The linear optimum fills the lowest-gradient positions to capacity first.
    amounts = np.clip(1.0 - cap * np.arange(len(weights)), 0.0, cap)
    gap = float(gradient @ weights - np.sort(gradient) @ amounts)
    if not math.isfinite(gap) or gap > _OPTIMALITY_TOLERANCE:
        raise RuntimeError(f"Diversification optimality check failed, gap={gap}.")


def _minimize_cost(
    anchor: NDArray[np.float64], quadratic: NDArray[np.float64], cap: float
) -> NDArray[np.float64]:
    """Solve the strictly convex quadratic, omitting the constant anchor norm."""
    initial = np.full(anchor.size, 1.0 / anchor.size, dtype=np.float64)
    if cap < 1.0 / anchor.size:
        raise ValueError("Infeasible position cap for a fully funded portfolio.")
    if cap <= 1.0 / anchor.size:
        return initial
    result = optimize.minimize(
        lambda w: float(w @ quadratic @ w - 2.0 * anchor @ w),
        initial,
        method="SLSQP",
        jac=lambda w: 2.0 * (quadratic @ w - anchor),
        bounds=optimize.Bounds(0.0, cap),
        constraints=optimize.LinearConstraint(np.ones(anchor.size), 1.0, 1.0),
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Diversification solver failed: {result.message}")
    weights = np.array(result.x, dtype=np.float64, copy=True)
    if (
        weights.shape != anchor.shape
        or not np.isfinite(weights).all()
        or weights.min() < -_WEIGHT_TOLERANCE
        or weights.max() > cap + _WEIGHT_TOLERANCE
        or abs(float(weights.sum()) - 1.0) > _WEIGHT_TOLERANCE
    ):
        raise RuntimeError("Diversification solver returned invalid weights.")
    # Clear tiny residues on binding constraints to avoid fictitious orders.
    weights[weights < _WEIGHT_TOLERANCE] = 0.0
    weights[weights > cap - _WEIGHT_TOLERANCE] = cap
    free = (weights > 0) & (weights < cap)
    if free.any():
        weights[free] += (1.0 - weights.sum()) / np.count_nonzero(free)
    np.clip(weights, 0.0, cap, out=weights)
    _check_optimality(weights, 2.0 * (quadratic @ weights - anchor), cap)
    return weights


@dataclass(frozen=True, slots=True, kw_only=True)
class DiversificationRule(DiversificationPenalties):
    """Minimize squared deviation from source weights plus the declared penalties."""

    max_weight: float = 0.10
    benchmark_ticker: str = "SPY.US"

    def __post_init__(self) -> None:
        DiversificationPenalties.__post_init__(self)
        if not 0.0 < self.max_weight <= 1.0:
            raise ValueError("max_weight must be in (0, 1].")
        if not self.benchmark_ticker.strip():
            raise ValueError("Provide the reference ticker for the allocation sample.")

    def solve(self, sample: AllocationSample) -> WeightDecision:
        """Fit no expected returns. All securities are in the order of the supplied panel."""
        if sample.anchor is None:
            raise ValueError("The diversification rule requires consolidated source weights.")
        anchor = np.asarray(sample.anchor, dtype=np.float64)
        weight_concentration(anchor)
        if sample.returns.ndim != 2 or sample.returns.shape[1] != anchor.size:
            raise ValueError("Anchor and security return dimensions differ.")
        quadratic = np.eye(anchor.size) + self.matrix(sample.returns, sample.benchmark)
        weights = _minimize_cost(anchor, quadratic, self.max_weight)
        weights.setflags(write=False)
        decision = WeightDecision(weights, "diversified")
        decision.validate(anchor.size, self.max_weight)
        return decision
