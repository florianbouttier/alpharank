"""Capped long-only allocations from trailing daily security returns."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize  # type: ignore[import-untyped]  # SciPy ships no type hints.
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]  # No sklearn stubs.

_SESSIONS_PER_YEAR = 252
_WEIGHT_TOLERANCE = 1e-9
_OPTIMALITY_TOLERANCE = 2e-6


@dataclass(frozen=True, slots=True)
class SharpeConfig:
    """Fractions in decimal units. A shrinkage of one pools all security means."""

    max_weight: float = 0.10
    mean_shrinkage: float = 0.75
    annual_risk_free: float = 0.02

    def __post_init__(self) -> None:
        if not 0.0 < self.max_weight <= 1.0:
            raise ValueError("max_weight must be in (0, 1].")
        if not 0.0 <= self.mean_shrinkage <= 1.0:
            raise ValueError("mean_shrinkage must be in [0, 1].")
        if not math.isfinite(self.annual_risk_free) or self.annual_risk_free <= -1.0:
            raise ValueError("annual_risk_free must be finite and greater than -1.")


@dataclass(frozen=True, slots=True)
class SharpeSolution:
    """Weights in input column order and annualized ex ante arithmetic Sharpe."""

    weights: NDArray[np.float64]
    status: Literal["max_sharpe", "minimum_variance"]
    expected_sharpe: float | None


def _estimate_moments(
    returns: NDArray[np.float64], config: SharpeConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if returns.ndim != 2 or returns.shape[0] < 2 or returns.shape[1] == 0:
        raise ValueError("Provide at least two observations and one security column.")
    if config.max_weight < 1.0 / returns.shape[1]:
        raise ValueError("Infeasible max_weight for a fully invested portfolio.")
    if not np.isfinite(returns).all() or np.any(returns < -1.0):
        raise ValueError("Daily simple returns must be finite and at least -1.")
    if np.any(np.ptp(returns, axis=0) == 0.0):
        raise ValueError("Each security must have positive observed variance.")
    daily_rate = math.expm1(math.log1p(config.annual_risk_free) / _SESSIONS_PER_YEAR)
    means = returns.mean(axis=0)
    pooled = (1.0 - config.mean_shrinkage) * means + config.mean_shrinkage * means.mean()
    estimator = LedoitWolf(store_precision=False).fit(returns)
    covariance = np.asarray(estimator.covariance_, dtype=np.float64)
    if not np.isfinite(covariance).all() or np.any(covariance.diagonal() <= 0):
        raise ValueError("Daily return covariance has invalid or zero variances.")
    return pooled - daily_rate, covariance


def _highest_return_weights(returns: NDArray[np.float64], cap: float) -> NDArray[np.float64]:
    """Maximize a linear objective on the capped simplex, splitting ties equally."""
    threshold = np.sort(returns)[-min(returns.size, math.ceil(1.0 / cap))]
    weights = np.where(returns > threshold, cap, 0.0)
    ties = returns == threshold
    weights[ties] = (1.0 - weights.sum()) / np.count_nonzero(ties)
    return weights


def _solve_quadratic(
    covariance: NDArray[np.float64],
    exposure: NDArray[np.float64],
    start: NDArray[np.float64],
    cap: float,
) -> NDArray[np.float64]:
    """Minimize variance with fixed exposure and y_i <= cap * sum(y)."""
    target = float(exposure @ start)
    result = optimize.minimize(
        lambda y: 0.5 * float(y @ covariance @ y),
        start,
        method="SLSQP",
        jac=lambda y: covariance @ y,
        bounds=optimize.Bounds(0.0, np.inf),
        constraints=[
            optimize.LinearConstraint(exposure, target, target),
            optimize.LinearConstraint(np.eye(start.size) - cap, -np.inf, 0.0),
        ],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Sharpe allocation solver failed: {result.message}")
    y = np.asarray(result.x, dtype=np.float64)
    if y.shape != start.shape or not np.isfinite(y).all() or y.sum() <= 0.0:
        raise RuntimeError("Sharpe allocation solver returned invalid weights.")
    if abs(float(exposure @ y) - target) > _WEIGHT_TOLERANCE:
        raise RuntimeError("Sharpe allocation solver missed the target exposure.")
    weights: NDArray[np.float64] = y / float(y.sum())
    if weights.min() < -_WEIGHT_TOLERANCE or weights.max() > cap + _WEIGHT_TOLERANCE:
        raise RuntimeError("Sharpe allocation solver violated a position limit.")
    # Remove floating-point residue on active bounds before publishing the basket.
    weights[weights < 1e-12] = 0.0
    weights[weights > cap - 1e-12] = cap
    free = (weights > 0.0) & (weights < cap)
    if free.any():
        weights[free] *= (1.0 - weights[~free].sum()) / weights[free].sum()
    np.clip(weights, 0.0, cap, out=weights)
    return weights


def _check_optimality(
    weights: NDArray[np.float64],
    covariance: NDArray[np.float64],
    excess: NDArray[np.float64] | None,
    cap: float,
) -> None:
    """Reject a solution with a feasible first-order improvement, even on solver success."""
    if abs(float(weights.sum()) - 1.0) > 1e-12:
        raise RuntimeError("Sharpe allocation is not fully invested.")
    marginal_risk = covariance @ weights
    variance = float(weights @ marginal_risk)
    if variance <= 0.0 or not math.isfinite(variance):
        raise ValueError("Portfolio variance must be finite and positive.")
    gradient = -marginal_risk
    if excess is not None:
        premium = float(excess @ weights)
        if premium <= 0.0:
            raise RuntimeError("Sharpe optimizer missed a feasible positive excess return.")
        gradient = excess - (premium / variance) * marginal_risk
    best = _highest_return_weights(gradient, cap)
    gap = float(gradient @ (best - weights))
    if not math.isfinite(gap) or gap > _OPTIMALITY_TOLERANCE:
        raise RuntimeError(f"Allocation optimality check failed, directional gap={gap}.")


def maximize_sharpe(returns: NDArray[np.float64], config: SharpeConfig) -> SharpeSolution:
    """Allocate daily returns shaped (observations, securities) without shorting.

    With a positive feasible premium, every positive-premium portfolio is a
    rescaling of a feasible point on the fixed-premium hyperplane. There the
    Sharpe maximum is the minimum-variance solution of a convex quadratic.
    Otherwise the explicit policy minimizes variance at full investment.
    """
    excess, covariance = _estimate_moments(returns, config)
    cap = config.max_weight
    scaled_covariance = covariance / covariance.diagonal().mean()
    best = _highest_return_weights(excess, cap)
    # A centered return panel can retain a sub-roundoff excess after summation.
    roundoff = np.finfo(np.float64).eps * returns.shape[0] * np.max(np.abs(returns))
    positive = float(best @ excess) > roundoff
    uniform = np.full(excess.size, 1.0 / excess.size, dtype=np.float64)
    exposure = excess / np.max(np.abs(excess)) if positive else np.ones_like(excess)
    if cap == 1.0 / excess.size:
        weights = uniform
    else:
        weights = _solve_quadratic(scaled_covariance, exposure, best if positive else uniform, cap)
    _check_optimality(weights, scaled_covariance, exposure if positive else None, cap)
    volatility = math.sqrt(float(weights @ covariance @ weights))
    sharpe = math.sqrt(_SESSIONS_PER_YEAR) * float(weights @ excess) / volatility
    weights.setflags(write=False)
    return SharpeSolution(weights, "max_sharpe" if positive else "minimum_variance", sharpe)
