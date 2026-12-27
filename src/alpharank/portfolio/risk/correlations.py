"""Pearson correlations for explicitly aligned observations, in input column order."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def correlation_matrix(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep incomplete or constant columns undefined without deleting dates pairwise."""
    if returns.ndim != 2 or not returns.shape[1]:
        raise ValueError("A return panel needs at least one series.")
    result = np.full((returns.shape[1], returns.shape[1]), np.nan, dtype=np.float64)
    if len(returns) < 2:
        return result
    valid = np.isfinite(returns).all(axis=0) & (np.ptp(returns, axis=0) > 0)
    if valid.any():
        subset = returns[:, valid]
        result[np.ix_(valid, valid)] = np.atleast_2d(np.corrcoef(subset, rowvar=False))
    return result


def return_correlations(
    returns: NDArray[np.float64], benchmark: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return raw and benchmark-relative matrices on the same return intervals."""
    if returns.ndim != 2 or benchmark.shape != (len(returns),):
        raise ValueError("Benchmark and return panel must share one row per interval.")
    return correlation_matrix(returns), correlation_matrix(returns - benchmark[:, None])
