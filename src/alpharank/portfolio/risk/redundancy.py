"""Convex pair-exposure penalty above a positive correlation threshold."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_CORRELATION_TOLERANCE = 1e-12


def redundancy_matrix(correlation: NDArray[np.float64], *, threshold: float) -> NDArray[np.float64]:
    """Build Q for sum over i < j of p_ij * (w_i + w_j)**2.

    Each pair contributes a positive semidefinite outer product. Its strength
    rises quadratically from zero at the threshold to one at correlation +1.
    Exclude self-pairs and reject unknown correlations instead of inventing zeros.
    """
    if not 0.0 <= threshold < 1.0:
        raise ValueError("The correlation threshold must be in [0, 1).")
    rho = np.asarray(correlation, dtype=np.float64)
    if rho.ndim != 2 or not rho.size or rho.shape[0] != rho.shape[1]:
        raise ValueError("Provide a nonempty square correlation matrix.")
    if not np.isfinite(rho).all() or np.max(np.abs(rho)) > 1.0 + _CORRELATION_TOLERANCE:
        raise ValueError("Every pair must have a finite correlation in [-1, 1].")
    if (
        np.max(np.abs(rho - rho.T)) > _CORRELATION_TOLERANCE
        or np.max(np.abs(np.diag(rho) - 1.0)) > _CORRELATION_TOLERANCE
    ):
        raise ValueError("The correlation matrix must be symmetric with unit diagonal.")
    symmetric = 0.5 * (rho + rho.T)
    penalty: NDArray[np.float64] = (
        (np.clip(symmetric, threshold, 1.0) - threshold) / (1.0 - threshold)
    ) ** 2
    np.fill_diagonal(penalty, 0.0)
    np.fill_diagonal(penalty, penalty.sum(axis=1))
    penalty.setflags(write=False)
    return penalty
