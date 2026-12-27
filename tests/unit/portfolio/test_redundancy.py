"""Only the combined exposure of distinct, strongly positively correlated pairs matters."""

from __future__ import annotations

import numpy as np
import pytest

from alpharank.portfolio.risk.redundancy import redundancy_matrix


def test_each_pair_is_counted_once_and_the_diagonal_is_excluded() -> None:
    rho = np.array([[1.0, 0.8, 0.5], [0.8, 1.0, 0.6], [0.5, 0.6, 1.0]])
    original = rho.copy()
    matrix = redundancy_matrix(rho, threshold=0.6)
    w = np.array([0.6, 0.3, 0.1])
    assert w @ matrix @ w == pytest.approx(0.25 * (0.6 + 0.3) ** 2)
    np.testing.assert_array_equal(rho, original)
    assert not matrix.flags.writeable


def test_negative_correlations_and_boundary_have_no_penalty() -> None:
    rho = np.array([[1.0, -1.0, 0.6], [-1.0, 1.0, -0.6], [0.6, -0.6, 1.0]])
    np.testing.assert_array_equal(redundancy_matrix(rho, threshold=0.6), np.zeros_like(rho))


def test_perfectly_aligned_cluster_has_a_convex_cost() -> None:
    rho = np.ones((3, 3))
    penalty = redundancy_matrix(rho, threshold=0.6)
    weights = np.array([0.1, 0.3, 0.6])
    assert weights @ penalty @ weights == pytest.approx(0.4**2 + 0.7**2 + 0.9**2)
    assert np.min(np.linalg.eigvalsh(penalty)) >= -1e-12


@pytest.mark.parametrize("threshold", [-0.01, 1.0, np.nan, np.inf])
def test_threshold_defines_a_nonempty_interval(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        redundancy_matrix(np.eye(2), threshold=threshold)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [[1.0, 0.0]],
        [[0.0]],
        [[1.0, 0.8], [0.5, 1.0]],
        [[1.0, np.nan], [np.nan, 1.0]],
        [[1.0, 1.01], [1.01, 1.0]],
    ],
)
def test_invalid_or_unknown_correlations_fail_closed(values: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="correlation"):
        redundancy_matrix(np.array(values), threshold=0.6)
