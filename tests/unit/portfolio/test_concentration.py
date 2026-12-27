"""Concentration and its quadratic penalty on a single fully funded portfolio."""

from __future__ import annotations

import numpy as np
import pytest

from alpharank.portfolio.risk.concentration import concentration_matrix, weight_concentration


def test_equal_investments_count_only_funded_names() -> None:
    result = weight_concentration(np.array([0.25, 0.25, 0.0, 0.25, 0.25]))
    assert result.hhi == pytest.approx(0.25)
    assert result.effective_count == pytest.approx(4.0)


def test_quadratic_cost_is_scaled_hhi() -> None:
    weights = np.array([0.75, 0.25])
    result = weight_concentration(weights)
    penalty = concentration_matrix(2, strength=0.4)
    assert result.hhi == pytest.approx(0.625)
    assert result.effective_count == pytest.approx(1.6)
    assert weights @ penalty @ weights == pytest.approx(0.4 * result.hhi)
    assert not penalty.flags.writeable
    np.testing.assert_array_equal(concentration_matrix(2, strength=0.0), np.zeros((2, 2)))


@pytest.mark.parametrize("weights", [[], [[0.5, 0.5]], [0.8], [-0.5, 1.5], [np.nan], [np.inf]])
def test_invalid_weights_are_never_rescaled(weights: list[object]) -> None:
    with pytest.raises(ValueError):
        weight_concentration(np.array(weights))


@pytest.mark.parametrize("strength", [-1.0, np.nan, np.inf])
def test_penalty_requires_finite_nonnegative_strength(strength: float) -> None:
    with pytest.raises(ValueError):
        concentration_matrix(2, strength=strength)


def test_empty_matrix_rejected() -> None:
    with pytest.raises(ValueError):
        concentration_matrix(0, strength=0.0)
