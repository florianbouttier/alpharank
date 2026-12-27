"""Separate market co-movement from common active returns without fitting a beta."""

from __future__ import annotations

import numpy as np
import pytest

from alpharank.portfolio.risk.diversification import DiversificationPenalties

_MARKET = np.array([0.03, -0.03, 0.03, -0.03])
_SIGNAL = np.array([0.01, 0.01, -0.01, -0.01])


def test_high_market_correlation_can_hide_opposing_active_returns() -> None:
    returns = np.column_stack((_MARKET + _SIGNAL, _MARKET - _SIGNAL))
    # Orthogonal market and signal, with relative amplitudes 3:1, give rho = 0.8.
    raw = DiversificationPenalties(concentration=0, raw=1.0, active=0)
    active = DiversificationPenalties(concentration=0, raw=0, active=1.0)
    np.testing.assert_allclose(raw.matrix(returns, None), np.full((2, 2), 0.25))
    np.testing.assert_allclose(active.matrix(returns, _MARKET), np.zeros((2, 2)))


def test_common_active_risk_can_hide_behind_negative_raw_correlation() -> None:
    returns = np.column_stack((_SIGNAL, -_SIGNAL))
    # Both active series subtract the same market, giving rho = +0.8.
    matrix = DiversificationPenalties().matrix(returns, _MARKET)
    np.testing.assert_allclose(matrix, np.eye(2) * 0.25 + 0.125)
    assert not matrix.flags.writeable


def test_undefined_correlations_block_only_the_affected_terms() -> None:
    returns = np.column_stack((_MARKET, _SIGNAL))
    with pytest.raises(ValueError, match="correlation"):
        DiversificationPenalties().matrix(returns, _MARKET)
    np.testing.assert_allclose(
        DiversificationPenalties(active=0).matrix(returns, _MARKET), np.eye(2) * 0.25
    )
    constant = np.zeros_like(returns)
    np.testing.assert_allclose(
        DiversificationPenalties(raw=0).matrix(constant, _MARKET), np.eye(2) * 0.25 + 0.5
    )
    np.testing.assert_allclose(
        DiversificationPenalties(raw=0, active=0).matrix(constant, None), np.eye(2) * 0.25
    )


@pytest.mark.parametrize("market", [None, np.zeros(2), np.zeros((4, 1)), np.full(4, np.nan)])
def test_bad_active_reference_is_rejected(market: np.typing.NDArray[np.float64] | None) -> None:
    with pytest.raises(ValueError, match="benchmark"):
        DiversificationPenalties().matrix(np.column_stack((_MARKET, _SIGNAL)), market)


@pytest.mark.parametrize(
    "setting",
    [{"concentration": -1.0}, {"raw": np.inf}, {"active": np.nan}, {"threshold": 1.0}],
)
def test_invalid_coefficients_are_rejected(setting: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DiversificationPenalties(**setting)
