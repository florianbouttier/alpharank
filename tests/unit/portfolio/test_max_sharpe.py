from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from alpharank.portfolio.optimizers.max_sharpe import SharpeConfig, maximize_sharpe


def _orthogonal_returns(first: float, second: float) -> NDArray[np.float64]:
    # Ledoit-Wolf preserves the isotropic covariance of this balanced sample.
    signs = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=np.float64)
    return np.tile(signs * 0.01 + [first, second], (32, 1))


def test_positive_optimum_uses_pooled_means_and_compounded_daily_rate() -> None:
    config = SharpeConfig(max_weight=1.0)
    rate = math.expm1(math.log1p(config.annual_risk_free) / 252)
    returns = _orthogonal_returns(rate + 0.001, rate + 0.003)
    result = maximize_sharpe(returns, config)
    # Excess means after 75% shrinkage are 0.00175 and 0.00225.
    expected = math.sqrt(252 * (0.00175**2 + 0.00225**2)) / 0.01
    assert result.status == "max_sharpe"
    np.testing.assert_allclose(result.weights, [0.4375, 0.5625], atol=1e-8)
    assert result.expected_sharpe == pytest.approx(expected)


def test_binding_cap_gives_constrained_optimum() -> None:
    config = SharpeConfig(max_weight=0.6, mean_shrinkage=0.0, annual_risk_free=0.0)
    result = maximize_sharpe(_orthogonal_returns(0.001, 0.003), config)
    assert result.status == "max_sharpe"
    np.testing.assert_allclose(result.weights, [0.4, 0.6], atol=1e-9)


def test_positive_feasible_premium_with_negative_equal_weight_return() -> None:
    config = SharpeConfig(max_weight=0.8, mean_shrinkage=0.0, annual_risk_free=0.0)
    result = maximize_sharpe(_orthogonal_returns(-0.003, 0.002), config)
    assert result.status == "max_sharpe"
    np.testing.assert_allclose(result.weights, [0.2, 0.8], atol=1e-9)


@pytest.mark.parametrize("means", [(-0.003, -0.002), (-0.004, 0.001), (0.0, 0.0)])
def test_nonpositive_feasible_premiums_trigger_minimum_variance(
    means: tuple[float, float],
) -> None:
    config = SharpeConfig(max_weight=0.6, mean_shrinkage=0.0, annual_risk_free=0.0)
    result = maximize_sharpe(_orthogonal_returns(*means), config)
    assert result.status == "minimum_variance"
    assert result.expected_sharpe is not None and result.expected_sharpe <= 0.0
    np.testing.assert_allclose(result.weights, [0.5, 0.5], atol=1e-9)


def test_minimum_variance_favors_the_less_volatile_security() -> None:
    returns = _orthogonal_returns(-0.001, -0.001)
    returns[:, 1] *= 3
    result = maximize_sharpe(returns, SharpeConfig(max_weight=0.7))
    assert result.status == "minimum_variance"
    np.testing.assert_allclose(result.weights, [0.7, 0.3], atol=1e-9)


def test_floating_point_residue_cannot_create_a_positive_premium() -> None:
    returns = np.random.default_rng(42).normal(0.0002, 0.01, (252, 16))
    returns -= returns.mean(axis=0)
    result = maximize_sharpe(returns, SharpeConfig(annual_risk_free=0.0))
    assert result.status == "minimum_variance"
    assert result.expected_sharpe == pytest.approx(0.0, abs=1e-12)


def test_only_feasible_basket_is_equal_weight() -> None:
    returns = np.random.default_rng(42).normal(0.001, 0.01, (252, 10))
    result = maximize_sharpe(returns, SharpeConfig())
    np.testing.assert_allclose(result.weights, np.full(10, 0.1))
    assert not result.weights.flags.writeable


def test_collinear_assets_remain_invested_and_permutation_equivariant() -> None:
    rng = np.random.default_rng(75)
    returns = rng.normal(0.001, 0.01, (252, 16))
    returns[:, 4] = returns[:, 0]
    original = returns.copy()
    order = rng.permutation(16)
    result = maximize_sharpe(returns, SharpeConfig())
    permuted = maximize_sharpe(returns[:, order], SharpeConfig())
    assert result.weights.min() >= 0 and result.weights.max() <= 0.1
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert result.weights[0] == pytest.approx(result.weights[4], abs=1e-8)
    np.testing.assert_allclose(result.weights[order], permuted.weights, atol=1e-8)
    np.testing.assert_array_equal(returns, original)


@pytest.mark.parametrize(
    "values, error",
    [
        (np.zeros(12), "observations"),
        (np.ones((1, 2)), "observations"),
        (np.ones((5, 0)), "security column"),
        (np.ones((5, 2)), "positive observed variance"),
        (np.array([[np.nan, 0], [1, 1]]), "finite"),
        (np.array([[0, np.inf], [1, 1]]), "finite"),
        (np.array([[0, -1.1], [1, 1]]), "at least -1"),
    ],
)
def test_invalid_observations_fail_closed(values: NDArray[np.float64], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        maximize_sharpe(values, SharpeConfig(max_weight=1.0))


def test_infeasible_cap_is_never_relaxed() -> None:
    with pytest.raises(ValueError, match="Infeasible"):
        maximize_sharpe(_orthogonal_returns(0.001, 0.003), SharpeConfig())


@pytest.mark.parametrize(
    "config",
    [
        {"max_weight": 0.0},
        {"max_weight": 1.01},
        {"mean_shrinkage": -0.01},
        {"mean_shrinkage": math.nan},
        {"annual_risk_free": -1.0},
        {"annual_risk_free": math.inf},
    ],
)
def test_invalid_policy_is_rejected(config: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SharpeConfig(**config)


def test_solver_failure_is_never_reclassified_as_minimum_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "alpharank.portfolio.optimizers.max_sharpe.optimize.minimize",
        lambda *args, **kwargs: SimpleNamespace(success=False, message="iteration limit"),
    )
    with pytest.raises(RuntimeError, match="iteration limit"):
        maximize_sharpe(_orthogonal_returns(0.001, 0.003), SharpeConfig(max_weight=1.0))


def test_feasible_but_suboptimal_solver_success_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "alpharank.portfolio.optimizers.max_sharpe.optimize.minimize",
        lambda func, start, **kwargs: SimpleNamespace(success=True, x=start),
    )
    with pytest.raises(RuntimeError, match="optimality"):
        maximize_sharpe(_orthogonal_returns(0.001, 0.003), SharpeConfig(max_weight=1.0))
