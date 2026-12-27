"""Constrained diversification decisions on independent synthetic return panels."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from polars.testing import assert_frame_equal

from alpharank.portfolio.optimizers.diversification import DiversificationRule
from alpharank.portfolio.optimizers.policy import AllocationSample, WeightRule
from alpharank.portfolio.optimizers.selection import SelectionPolicy, allocate_union

_FIRST = np.array([0.01, 0.01, -0.01, -0.01])
_SECOND = np.array([0.01, -0.01, 0.01, -0.01])
_RETURNS = np.column_stack((_FIRST, _FIRST, _SECOND))


def test_unpenalized_projection_redistributes_only_the_excess() -> None:
    sample = AllocationSample(_RETURNS, anchor=np.array([0.70, 0.25, 0.05]))
    rule: WeightRule = DiversificationRule(max_weight=0.5, concentration=0, raw=0, active=0)
    solution = rule.solve(sample)
    np.testing.assert_allclose(solution.weights, [0.50, 0.35, 0.15], atol=1e-9)
    assert solution.status == "diversified"
    assert solution.expected_sharpe is None
    assert not solution.weights.flags.writeable


def test_hhi_only_is_the_analytical_blend_with_uniform_weights() -> None:
    anchor = np.array([0.70, 0.25, 0.05])
    sample = AllocationSample(_RETURNS, anchor=anchor)
    rule = DiversificationRule(max_weight=1.0, concentration=0.25, raw=0, active=0)
    np.testing.assert_allclose(rule.solve(sample).weights, 0.8 * anchor + 0.2 / 3, atol=1e-9)


def test_one_identical_pair_has_an_exact_interior_optimum() -> None:
    sample = AllocationSample(_RETURNS, anchor=np.full(3, 1.0 / 3))
    rule = DiversificationRule(max_weight=1.0, concentration=0, raw=1, active=0)
    np.testing.assert_allclose(rule.solve(sample).weights, [0.2, 0.2, 0.6], atol=1e-9)


def test_only_feasible_basket_is_uniform() -> None:
    sample = AllocationSample(_RETURNS, anchor=np.array([0.70, 0.25, 0.05]))
    rule = DiversificationRule(max_weight=1.0 / 3, active=0)
    np.testing.assert_allclose(rule.solve(sample).weights, np.full(3, 1.0 / 3), atol=1e-12)
    with pytest.raises(ValueError, match="Infeasible"):
        replace(rule, max_weight=0.30).solve(sample)


def test_default_rule_preserves_input_order_and_honors_cap() -> None:
    rng = np.random.default_rng(42)
    panel = rng.normal(0.0, 0.02, (252, 22))
    panel[:, 1] = panel[:, 0]
    benchmark = rng.normal(0.0, 0.015, 252)
    anchor = rng.dirichlet(np.full(22, 0.5))
    sample = AllocationSample(panel.copy(), benchmark.copy(), anchor.copy())
    order = rng.permutation(22)
    rule = DiversificationRule()
    weights = rule.solve(sample).weights
    reordered = rule.solve(AllocationSample(panel[:, order], benchmark, anchor[order])).weights
    np.testing.assert_allclose(reordered, weights[order], atol=1e-8)
    np.testing.assert_array_equal(sample.returns, panel)
    np.testing.assert_array_equal(sample.anchor, anchor)
    np.testing.assert_array_equal(sample.benchmark, benchmark)
    assert 0.0 <= weights.min() <= weights.max() <= 0.1
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("anchor", [None, np.array([0.5, 0.5]), np.array([0.8, 0.2, -0.1])])
def test_anchor_is_required_and_validated(anchor: NDArray[np.float64] | None) -> None:
    with pytest.raises(ValueError):
        DiversificationRule().solve(AllocationSample(_RETURNS, anchor=anchor))


@pytest.mark.parametrize("cap", [0.0, 1.01, np.inf, np.nan])
def test_cap_is_a_finite_fraction(cap: float) -> None:
    with pytest.raises(ValueError, match="max_weight"):
        DiversificationRule(max_weight=cap)


@pytest.mark.parametrize(
    ("success", "values", "message"),
    [
        (False, [0.3, 0.3, 0.4], "solver failed"),
        (True, [0.0, 0.0, 1.0], "invalid weights"),
        (True, [0.3, 0.3, 0.4], "optimality check failed"),
    ],
)
def test_solver_failure_or_spurious_success_is_blocking(
    monkeypatch: pytest.MonkeyPatch, success: bool, values: list[float], message: str
) -> None:
    response = SimpleNamespace(success=success, x=values, message="synthetic failure")
    monkeypatch.setattr("scipy.optimize.minimize", lambda *args, **kwargs: response)
    rule = DiversificationRule(max_weight=0.8, concentration=0, raw=1, active=0)
    with pytest.raises(RuntimeError, match=message):
        rule.solve(AllocationSample(_RETURNS, anchor=np.full(3, 1.0 / 3)))


def test_decision_excludes_the_signal_close_and_future_prices_for_stocks_and_spy() -> None:
    sessions = pl.Series(
        [date(2024, 1, day) for day in (24, 25, 26, 29, 30, 31)] + [date(2024, 2, 1)]
    )
    paths = {
        "A": [90, 92, 91, 94, 98, 96, 95],
        "B": [10, 11, 12, 11, 9, 10, 15],
        "C": [10, 9, 10, 11, 14, 14, 15],
        "SPY.US": [200, 202, 198, 205, 206, 210, 221],
    }
    prices = pl.concat(
        pl.DataFrame({"ticker": name, "date": sessions, "adjusted_close": values})
        for name, values in paths.items()
    )
    portfolio = pl.DataFrame(
        {
            "decision_month": date(2024, 1, 1),
            "holding_month": date(2024, 2, 1),
            "ticker": ["B", "A", "C"],
            "target_weight": [0.2, 0.6, 0.2],
        }
    )
    policy = SelectionPolicy(strategy="Diversification", lookback=5, minimum=4)
    rule = DiversificationRule(max_weight=0.6)
    sources = {"source": portfolio}
    policy = replace(policy, source_weights={"source": 1.0})
    decision = allocate_union(sources, prices, sessions, policy, rule=rule)
    changed = prices.with_columns(
        pl.when(pl.col("date") >= sessions[-2])
        .then(9999)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    replay = allocate_union(sources, changed, sessions, policy, rule=rule)
    assert_frame_equal(decision.targets, replay.targets)
    assert_frame_equal(decision.audit, replay.audit)
    assert decision.audit["last_return_date"][0] == sessions[-3]
    assert decision.audit["status"][0] == "diversified"
    short = allocate_union(sources, prices, sessions, replace(policy, minimum=5), rule=rule)
    assert short.audit["status"][0] == "equal_short_history"
    np.testing.assert_allclose(short.targets["target_weight"], [1 / 3] * 3)
