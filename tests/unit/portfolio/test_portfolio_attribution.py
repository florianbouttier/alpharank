from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import polars as pl
import pytest

from alpharank.portfolio.allocation import CASH_WEIGHT_KEY
from alpharank.portfolio.attribution import (
    portfolio_return_attribution,
    provisional_return_cagr_attribution,
)
from alpharank.portfolio.contracts import REBALANCE_OPEN_POLICY_ID
from alpharank.portfolio.simulation import simulate_weighted_portfolio


def test_attribution_reconciles_securities_costs_and_cagr() -> None:
    holdings = pl.DataFrame(
        {
            "strategy": ["alpha"] * 4,
            "decision_month": [date(2020, 1, 1)] * 2 + [date(2020, 2, 1)] * 2,
            "holding_month": [date(2020, 2, 1)] * 2 + [date(2020, 3, 1)] * 2,
            "ticker": ["A", "B", "A", "C"],
            "target_weight": [0.5] * 4,
            "realized_return": [0.10, -0.02, 0.04, 0.08],
            "benchmark_return": [0.01] * 4,
        }
    )
    monthly = simulate_weighted_portfolio(
        holdings,
        transaction_cost_bps=10.0,
        causal_timing_policy="legacy_month_only",
    )

    attribution = portfolio_return_attribution(holdings, monthly)
    reconciled = attribution.group_by("holding_month").agg(
        pl.col("simple_return_contribution").sum().alias("simple"),
        pl.col("log_return_contribution").sum().alias("log"),
        pl.col("monthly_net_return").first().alias("net"),
    )

    assert reconciled["simple"].to_list() == pytest.approx(
        reconciled["net"].to_list()
    )
    assert reconciled["log"].to_list() == pytest.approx(
        [math.log1p(value) for value in reconciled["net"]]
    )
    annualized_log = 6.0 * attribution["log_return_contribution"].sum()
    expected_cagr = math.prod(1.0 + value for value in monthly["net_return"]) ** 6 - 1
    assert math.expm1(annualized_log) == pytest.approx(expected_cagr)
    assert attribution.filter(pl.col("component_type") == "cost").height == 2


def test_attribution_uses_effective_weights_when_return_is_missing() -> None:
    holdings = pl.DataFrame(
        {
            "strategy": ["legacy", "legacy"],
            "decision_month": [date(2020, 1, 1)] * 2,
            "holding_month": [date(2020, 2, 1)] * 2,
            "ticker": ["A", "B"],
            "target_weight": [0.75, 0.25],
            "realized_return": [0.10, None],
            "benchmark_return": [0.01, 0.01],
        }
    )
    monthly = simulate_weighted_portfolio(
        holdings,
        missing_return_policy="renormalize_available",
        causal_timing_policy="legacy_month_only",
    )

    attribution = portfolio_return_attribution(holdings, monthly)

    assert attribution.height == 1
    assert attribution["component"][0] == "A"
    assert attribution["effective_weight"][0] == pytest.approx(1.0)
    assert attribution["simple_return_contribution"][0] == pytest.approx(0.10)


def test_provisional_return_cagr_impact_is_reconciled_in_log_space() -> None:
    holdings = pl.DataFrame(
        {
            "strategy": ["alpha", "alpha"],
            "decision_month": [date(2020, 1, 1)] * 2,
            "holding_month": [date(2020, 2, 1)] * 2,
            "ticker": ["EXIT", "LIVE"],
            "target_weight": [0.5, 0.5],
            "realized_return": [-0.10, 0.20],
            "benchmark_return": [0.01, 0.01],
            "return_resolution": [
                "provisional_last_observation",
                "observed_market_next_open_to_month_end",
            ],
        }
    )
    monthly = simulate_weighted_portfolio(
        holdings,
        causal_timing_policy="legacy_month_only",
    )

    result = provisional_return_cagr_attribution(holdings, monthly).row(
        0, named=True
    )

    assert result["cagr"] == pytest.approx((1.05**12) - 1.0)
    assert result["provisional_holding_rows"] == 1
    assert result["provisional_tickers"] == 1
    assert result["provisional_annualized_log_contribution"] < 0.0
    assert result["provisional_marginal_cagr_impact"] < 0.0
    assert math.expm1(result["annualized_log_return"]) == pytest.approx(result["cagr"])


@pytest.fixture
def executed_cash_holdings() -> pl.DataFrame:
    opening_dates = [date(2020, 2, 3), date(2020, 3, 2), date(2020, 4, 1), date(2020, 5, 1)]
    signal_dates = [date(2020, 1, 31), date(2020, 2, 28), date(2020, 3, 31)]
    drifted_a = 0.6 * 1.25 / 1.15
    holdings = [
        [("A", 0.6, 0.25), (CASH_WEIGHT_KEY, 0.4, 0.0)],
        [("A", drifted_a, -0.10), (CASH_WEIGHT_KEY, 1 - drifted_a, 0.0)],
        [(CASH_WEIGHT_KEY, 1.0, 0.0)],
    ]
    rows = []
    for period, positions in enumerate(holdings):
        opening = datetime.combine(opening_dates[period], datetime.min.time(), timezone.utc)
        ending = datetime.combine(opening_dates[period + 1], datetime.min.time(), timezone.utc)
        signal = datetime.combine(signal_dates[period], datetime.min.time(), timezone.utc)
        for ticker, weight, realized_return in positions:
            is_cash = ticker == CASH_WEIGHT_KEY
            rows.append(
                {
                    "strategy": "cash scenario",
                    "ticker": ticker,
                    "decision_month": signal.date().replace(day=1),
                    "holding_month": opening.date().replace(day=1),
                    "target_weight": weight,
                    "realized_return": realized_return,
                    "benchmark_return": 0.02,
                    "sector": None if is_cash else "Industrials",
                    "execution_policy_id": REBALANCE_OPEN_POLICY_ID,
                    "feature_max_asof_at": None if is_cash else signal,
                    "signal_cutoff_at": signal,
                    "execution_at": None if is_cash else opening,
                    "execution_price_unadjusted": None if is_cash else 10.0,
                    "first_return_observation_at": None
                    if is_cash
                    else opening + timedelta(seconds=1),
                    "holding_return_end_at": ending,
                    "ending_ticker": None if is_cash else ticker,
                    "ending_cash_fraction": None if is_cash else 0.0,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def test_executed_targets_keep_cash_and_charge_only_actual_turnover(
    executed_cash_holdings: pl.DataFrame,
) -> None:
    monthly = simulate_weighted_portfolio(executed_cash_holdings, transaction_cost_bps=10.0)
    attribution = portfolio_return_attribution(executed_cash_holdings, monthly)

    drifted_a = 0.6 * 1.25 / 1.15
    exit_weight = drifted_a * 0.90 / (1 - 0.10 * drifted_a)
    assert monthly["gross_return"].to_list() == pytest.approx([0.15, -0.10 * drifted_a, 0.0])
    assert monthly["turnover"].to_list() == pytest.approx([0.6, 0.0, exit_weight])
    assert monthly["transaction_cost"].to_list() == pytest.approx([0.0006, 0.0, exit_weight / 1000])
    assert monthly["net_return"][0] == pytest.approx((1 - 0.0006) * 1.15 - 1)
    assert monthly["n_positions"].to_list() == [1, 1, 0]
    assert monthly["sector_count"].to_list() == [1, 1, 0]
    assert monthly["maximum_position_weight"].to_list() == pytest.approx([0.6, drifted_a, 0.0])
    cash = attribution.filter(pl.col("component_type") == "cash")
    assert cash["component"].to_list() == [CASH_WEIGHT_KEY] * 3
    assert cash["effective_weight"].to_list() == pytest.approx([0.4, 1 - drifted_a, 1.0])
    assert cash["simple_return_contribution"].to_list() == [0.0, 0.0, 0.0]


def test_all_cash_with_no_previous_assets_pays_no_fees(
    executed_cash_holdings: pl.DataFrame,
) -> None:
    all_cash = executed_cash_holdings.tail(1)
    monthly = simulate_weighted_portfolio(all_cash, transaction_cost_bps=10.0)
    assert monthly.select("gross_return", "turnover", "transaction_cost", "net_return").row(0) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert monthly["benchmark_return"].item() == 0.02


def test_cash_rejects_a_made_up_execution_price_and_nonzero_return(
    executed_cash_holdings: pl.DataFrame,
) -> None:
    for column, value in (("execution_price_unadjusted", 50.0), ("realized_return", 0.01)):
        invalid = executed_cash_holdings.with_columns(
            pl.when(pl.col("ticker") == CASH_WEIGHT_KEY)
            .then(value)
            .otherwise(pl.col(column))
            .alias(column)
        )
        with pytest.raises(ValueError, match="Cash"):
            simulate_weighted_portfolio(invalid)


def test_explicit_cash_cannot_absorb_an_unknown_security_return(
    executed_cash_holdings: pl.DataFrame,
) -> None:
    invalid = executed_cash_holdings.with_columns(
        pl.when(pl.col("ticker") == "A")
        .then(None)
        .otherwise(pl.col("realized_return"))
        .alias("realized_return")
    )
    with pytest.raises(ValueError, match="Missing realized return"):
        simulate_weighted_portfolio(invalid, missing_return_policy="renormalize_available")
