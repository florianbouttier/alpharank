from __future__ import annotations

import numpy as np
import polars as pl

from alpharank.portfolio.allocation import (
    CASH_WEIGHT_KEY,
    drifted_weights_after_returns,
    portfolio_turnover,
)
from alpharank.portfolio.contracts import (
    empty_monthly_returns,
    validate_causal_timing,
    validate_holdings,
    validate_monthly_returns,
)
from alpharank.portfolio.costs import (
    TransactionCostModel,
    reinvested_capital_fraction,
    transaction_cost_components,
)


def simulate_weighted_portfolio(
    holdings: pl.DataFrame,
    *,
    transaction_cost_bps: float = 0.0,
    transaction_cost_model: TransactionCostModel | None = None,
    missing_return_policy: str = "raise",
    causal_timing_policy: str = "require_explicit",
    validate: bool = True,
) -> pl.DataFrame:
    """Simulate monthly long-only holdings through one canonical return engine.

    Missing selected returns fail closed by default. Callers replaying the
    historical Legacy convention may request ``renormalize_available``
    explicitly; that policy excludes missing returns and scales the remaining
    weights to one for performance while leaving target weights unchanged for
    turnover. New runs also fail unless their feature, signal, execution and
    return-observation timestamps prove causal ordering. The explicit
    ``legacy_month_only`` escape hatch exists only to reproduce a named audited
    non-causal baseline.

    An explicit cash row represents uninvested capital in the executed weights.
    """

    if transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps must be non-negative.")
    if transaction_cost_model is not None and transaction_cost_bps != 0.0:
        raise ValueError("Use either transaction_cost_bps or transaction_cost_model, not both.")
    if missing_return_policy not in {"renormalize_available", "raise"}:
        raise ValueError(f"Unsupported missing_return_policy={missing_return_policy!r}.")
    if causal_timing_policy not in {"require_explicit", "legacy_month_only"}:
        raise ValueError(f"Unsupported causal_timing_policy={causal_timing_policy!r}.")
    if holdings.is_empty():
        return empty_monthly_returns()
    if validate:
        validate_holdings(holdings)
        if causal_timing_policy == "require_explicit":
            validate_causal_timing(holdings)

    rows: list[dict[str, object]] = []
    pretrade_by_strategy: dict[str, dict[str, float]] = {}
    ordered = holdings.sort(["strategy", "decision_month", "ticker"])
    for month in ordered.partition_by(
        ["strategy", "decision_month", "holding_month"],
        maintain_order=True,
    ):
        strategy = str(month["strategy"][0])
        target_weights = month["target_weight"].to_numpy().astype(float)
        tickers = month["ticker"].to_list()
        current = dict(zip(tickers, target_weights, strict=True))
        turnover = portfolio_turnover(pretrade_by_strategy.get(strategy, {}), current)
        has_cash = CASH_WEIGHT_KEY in current
        realized = month["realized_return"].to_numpy().astype(float)
        available = np.isfinite(realized)
        if not np.all(available) and (has_cash or missing_return_policy == "raise"):
            raise ValueError(
                f"Missing realized return for strategy={strategy}, "
                f"decision_month={month['decision_month'][0]}."
            )
        if not np.any(available):
            raise ValueError(
                f"No realized return is available for strategy={strategy}, "
                f"decision_month={month['decision_month'][0]}."
            )
        weights = target_weights[available]
        weight_sum = 1.0 if has_cash else weights.sum()
        gross_return = float(np.dot(weights / weight_sum, realized[available]))

        benchmark_values = month["benchmark_return"].to_numpy().astype(float)
        finite_benchmark = benchmark_values[np.isfinite(benchmark_values)]
        if finite_benchmark.size == 0:
            raise ValueError("No finite benchmark return is available for a portfolio month.")
        benchmark_return = float(finite_benchmark[0])
        if not np.allclose(finite_benchmark, benchmark_return, rtol=0.0, atol=1e-12):
            raise ValueError("Benchmark return is inconsistent inside a portfolio month.")

        active_cost_model = transaction_cost_model or TransactionCostModel(
            scenario_id=f"linear-{float(transaction_cost_bps):g}bps",
            commission_bps=float(transaction_cost_bps),
        )
        cost_components = transaction_cost_components(turnover, active_cost_model)
        transaction_cost = float(cost_components["transaction_cost"])
        net_return = (
            gross_return * reinvested_capital_fraction(month, transaction_cost) - transaction_cost
        )
        active_return = net_return - benchmark_return
        relative_return = (
            (1.0 + net_return) / (1.0 + benchmark_return) - 1.0
            if abs(1.0 + benchmark_return) > 1e-12
            else float("nan")
        )
        rows.append(
            {
                "strategy": strategy,
                "decision_month": month["decision_month"][0],
                "holding_month": month["holding_month"][0],
                "gross_return": gross_return,
                "turnover": turnover,
                "transaction_cost": transaction_cost,
                "cost_scenario_id": cost_components["cost_scenario_id"],
                "spread_cost": cost_components["spread_cost"],
                "slippage_cost": cost_components["slippage_cost"],
                "impact_cost": cost_components["impact_cost"],
                "commission_cost": cost_components["commission_cost"],
                "fx_cost": cost_components["fx_cost"],
                "net_return": net_return,
                "benchmark_return": benchmark_return,
                "active_return": active_return,
                "relative_return": relative_return,
                **_position_exposures(month),
            }
        )
        pretrade_by_strategy[strategy] = _pretrade_weights(month, current, realized, available)

    result = pl.DataFrame(rows).sort(["strategy", "decision_month"])
    if validate:
        validate_monthly_returns(result)
    return result


def _pretrade_weights(
    month: pl.DataFrame,
    current: dict[str, float],
    realized: np.ndarray,
    available: np.ndarray,
) -> dict[str, float]:
    drift_returns = dict(zip(current, np.where(available, realized, 0.0), strict=True))
    ending_tickers = (
        dict(zip(current, month["ending_ticker"].to_list(), strict=True))
        if "ending_ticker" in month
        else None
    )
    ending_cash_fractions = (
        dict(zip(current, month["ending_cash_fraction"].to_list(), strict=True))
        if "ending_cash_fraction" in month
        else None
    )
    if CASH_WEIGHT_KEY in current:
        if ending_tickers is not None:
            ending_tickers[CASH_WEIGHT_KEY] = CASH_WEIGHT_KEY
        if ending_cash_fractions is not None:
            ending_cash_fractions[CASH_WEIGHT_KEY] = 0.0
    return drifted_weights_after_returns(
        current,
        drift_returns,
        ending_tickers=ending_tickers,
        ending_cash_fractions=ending_cash_fractions,
    )


def _sector_summary(month: pl.DataFrame) -> tuple[int, float]:
    if month.is_empty() or "sector" not in month.columns:
        return 0, 0.0
    sectors = (
        month.with_columns(pl.col("sector").fill_null("Unknown").cast(pl.Utf8))
        .group_by("sector")
        .agg(pl.col("target_weight").sum().alias("weight"))
    )
    maximum_weight = sectors["weight"].max()
    if isinstance(maximum_weight, bool) or not isinstance(maximum_weight, (int, float)):
        raise ValueError("Sector weights must contain finite numbers.")
    return sectors.height, float(maximum_weight)


def _position_exposures(month: pl.DataFrame) -> dict[str, int | float]:
    positions = month.filter(pl.col("ticker") != CASH_WEIGHT_KEY)
    sectors, maximum_sector_weight = _sector_summary(positions)
    return {
        "n_positions": positions.height,
        "maximum_position_weight": float(np.max(positions["target_weight"].to_numpy(), initial=0)),
        "maximum_sector_weight": maximum_sector_weight,
        "sector_count": sectors,
    }
