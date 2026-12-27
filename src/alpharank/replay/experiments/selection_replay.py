"""Replay a fixed union and two controls in the common monthly and daily engines."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from alpharank.portfolio import simulate_weighted_portfolio
from alpharank.portfolio.daily import DailyLedgerResult, build_daily_ledger
from alpharank.portfolio.optimizers import SelectionPolicy, allocate_union, realize_targets
from alpharank.portfolio.optimizers.selection import source_anchor
from alpharank.replay.experiments.selection_inputs import SelectionInputs

SOURCES = ("Legacy", "Boosting Top 10")
ARMS = {"original": "Origine consolidée", "equal": "Équipondéré", "sharpe": "Sharpe"}
_MONTHS = ["decision_month", "holding_month"]
_KEY = [*_MONTHS, "ticker"]
_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class SelectionReplay:
    """Retain the pending selection for inspection, never in the performance series."""

    targets: pl.DataFrame
    audit: pl.DataFrame
    holdings: pl.DataFrame
    monthly: pl.DataFrame
    daily: DailyLedgerResult
    source_errors: dict[str, float]


def _policies(
    inputs: SelectionInputs, policy: SelectionPolicy, source_weights: Mapping[str, float]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if set(inputs.signals["strategy"]) != set(source_weights) or set(source_weights) & {
        *ARMS.values(),
        "Origine",
        "SPY",
    }:
        raise ValueError("Declare every signal source once and use distinct strategy labels.")
    signals = {k: inputs.signals.filter(pl.col("strategy") == k) for k in source_weights}
    original = source_anchor(signals, source_weights).rename({"target_weight": "original"})
    sessions = inputs.prices.filter(pl.col("ticker") == "SPY.US")["date"]
    allocation = allocate_union(signals, inputs.prices, sessions, policy)
    targets = (
        allocation.candidates.rename({"target_weight": "sharpe"})
        .join(original, on=_KEY, validate="1:1")
        .with_columns(
            (1 / pl.len().over("holding_month")).alias("equal"),
            pl.col("sources").list.join(" + "),
        )
        .join(
            allocation.audit.select(*_MONTHS, "status", "observations"), on=_MONTHS, validate="m:1"
        )
        .select(*_KEY, "signal_date", "sources", *ARMS, "status", "observations")
        .sort("holding_month", "ticker")
    )
    sums = targets.group_by("holding_month").agg(pl.col(*ARMS).sum())
    if (
        targets.height != original.height
        or sums.filter(pl.any_horizontal((pl.col(*ARMS) - 1).abs() > _TOLERANCE)).height
    ):
        raise ValueError("The monthly controls must use the same fully invested universe.")
    return targets, allocation.audit


def _source_errors(
    simulated: pl.DataFrame, reference: pl.DataFrame, sources: tuple[str, ...]
) -> dict[str, float]:
    keys = ["strategy", *_MONTHS]
    original = reference.filter(pl.col("strategy").is_in(sources))
    rebuilt = simulated.filter(pl.col("strategy").is_in(sources))
    paired = original.join(rebuilt, on=keys, validate="1:1")
    if paired.is_empty() or paired.height != original.height or paired.height != rebuilt.height:
        raise ValueError("Incomplete source reproduction.")
    errors = {}
    for key in ["gross_return", "turnover", "transaction_cost", "net_return", "benchmark_return"]:
        diff = (paired[key] - paired[key + "_right"]).abs()
        if not diff.is_finite().fill_null(False).all() or (diff > _TOLERANCE).any():
            raise ValueError(f"Source reproduction failed for {key}.")
        errors[key] = float(diff.max())  # type: ignore[arg-type]
    return errors


def replay_selection(
    inputs: SelectionInputs,
    policy: SelectionPolicy = SelectionPolicy(),
    *,
    source_weights: Mapping[str, float] | None = None,
) -> SelectionReplay:
    """Verify every declared source and compare weighting against its consolidated anchor.

    REPLAY-022 defaults to the two sealed sleeves funded equally. For a different
    source set, supply all sleeve budgets explicitly alongside their reference series.
    """
    mix = dict.fromkeys(SOURCES, 0.5) if source_weights is None else source_weights
    targets, audit = _policies(inputs, policy, mix)
    policies = targets.unpivot(
        on=list(ARMS), index=_KEY, variable_name="strategy", value_name="target_weight"
    ).with_columns(pl.col("strategy").replace_strict(ARMS))
    weights = pl.concat([inputs.signals, policies.select(inputs.signals.columns)])
    pending = targets["holding_month"].max()
    invested = weights.filter(pl.col("holding_month") != pending, pl.col("target_weight") > 0)
    holdings = realize_targets(invested, inputs.outcomes)
    monthly = simulate_weighted_portfolio(
        holdings, transaction_cost_bps=inputs.cost_bps, causal_timing_policy="legacy_month_only"
    )
    errors = _source_errors(monthly, inputs.reference, tuple(mix))
    spy = inputs.reference.filter(pl.col("strategy") == "SPY")
    terms = pl.concat([monthly, spy.select(monthly.columns)], how="vertical_relaxed")
    daily = build_daily_ledger(
        holdings,
        terms,
        inputs.prices,
        benchmark_strategy="SPY",
        valuation_policy="last_observed_mark_v1",
    )
    drift = daily.monthly_reconciliation["absolute_error"]
    if not drift.is_finite().fill_null(False).all() or (drift > _TOLERANCE).any():
        raise ValueError("Daily endpoints differ from sealed monthly returns.")
    return SelectionReplay(targets, audit, holdings, monthly, daily, errors)
