"""Combine independent monthly nominations before attaching any realized returns."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from alpharank.portfolio.allocation import CASH_WEIGHT_KEY, equal_weights
from alpharank.portfolio.contracts import validate_holdings
from alpharank.portfolio.optimizers.max_sharpe import SharpeConfig
from alpharank.portfolio.optimizers.policy import (
    AllocationSample,
    SharpeRule,
    WeightDecision,
    WeightRule,
)

KEY = ("decision_month", "holding_month", "ticker")
_WEIGHT_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    """The declared calendar must cover the end of each signal month."""

    strategy: str = "Union Max Sharpe"
    lookback: int = 252
    minimum: int = 63
    optimizer: SharpeConfig = SharpeConfig()
    source_weights: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not self.strategy.strip() or not 2 <= self.minimum <= self.lookback:
            raise ValueError("Provide a strategy name and 2 <= minimum <= lookback.")


@dataclass(frozen=True, slots=True)
class SelectionAllocation:
    """Invested targets, complete union including zero weights, and one audit row per month."""

    targets: pl.DataFrame
    candidates: pl.DataFrame
    audit: pl.DataFrame


@dataclass(frozen=True, slots=True)
class _Market:
    days: list[date]
    ends: dict[date, int]
    columns: dict[str, int]
    prices: NDArray[np.float64]


def _nominations(name: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Validate membership before optionally admitting an explicit weight anchor."""
    if not name.strip() or frame.is_empty():
        raise ValueError("Each named source must supply nominations.")
    selected = frame.select(KEY)
    if selected.dtypes != [pl.Date, pl.Date, pl.String]:
        raise ValueError(f"Expected two Date columns and a String ticker in {name}.")
    invalid = selected.filter(
        pl.any_horizontal(pl.all().is_null())
        | (pl.col("decision_month").dt.day() != 1)
        | (pl.col("decision_month").dt.offset_by("1mo") != pl.col("holding_month"))
        | (pl.col("ticker").str.strip_chars() != pl.col("ticker"))
        | pl.col("ticker").is_in(["", CASH_WEIGHT_KEY])
    )
    if invalid.height or selected.is_duplicated().any():
        raise ValueError(f"Invalid or duplicate monthly nomination in {name}.")
    return selected.with_columns(pl.lit(name).alias("source"))


def nomination_union(signals: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """Take a set union over the identical decision calendar of every source."""
    return _union(signals, None)


def source_anchor(
    signals: Mapping[str, pl.DataFrame], source_weights: Mapping[str, float]
) -> pl.DataFrame:
    """Combine declared source budgets into one fully invested target per ticker and month."""
    return _union(signals, source_weights).select(*KEY, pl.col("_anchor").alias("target_weight"))


def _weighted_nominations(name: str, frame: pl.DataFrame, budget: float) -> pl.DataFrame:
    selected = _nominations(name, frame)
    if "target_weight" not in frame.columns or not frame.schema["target_weight"].is_numeric():
        raise ValueError(f"Anchored source {name} requires numeric target_weight.")
    weights = frame["target_weight"].cast(pl.Float64)
    if not (weights.is_finite() & (weights > 0)).fill_null(False).all():
        raise ValueError(f"Anchored source {name} requires finite positive target_weight.")
    weighted = selected.with_columns(weights)
    totals = weighted.group_by("holding_month").agg(pl.col("target_weight").sum())
    if ((totals["target_weight"] - 1).abs() > _WEIGHT_TOLERANCE).any():
        raise ValueError(f"Monthly target_weight must sum to one in {name}.")
    return weighted.with_columns(pl.col("target_weight") * budget)


def _union(
    signals: Mapping[str, pl.DataFrame], source_weights: Mapping[str, float] | None
) -> pl.DataFrame:
    if not signals:
        raise ValueError("Expected at least one source of monthly nominations.")
    aggregates = [pl.col("source").sort().alias("sources")]
    if source_weights is None:
        nominations = pl.concat([_nominations(k, v) for k, v in signals.items()])
    else:
        if (
            set(signals) != set(source_weights)
            or any(not 0 < w <= 1 for w in source_weights.values())
            or abs(math.fsum(source_weights.values()) - 1) > _WEIGHT_TOLERANCE
        ):
            raise ValueError("Expected positive source weights summing to one for all sources.")
        nominations = pl.concat(
            [_weighted_nominations(k, signals[k], source_weights[k]) for k in sorted(signals)]
        )
        aggregates.append(pl.col("target_weight").sum().alias("_anchor"))
    counts = nominations.group_by("decision_month").agg(pl.col("source").n_unique())
    if counts.filter(pl.col("source") != len(signals)).height:
        raise ValueError("Source calendars differ. Refusing to omit a source for any month.")
    return nominations.group_by(KEY).agg(aggregates).sort(KEY)


def _prepare_market(
    nominations: pl.DataFrame, prices: pl.DataFrame, sessions: pl.Series, benchmark: str | None
) -> _Market:
    if sessions.dtype != pl.Date or sessions.null_count() or sessions.n_unique() != len(sessions):
        raise ValueError("Market sessions must be distinct non-null dates.")
    days: list[date] = sessions.sort().to_list()
    # A subsequent calendar month confirms that the last decision month is complete.
    ends = {
        day.replace(day=1): i for i, day in enumerate(days[:-1]) if days[i + 1].month != day.month
    }
    missing = set(nominations["decision_month"]) - ends.keys()
    if missing:
        raise ValueError(f"Missing completed market month: {min(missing)}.")
    names = sorted(nominations["ticker"].unique().to_list())
    if benchmark is not None and benchmark not in names:
        names.append(benchmark)
    last = max(ends[k] for k in nominations["decision_month"].unique())
    quotes = prices.select("date", "ticker", "adjusted_close").filter(
        pl.col("ticker").is_in(names), pl.col("date") <= days[last]
    )
    if quotes.select("date", "ticker").is_duplicated().any():
        raise ValueError("Duplicate security/date in adjusted prices.")
    wide = quotes.pivot(on="ticker", index="date", values="adjusted_close")
    absent = set(names) - set(wide.columns)
    if absent:
        raise ValueError(f"Missing security price history: {sorted(absent)}.")
    calendar = pl.DataFrame({"date": days[: last + 1]})
    aligned = calendar.join(wide, on="date", how="left", maintain_order="left")
    matrix = aligned.select(names).to_numpy().astype(np.float64, copy=False)
    return _Market(days, ends, {n: i for i, n in enumerate(names)}, matrix)


def _trailing_sample(
    market: _Market, month: date, names: list[str], lookback: int, benchmark: str | None
) -> tuple[AllocationSample, list[date]]:
    end = market.ends[month]
    columns = [market.columns[n] for n in names]
    current = market.prices[end, columns]
    if not np.all(np.isfinite(current) & (current > 0)):
        raise ValueError(f"Missing or invalid decision close for {month}.")
    # Keep adjacent market sessions only. Never bridge a missing close or sample the signal day.
    start = max(0, end - lookback - 1)
    window = market.prices[start:end, columns]
    if np.isinf(window).any() or np.any(window <= 0):
        raise ValueError(f"Invalid historical adjusted price at decision {month}.")
    observed = np.asarray(np.isfinite(window).all(axis=1), dtype=np.bool_)
    indices = np.flatnonzero(observed[:-1] & observed[1:])
    returns = window[indices + 1] / window[indices] - 1.0
    returns.setflags(write=False)
    reference = None
    if benchmark is not None:
        levels = market.prices[start:end, market.columns[benchmark]]
        pairs = levels[np.column_stack((indices, indices + 1))]
        if not np.isfinite(pairs).all() or np.any(pairs <= 0):
            raise ValueError(f"Missing or invalid benchmark observation for {month}.")
        reference = pairs[:, 1] / pairs[:, 0] - 1.0
        reference.setflags(write=False)
    dates = [market.days[start + int(i) + 1] for i in indices]
    return AllocationSample(returns, reference), dates


def _allocate_month(
    candidates: pl.DataFrame, market: _Market, policy: SelectionPolicy, rule: WeightRule
) -> tuple[pl.DataFrame, dict[str, object]]:
    month = candidates["decision_month"][0]
    names = candidates["ticker"].to_list()
    if not 1 / len(names) <= rule.max_weight <= 1:
        raise ValueError(f"Infeasible position cap for {len(names)} nominations at {month}.")
    sample, dates = _trailing_sample(market, month, names, policy.lookback, rule.benchmark_ticker)
    if "_anchor" in candidates.columns:
        anchor = candidates["_anchor"].to_numpy()
        anchor.setflags(write=False)
        sample = replace(sample, anchor=anchor)
        candidates = candidates.drop("_anchor")
    if len(dates) < policy.minimum:
        solution = WeightDecision(equal_weights(len(names)), "equal_short_history")
    else:
        solution = rule.solve(sample)
    solution.validate(len(names), rule.max_weight)
    weights = solution.weights
    signal_date = market.days[market.ends[month]]
    rows = candidates.with_columns(
        pl.lit(policy.strategy).alias("strategy"),
        pl.lit(signal_date).alias("signal_date"),
        pl.Series("target_weight", weights, dtype=pl.Float64),
    )
    audit = {
        "strategy": policy.strategy,
        "decision_month": month,
        "holding_month": candidates["holding_month"][0],
        "signal_date": signal_date,
        "first_return_date": dates[0] if dates else None,
        "last_return_date": dates[-1] if dates else None,
        "observations": len(dates),
        "status": solution.status,
        "candidate_count": len(names),
        "selected_count": int(np.count_nonzero(weights)),
        "expected_sharpe": solution.expected_sharpe,
    }
    return rows, audit


def allocate_union(
    signals: Mapping[str, pl.DataFrame],
    prices: pl.DataFrame,
    sessions: pl.Series,
    policy: SelectionPolicy = SelectionPolicy(),
    *,
    rule: WeightRule | None = None,
) -> SelectionAllocation:
    """Consume any number of monthly selectors on an authoritative trading calendar.

    Signals must use canonical instrument keys for each decision. Feed only nominated
    rows. The caller supplies adjusted closes for the same instruments and vintage.
    The separate price calendar must include at least the following month's first
    session. By default SharpeRule uses policy.optimizer. An explicit rule
    owns its position cap and declares its optional benchmark by ticker.
    Only explicit policy.source_weights admit target_weight into the decision as a
    consolidated anchor. Otherwise each source contributes membership alone.
    Outcome fields are not read and no training or valuation is performed.
    """
    union = _union(signals, policy.source_weights)
    selected_rule = SharpeRule(policy.optimizer) if rule is None else rule
    market = _prepare_market(union, prices, sessions, selected_rule.benchmark_ticker)
    rows, audit = zip(
        *(
            _allocate_month(group, market, policy, selected_rule)
            for group in union.partition_by("decision_month", maintain_order=True)
        ),
        strict=True,
    )
    candidates = pl.concat(rows)
    targets = candidates.filter(pl.col("target_weight") > 0).select(
        "strategy", *KEY, "signal_date", "target_weight"
    )
    diagnostics = pl.from_dicts(
        list(audit),
        schema_overrides={
            "first_return_date": pl.Date,
            "last_return_date": pl.Date,
            "expected_sharpe": pl.Float64,
        },
    )
    return SelectionAllocation(targets, candidates, diagnostics)


def realize_targets(targets: pl.DataFrame, outcomes: pl.DataFrame) -> pl.DataFrame:
    """Attach one observed outcome per selected key after freezing the allocation.

    Only completed months belong here. Unpriced selected rows fail even if another
    member of the union has a valid outcome. Never drop or redistribute them.
    """
    realized = outcomes.select(*KEY, "realized_return", "benchmark_return")
    if realized.select(KEY).is_duplicated().any():
        raise ValueError("Duplicate security outcome. Reconcile source data first.")
    holdings = targets.join(realized, on=list(KEY), how="left", validate="m:1")
    missing = holdings.filter(
        ~pl.all_horizontal(
            pl.col("realized_return").is_finite(), pl.col("benchmark_return").is_finite()
        ).fill_null(False)
    )
    if missing.height:
        raise ValueError(f"Missing selected outcome: {missing.select(KEY).row(0)}.")
    validate_holdings(holdings)
    return holdings.sort("strategy", "holding_month", "ticker")
