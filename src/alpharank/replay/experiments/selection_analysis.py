"""Measure the active basket and its fixed index mix on a common daily calendar."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from alpharank.portfolio.daily import combine_daily_sleeves, daily_period_analysis
from alpharank.replay.experiments.selection_replay import ARMS, DIVERSIFIED_ARMS, SOURCES

_EUROPE = "Europe · VGK"
_SCOPE = "40/40/20"
_BASELINE = "Origine"
_DAY = "valuation_date"


@dataclass(frozen=True, slots=True)
class SelectionAnalysis:
    """Currency-specific wealth, common KPI views and independent baseline check."""

    wealth: pl.DataFrame
    metrics: list[dict[str, Any]]
    annual: list[dict[str, Any]]
    max_baseline_error: float


def _mixes(
    ledger: pl.DataFrame, archive: pl.DataFrame, source_weights: Mapping[str, float]
) -> dict[str, pl.DataFrame]:
    vgk = archive.filter(pl.col("strategy") == _EUROPE).select(ledger.columns)
    original = combine_daily_sleeves(ledger, source_weights, label=_BASELINE)
    pool = pl.concat([ledger, vgk, original], how="vertical_relaxed")
    variants = [_BASELINE, *ARMS.values()]
    if set(ledger["strategy"]) & set(DIVERSIFIED_ARMS.values()):
        variants.extend(DIVERSIFIED_ARMS.values())
    mixed = [
        combine_daily_sleeves(pool, {name: 0.4, "SPY": 0.4, _EUROPE: 0.2}, label=name)
        for name in variants
    ]
    benchmark = pool.filter(pl.col("strategy") == "SPY")
    return {
        "AlphaRank": pool.filter(pl.col("strategy").is_in([*variants, "SPY"])),
        _SCOPE: pl.concat([*mixed, benchmark], how="vertical_relaxed"),
    }


def _baseline_error(mixed: pl.DataFrame, archive: pl.DataFrame) -> float:
    current = mixed.filter(pl.col("strategy") == _BASELINE).sort(_DAY)
    initial = archive.filter(pl.col("strategy") == _SCOPE).sort(_DAY)
    if current.is_empty() or not current[_DAY].equals(initial[_DAY]):
        raise ValueError("Reference portfolio calendar changed.")
    error = (current["wealth"] / initial["wealth"] - 1).abs()
    if not error.is_finite().fill_null(False).all() or (error > 1e-10).any():
        raise ValueError("Reference portfolio wealth changed.")
    return float(error.max())  # type: ignore[arg-type]


def currency_paths(ledger: pl.DataFrame, rates: pl.DataFrame) -> pl.DataFrame:
    """Translate marked wealth using only historical ECB fixings, with a shared anchor."""
    fields = [
        "strategy",
        _DAY,
        "holding_month",
        "wealth",
        "turnover",
        "transaction_cost",
        "estimated_close",
    ]
    usd = ledger.select(fields).sort(_DAY, "strategy")
    fx = usd.join(rates, on=_DAY, how="left", validate="m:1", maintain_order="left")
    valid = (
        (pl.col("fx_date") <= pl.col(_DAY))
        & pl.col("usd_per_eur").is_finite()
        & (pl.col("usd_per_eur") > 0)
    )
    if fx.is_empty() or fx.filter(~valid.fill_null(False)).height:
        raise ValueError("Every session needs a positive, already known EUR fixing.")
    eur = fx.with_columns(
        (pl.col("wealth") * pl.col("usd_per_eur").first() / pl.col("usd_per_eur")).alias("wealth")
    )
    return pl.concat(
        [
            frame.select(fields).with_columns(pl.lit(name).alias("currency"))
            for name, frame in (("USD", usd), ("EUR", eur))
        ]
    )


def measure_selection(
    ledger: pl.DataFrame,
    archive: pl.DataFrame,
    rates: pl.DataFrame,
    *,
    source_weights: Mapping[str, float] | None = None,
) -> SelectionAnalysis:
    """Apply the predeclared 2026 split to the same frozen portfolios in USD and EUR."""
    mix = dict.fromkeys(SOURCES, 0.5) if source_weights is None else source_weights
    scopes = _mixes(ledger, archive, mix)
    error = _baseline_error(scopes[_SCOPE], archive)
    wealth = pl.concat(
        [
            currency_paths(frame, rates).with_columns(pl.lit(scope).alias("scope"))
            for scope, frame in scopes.items()
        ]
    )
    first, last = min(wealth[_DAY].to_list()), max(wealth[_DAY].to_list())
    periods = {
        "Complet": (first, last),
        "Avant 2026": (first, date(2025, 12, 31)),
        "2026": (date(2026, 1, 1), last),
    }
    metrics: list[dict[str, Any]] = []
    annual: list[dict[str, Any]] = []
    for key, frame in wealth.partition_by(["scope", "currency"], as_dict=True).items():
        for period, (start, end) in periods.items():
            view = daily_period_analysis(frame, start=start, end=end, benchmark_strategy="SPY")
            for name, series in view["series"].items():
                label = {"scope": key[0], "currency": key[1], "strategy": name}
                if series["coverage"]["missing_closes"]:
                    raise ValueError("Incomplete valuation calendar.")
                metrics.append(
                    {**label, "period": period, **series["metrics"], **series["coverage"]}
                )
                if period == "Complet":
                    annual.extend(
                        {**label, "year": row["year"], "total_return": row["return"]}
                        for row in series["annual"]
                    )
    return SelectionAnalysis(wealth, metrics, annual, error)
