"""Measure concentration and joint exposures using only the allocation sample."""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

from alpharank.portfolio.optimizers.diversification import DiversificationRule
from alpharank.portfolio.optimizers.selection import (
    SelectionPolicy,
    _prepare_market,
    _trailing_sample,
)
from alpharank.portfolio.risk import return_correlations
from alpharank.portfolio.risk.concentration import weight_concentration
from alpharank.portfolio.risk.redundancy import redundancy_matrix


def diversification_diagnostics(
    targets: pl.DataFrame,
    prices: pl.DataFrame,
    variants: Mapping[str, str],
    policy: SelectionPolicy,
    rule: DiversificationRule,
) -> pl.DataFrame:
    """Compare unscaled penalty terms at identical dates, including zero-weight candidates."""
    reference = rule.benchmark_ticker
    sessions = prices.filter(pl.col("ticker") == reference)["date"]
    market = _prepare_market(targets, prices, sessions, reference)
    rows = []
    ordered = targets.sort("holding_month", "ticker")
    for frame in ordered.partition_by("holding_month", maintain_order=True):
        sample, dates = _trailing_sample(
            market,
            frame["decision_month"][0],
            frame["ticker"].to_list(),
            policy.lookback,
            reference,
        )
        if (
            sample.benchmark is None
            or frame["observations"].to_list() != [len(dates)] * frame.height
        ):
            raise ValueError("Decision and diagnostic windows disagree.")
        matrices = {}
        if len(dates) >= policy.minimum:
            raw, active = return_correlations(sample.returns, sample.benchmark)
            matrices = {
                "raw_exposure": redundancy_matrix(raw, threshold=rule.threshold),
                "active_exposure": redundancy_matrix(active, threshold=rule.threshold),
            }
        for column, name in variants.items():
            weights = frame[column].to_numpy()
            concentration = weight_concentration(weights)
            rows.append(
                {
                    "holding_month": frame["holding_month"][0],
                    "strategy": name,
                    "observations": len(dates),
                    "max_weight": float(weights.max()),
                    "hhi": concentration.hhi,
                    "effective_count": concentration.effective_count,
                    "raw_exposure": None,
                    "active_exposure": None,
                    **{k: float(weights @ cost @ weights) for k, cost in matrices.items()},
                }
            )
    return pl.from_dicts(rows, infer_schema_length=None)
