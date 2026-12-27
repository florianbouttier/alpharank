"""Daily paths of strategy sleeves with explicit monthly or entry-only rebalance."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray


def _aligned_frames(ledger: pl.DataFrame, names: tuple[str, ...]) -> list[pl.DataFrame]:
    frames = [ledger.filter(pl.col("strategy") == name).sort("valuation_date") for name in names]
    days = frames[0]["valuation_date"]
    if (
        days.is_empty()
        or days.null_count()
        or days.n_unique() != len(days)
        or any(not days.equals(frame["valuation_date"]) for frame in frames[1:])
    ):
        raise ValueError(
            "Every selected sleeve must share the full daily calendar, including gaps."
        )
    return frames


def _sleeve_frames(
    ledger: pl.DataFrame, allocations: Mapping[str, float]
) -> tuple[list[pl.DataFrame], NDArray[np.float64]]:
    if not allocations or not all(math.isfinite(w) and w >= 0 for w in allocations.values()):
        raise ValueError("Strategy sleeves require finite non-negative allocation weights.")
    if not math.isclose(sum(allocations.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Strategy sleeve allocations must sum to one.")
    positive = {name: weight for name, weight in allocations.items() if weight > 0}
    frames = _aligned_frames(ledger, tuple(positive))
    return frames, np.asarray(list(positive.values()), dtype=float)


def _monthly_path(frames: list[pl.DataFrame], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    if "sealed_monthly_return" not in frames[0].columns or "month_factor" not in frames[0].columns:
        raise ValueError("Monthly sleeve rebalancing requires sealed monthly anchors.")
    factors = np.column_stack([frame["month_factor"].to_numpy() for frame in frames]).astype(float)
    return_field = (
        "valuation_monthly_return"
        if "valuation_monthly_return" in frames[0].columns
        else "sealed_monthly_return"
    )
    returns = np.column_stack([frame[return_field].to_numpy() for frame in frames]).astype(float)
    months = frames[0]["holding_month"].to_list()
    path = np.empty(len(months), dtype=float)
    capital, current = 1.0, months[0]
    for index, month in enumerate(months):
        if month != current:
            capital *= 1 + float(np.dot(returns[index - 1], weights))
            current = month
        path[index] = capital * float(np.dot(factors[index], weights))
    return path


def _weighted_columns(
    result: pl.DataFrame,
    frames: list[pl.DataFrame],
    weights: NDArray[np.float64],
    columns: tuple[str, ...],
) -> pl.DataFrame:
    for column in columns:
        if all(column in frame.columns for frame in frames):
            values = np.column_stack([frame[column].to_numpy() for frame in frames]).astype(float)
            result = result.with_columns(pl.Series(column, values @ weights).fill_nan(None))
    return result


def combine_daily_sleeves(
    ledger: pl.DataFrame,
    allocations: Mapping[str, float],
    *,
    label: str = "Portefeuille composé",
    rebalance: Literal["monthly", "entry"] = "monthly",
) -> pl.DataFrame:
    """Combine whole sleeves, never daily-rebalance their constituent securities.

    A historical mix resets sleeve weights monthly and preserves their recorded
    net returns/costs. Entry-only follow-up keeps the original sleeve shares.
    No additional transfer cost or netting of duplicate securities is assumed.
    """
    frames, weights = _sleeve_frames(ledger, allocations)
    if rebalance == "monthly":
        path = _monthly_path(frames, weights)
    elif rebalance == "entry":
        path = (
            np.column_stack([frame["wealth"].to_numpy() for frame in frames]).astype(float)
            @ weights
        )
    else:
        raise ValueError("Unknown sleeve rebalance frequency.")
    result = frames[0].with_columns(
        pl.lit(label).alias("strategy"), pl.Series("wealth", path).fill_nan(None)
    )
    if rebalance == "monthly":
        result = _weighted_columns(
            result,
            frames,
            weights,
            ("month_factor", "sealed_monthly_return", "valuation_monthly_return"),
        )
    if all("estimated_close" in frame.columns for frame in frames):
        estimates = np.column_stack([frame["estimated_close"].to_numpy() for frame in frames])
        result = result.with_columns(pl.Series("estimated_close", estimates.any(axis=1)))
    if "daily_return" in result.columns:
        result = result.with_columns(
            (pl.col("wealth") / pl.col("wealth").shift(1) - 1).alias("daily_return")
        )
    result = _weighted_columns(result, frames, weights, ("transaction_cost", "turnover"))
    for column in ["n_positions", "maximum_position_weight", "maximum_sector_weight"]:
        if column in result.columns:
            result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias(column))
    return result


def daily_correlations(
    ledger: pl.DataFrame, strategies: tuple[str, ...], *, benchmark_strategy: str
) -> dict[str, object]:
    """Pearson on same-date daily returns and active returns; no pairwise gap deletion."""
    names = tuple(dict.fromkeys((*strategies, benchmark_strategy)))
    frames = _aligned_frames(ledger, names)
    wealth = np.column_stack([frame["wealth"].to_numpy() for frame in frames]).astype(float)
    returns = wealth[1:] / wealth[:-1] - 1
    active = returns - returns[:, [names.index(benchmark_strategy)]]

    def correlation_matrix(values: NDArray[np.float64]) -> list[list[float | None]]:
        matrix = []
        for first in values.T:
            row = []
            for second in values.T:
                valid = np.isfinite(first).all() and np.isfinite(second).all() and len(first) > 1
                correlation = (
                    float(np.corrcoef(first, second)[0, 1])
                    if valid and np.std(first) > 0 and np.std(second) > 0
                    else None
                )
                row.append(correlation)
            matrix.append(row)
        return matrix

    return {
        "strategies": list(names),
        "returns": correlation_matrix(returns),
        "active_returns": correlation_matrix(active),
    }
