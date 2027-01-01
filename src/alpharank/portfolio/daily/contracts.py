"""Typed outputs for daily research valuation; all returns are float fractions."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, TypedDict

import polars as pl

ObservationFrequency = Literal["daily", "monthly"]
DailyValuationPolicy = Literal["observed_only", "last_observed_mark_v1"]
OBSERVATIONS_PER_YEAR: Mapping[ObservationFrequency, int] = MappingProxyType(
    {"daily": 252, "monthly": 12}
)


@dataclass(frozen=True, slots=True)
class DailyLedgerResult:
    """Daily closes and their exhaustive coverage/monthly reconciliation evidence."""

    ledger: pl.DataFrame
    monthly_reconciliation: pl.DataFrame
    gaps: pl.DataFrame
    coverage: dict[str, int]


class DailyPoint(TypedDict):
    date: str
    wealth: float | None
    drawdown: float | None
    relative_wealth: float | None
    relative_drawdown: float | None


class DrawdownEpisode(TypedDict):
    depth: float
    peak_date: str
    trough_date: str
    recovery_date: str | None
    duration_days: int
    recovery_days: int | None


PeriodReturns = TypedDict(
    "PeriodReturns",
    {
        "start_date": str,
        "end_date": str,
        "return": float,
        "benchmark_return": float,
        "excess_return": float,
    },
)


class DownMonthSummary(TypedDict):
    count: int | None
    mean_return: float | None
    mean_benchmark_return: float | None
    mean_excess_return: float | None


class LossRisk(TypedDict):
    max_relative_drawdown: float | None
    max_drawdown_gap: float | None
    drawdown: DrawdownEpisode | None
    longest_drawdown: DrawdownEpisode | None
    relative_drawdown: DrawdownEpisode | None
    longest_relative_drawdown: DrawdownEpisode | None
    complete_months: int
    unavailable_months: int
    complete_12m: int
    unavailable_12m: int
    worst_month: PeriodReturns | None
    worst_month_excess: PeriodReturns | None
    worst_year: PeriodReturns | None
    worst_year_excess: PeriodReturns | None
    worst_12m: PeriodReturns | None
    worst_12m_excess: PeriodReturns | None
    down_months: DownMonthSummary


class DailySeriesView(TypedDict):
    points: list[DailyPoint]
    loss_risk: LossRisk
    metrics: dict[str, float | None]
    coverage: dict[str, int]
    annual: list[dict[str, float | int | bool | None]]
    cumulative: list[dict[str, float | int | None]]


class DailyPeriodView(TypedDict):
    requested_start: str
    requested_end: str
    start_date: str
    end_date: str
    anchor_date: str
    frequency: str
    periods_per_year: int
    series: dict[str, DailySeriesView]
