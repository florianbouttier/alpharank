"""Dated underwater episodes and matched returns on complete calendar periods."""

from __future__ import annotations

import math
from calendar import monthrange
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from alpharank.portfolio.daily.contracts import (
    DailyPoint,
    DownMonthSummary,
    DrawdownEpisode,
    LossRisk,
    PeriodReturns,
)
from alpharank.portfolio.daily.statistics import finite_metric

_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class _Extrema:
    count: int
    missing: int
    absolute: PeriodReturns | None
    active: PeriodReturns | None


@dataclass(frozen=True, slots=True)
class _CalendarLosses:
    month: _Extrema
    year: _Extrema
    rolling: _Extrema
    down_months: DownMonthSummary


def _drawdowns(values: NDArray[np.float64]) -> NDArray[np.float64]:
    # A missing peak makes all subsequent depths unknown, even when wealth resumes.
    return values / np.maximum.accumulate(values) - 1


def _episodes(
    depths: NDArray[np.float64], days: tuple[date, ...]
) -> tuple[DrawdownEpisode | None, DrawdownEpisode | None]:
    if not np.isfinite(depths).all():
        return None, None
    deepest: DrawdownEpisode | None = None
    longest: DrawdownEpisode | None = None
    peak = trough = 0
    for i in range(1, len(depths)):
        recovered = depths[i] >= -_TOLERANCE
        if not recovered and (trough == peak or depths[i] < depths[trough] - _TOLERANCE):
            trough = i
        if not recovered and i < len(depths) - 1:
            continue
        if trough != peak:
            episode: DrawdownEpisode = {
                "depth": float(depths[trough]),
                "peak_date": days[peak].isoformat(),
                "trough_date": days[trough].isoformat(),
                "recovery_date": days[i].isoformat() if recovered else None,
                "duration_days": (days[i] - days[peak]).days,
                "recovery_days": (days[i] - days[trough]).days if recovered else None,
            }
            if deepest is None or episode["depth"] < deepest["depth"] - _TOLERANCE:
                deepest = episode
            if longest is None or episode["duration_days"] > longest["duration_days"]:
                longest = episode
        peak = trough = i
    return deepest, longest


def _extrema(rows: Sequence[PeriodReturns | None]) -> _Extrema:
    valid = [row for row in rows if row is not None]
    missing = len(rows) - len(valid)

    def minimum(key: Literal["return", "excess_return"]) -> PeriodReturns | None:
        if missing or not valid:
            return None
        worst = valid[0]
        for row in valid[1:]:
            if row[key] < worst[key] - _TOLERANCE:
                worst = row
        return worst

    return _Extrema(len(rows), missing, minimum("return"), minimum("excess_return"))


def _down_months(months: Sequence[PeriodReturns | None]) -> DownMonthSummary:
    available = bool(months) and None not in months
    down = [
        row
        for row in months
        if available and row is not None and row["benchmark_return"] < -_TOLERANCE
    ]

    def average(key: Literal["return", "benchmark_return", "excess_return"]) -> float | None:
        return sum(row[key] for row in down) / len(down) if down else None

    return {
        "count": len(down) if available else None,
        "mean_return": average("return"),
        "mean_benchmark_return": average("benchmark_return"),
        "mean_excess_return": average("excess_return"),
    }


def _month_index(day: date) -> int:
    return day.year * 12 + day.month - 1


def _month_start(index: int) -> date:
    year, month = divmod(index, 12)
    return date(year, month + 1, 1)


def calendar_month_end(day: date) -> date:
    """Resolve the civil bound separately from a ledger's last observed close."""
    return day.replace(day=monthrange(day.year, day.month)[1])


def _period(
    wealth: NDArray[np.float64],
    benchmark: NDArray[np.float64],
    closes: Mapping[int, int],
    first: int,
    last: int,
) -> PeriodReturns | None:
    anchor, finish = closes.get(first - 1), closes.get(last)
    if anchor is None or finish is None:
        return None
    total = float(wealth[finish] / wealth[anchor] - 1)
    spy = float(benchmark[finish] / benchmark[anchor] - 1)
    if not math.isfinite(total) or not math.isfinite(spy):
        return None
    return {
        "start_date": _month_start(first).isoformat(),
        "end_date": calendar_month_end(_month_start(last)).isoformat(),
        "return": total,
        "benchmark_return": spy,
        "excess_return": total - spy,
    }


def _calendar_losses(
    wealth: NDArray[np.float64],
    benchmark: NDArray[np.float64],
    days: tuple[date, ...],
    start: date,
    end: date,
) -> _CalendarLosses:
    closes = {_month_index(day): i for i, day in enumerate(days)}
    first = _month_index(start) + int(start.day != 1)
    last = _month_index(end) - int(end != calendar_month_end(end))
    months = [_period(wealth, benchmark, closes, i, i) for i in range(first, last + 1)]
    rolling, years = [], []
    for i in range(first + 11, last + 1):
        row = _period(wealth, benchmark, closes, i - 11, i)
        rolling.append(row)
        if i % 12 == 11:
            years.append(row)
    return _CalendarLosses(
        _extrema(months), _extrema(years), _extrema(rolling), _down_months(months)
    )


def loss_projection(
    wealth: NDArray[np.float64],
    benchmark: NDArray[np.float64],
    days: tuple[date, ...],
    *,
    start: date,
    end: date,
) -> tuple[list[DailyPoint], LossRisk]:
    """Project paths and extrema for displayed series only, never for the frontier grid."""
    capital, spy = wealth / wealth[0], benchmark / benchmark[0]
    relative = capital / spy
    depths, relative_depths = _drawdowns(capital), _drawdowns(relative)
    deepest, longest = _episodes(depths, days)
    deepest_relative, longest_relative = _episodes(relative_depths, days)
    points: list[DailyPoint] = [
        {
            "date": day.isoformat(),
            "wealth": finite_metric(capital[i]),
            "drawdown": finite_metric(depths[i]),
            "relative_wealth": finite_metric(relative[i]),
            "relative_drawdown": finite_metric(relative_depths[i]),
        }
        for i, day in enumerate(days)
    ]
    calendar = _calendar_losses(wealth, benchmark, days, start, end)
    return points, {
        "max_relative_drawdown": finite_metric(relative_depths.min()),
        "max_drawdown_gap": finite_metric(depths.min() - _drawdowns(spy).min()),
        "drawdown": deepest,
        "longest_drawdown": longest,
        "relative_drawdown": deepest_relative,
        "longest_relative_drawdown": longest_relative,
        "complete_months": calendar.month.count,
        "unavailable_months": calendar.month.missing,
        "complete_12m": calendar.rolling.count,
        "unavailable_12m": calendar.rolling.missing,
        "worst_month": calendar.month.absolute,
        "worst_month_excess": calendar.month.active,
        "worst_year": calendar.year.absolute,
        "worst_year_excess": calendar.year.active,
        "worst_12m": calendar.rolling.absolute,
        "worst_12m_excess": calendar.rolling.active,
        "down_months": calendar.down_months,
    }
