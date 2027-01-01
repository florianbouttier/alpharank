"""Prepare a daily window and chart projections using only included observations."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from alpharank.portfolio.daily.contracts import (
    OBSERVATIONS_PER_YEAR,
    DailyPeriodView,
    DailySeriesView,
    ObservationFrequency,
)
from alpharank.portfolio.daily.ledger import PARITY_TOLERANCE
from alpharank.portfolio.daily.loss_risk import calendar_month_end, loss_projection
from alpharank.portfolio.daily.statistics import (
    close_window_metrics,
    daily_year_views,
    operation_metrics,
    year_summary,
)


def _window_days(ledger: pl.DataFrame, start: date, end: date) -> tuple[date, ...]:
    if end < start:
        raise ValueError("The end date must not precede the start date.")
    calendar = sorted(ledger["valuation_date"].unique().to_list())
    if not calendar or end < calendar[0] or start > calendar[-1]:
        raise ValueError("The requested dates lie outside the daily source coverage.")
    earlier = [day for day in calendar if day < start]
    anchor = earlier[-1] if earlier else calendar[0]
    days = tuple(day for day in calendar if anchor <= day <= end)
    if len(days) < 2:
        raise ValueError("The selected interval contains no realized trading-session return.")
    return days


def _matched_month_end(reference: pl.DataFrame, last: date) -> bool:
    """A repeated return cannot certify a terminal observation on its own."""
    required = {"holding_month", "month_factor", "sealed_monthly_return"}
    if not required.issubset(reference.columns):
        return False
    month = last.replace(day=1)
    if reference["holding_month"][-1] != month:
        return False
    sealed = reference["sealed_monthly_return"][-1]
    factor = reference["month_factor"][-1]
    if sealed is None or factor is None or not np.isfinite([sealed, factor]).all():
        return False
    previous = reference.filter(pl.col("valuation_date") < month)
    prior_month = (month - timedelta(days=1)).replace(day=1)
    if previous.is_empty() or previous["valuation_date"][-1].replace(day=1) != prior_month:
        return False
    observed = reference["wealth"][-1] / previous["wealth"][-1]
    return bool(
        abs(factor - 1 - sealed) <= PARITY_TOLERANCE and abs(observed - factor) <= PARITY_TOLERANCE
    )


def _covered_end(reference: pl.DataFrame, end: date, frequency: ObservationFrequency) -> date:
    """A weekday closure needs the actual date from the sealed monthly calendar."""
    last: date = reference["valuation_date"][-1]
    civil_end = calendar_month_end(last)
    if last == civil_end or end < civil_end:
        return last
    workdays = int(np.busday_count(last + timedelta(days=1), civil_end + timedelta(days=1)))
    if workdays > 1:
        return last
    if workdays and frequency == "daily":
        if (
            "monthly_reference_close" not in reference.columns
            or not reference["monthly_reference_close"][-1]
        ):
            return last
    return civil_end if _matched_month_end(reference, last) else last


def _series_view(
    frame: pl.DataFrame,
    reference: pl.DataFrame,
    *,
    start: date,
    end: date,
    frequency: ObservationFrequency,
) -> DailySeriesView:
    days = tuple(frame["valuation_date"].to_list())
    if days != tuple(reference["valuation_date"].to_list()):
        raise ValueError(
            "Every daily strategy must retain the complete benchmark calendar, including gaps."
        )
    raw = frame["wealth"].to_numpy().astype(float)
    spy_raw = reference["wealth"].to_numpy().astype(float)
    metrics = close_window_metrics(raw, spy_raw, days, frequency=frequency)
    metrics.update(operation_metrics(frame.slice(1), (days[-1] - days[0]).days / 365.25))
    annual, cumulative = daily_year_views(frame, spy_raw, start=start, end=end, frequency=frequency)
    metrics.update(year_summary(annual))
    points, risk = loss_projection(raw, spy_raw, days, start=start, end=end)
    return {
        "points": points,
        "loss_risk": risk,
        "metrics": metrics,
        "annual": annual,
        "cumulative": cumulative,
        "coverage": {
            "observations": len(days) - 1,
            "missing_closes": int(np.count_nonzero(~np.isfinite(raw))),
            "estimated_closes": int(frame["estimated_close"].sum())
            if "estimated_close" in frame.columns
            else 0,
        },
    }


def daily_period_analysis(
    ledger: pl.DataFrame,
    *,
    start: date,
    end: date,
    benchmark_strategy: str,
    frequency: ObservationFrequency = "daily",
) -> DailyPeriodView:
    """Measure a declared observation grid, anchored at the preceding close.

    Closed-market boundaries resolve to observed sessions and are returned
    explicitly. Daily is the default; monthly is reserved for a separately
    captured sealed-return reference. No strategy is dropped to conceal a gap.
    """
    if frequency not in OBSERVATIONS_PER_YEAR:
        raise ValueError("Unknown observation frequency.")
    required = {"strategy", "valuation_date", "wealth"}
    if not required.issubset(ledger.columns) or ledger.schema["valuation_date"] != pl.Date:
        raise ValueError("Daily analysis requires strategy, native valuation_date and wealth.")
    if ledger.select("strategy", "valuation_date").is_duplicated().any():
        raise ValueError("Duplicate strategy/day in the daily ledger.")
    days = _window_days(ledger, start, end)
    available_days = sorted(ledger["valuation_date"].unique().to_list())
    bounded_start = max(start, available_days[0] + timedelta(days=1))
    selected = ledger.filter(pl.col("valuation_date").is_between(days[0], days[-1])).sort(
        "valuation_date"
    )
    reference = selected.filter(pl.col("strategy") == benchmark_strategy)
    spy = reference["wealth"].to_numpy().astype(float)
    if reference.height != len(days) or not np.isfinite(spy).all() or np.any(spy <= 0):
        raise ValueError("The benchmark lacks a required observed daily close.")
    bounded_end = _covered_end(reference, end, frequency)
    series = {
        str(key[0]): _series_view(
            frame, reference, start=bounded_start, end=bounded_end, frequency=frequency
        )
        for key, frame in selected.partition_by("strategy", as_dict=True).items()
    }
    return {
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "start_date": start.isoformat() if frequency == "monthly" else days[1].isoformat(),
        "end_date": days[-1].isoformat(),
        "anchor_date": days[0].isoformat(),
        "frequency": frequency,
        "periods_per_year": OBSERVATIONS_PER_YEAR[frequency],
        "series": series,
    }
