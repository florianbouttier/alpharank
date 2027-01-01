"""Calendar extrema and drawdown episodes on strict, matched valuation grids."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from alpharank.portfolio.daily import daily_period_analysis
from alpharank.portfolio.daily.contracts import DailySeriesView


def _series(
    days: list[str], wealth: list[float | None], spy: list[float], *, start: str, end: str
) -> DailySeriesView:
    ledger = pl.DataFrame(
        {
            "strategy": ["Alpha"] * len(days) + ["SPY"] * len(days),
            "valuation_date": [date.fromisoformat(day) for day in days] * 2,
            "wealth": wealth + spy,
        }
    )
    view = daily_period_analysis(
        ledger,
        start=date.fromisoformat(start),
        end=date.fromisoformat(end),
        benchmark_strategy="SPY",
    )
    return view["series"]["Alpha"]


def test_worst_month_and_worst_excess_use_distinct_aligned_returns() -> None:
    row = _series(
        ["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28"],
        [100.0, 90.0, 91.8, 92.0],
        [100.0, 80.0, 87.2, 88.0],
        start="2024-01-01",
        end="2024-03-28",
    )
    risk = row["loss_risk"]
    assert risk["complete_months"] == 2
    assert risk["worst_month"] == {
        "start_date": "2024-01-01",
        "end_date": "2024-01-31",
        "return": pytest.approx(-0.1),
        "benchmark_return": pytest.approx(-0.2),
        "excess_return": pytest.approx(0.1),
    }
    assert risk["worst_month_excess"] == {
        "start_date": "2024-02-01",
        "end_date": "2024-02-29",
        "return": pytest.approx(0.02),
        "benchmark_return": pytest.approx(0.09),
        "excess_return": pytest.approx(-0.07),
    }
    assert risk["down_months"] == {
        "count": 1,
        "mean_return": pytest.approx(-0.1),
        "mean_benchmark_return": pytest.approx(-0.2),
        "mean_excess_return": pytest.approx(0.1),
    }
    assert risk["max_drawdown_gap"] == pytest.approx(0.1)
    assert risk["max_relative_drawdown"] == pytest.approx(0.92 / 0.88 / (0.9 / 0.8) - 1)
    assert row["points"][2]["relative_drawdown"] == pytest.approx(1.02 / 1.09 - 1)


def test_initial_capital_recovery_plateau_and_longest_open_drawdown_are_distinct() -> None:
    row = _series(
        ["2025-01-31", "2025-02-03", "2025-02-04", "2025-02-05", "2025-02-06", "2025-02-20"],
        [2.0, 1.0, 2.0, 2.0, 1.8, 1.9],
        [1.0, 1.0, 1.0, 0.5, 0.5, 0.5],
        start="2025-02-01",
        end="2025-02-20",
    )
    risk = row["loss_risk"]
    assert risk["drawdown"] == {
        "depth": pytest.approx(-0.5),
        "peak_date": "2025-01-31",
        "trough_date": "2025-02-03",
        "recovery_date": "2025-02-04",
        "duration_days": 4,
        "recovery_days": 1,
    }
    assert risk["longest_drawdown"] == {
        "depth": pytest.approx(-0.1),
        "peak_date": "2025-02-05",
        "trough_date": "2025-02-06",
        "recovery_date": None,
        "duration_days": 15,
        "recovery_days": None,
    }
    assert risk["relative_drawdown"] == risk["drawdown"]
    assert risk["longest_relative_drawdown"] == risk["longest_drawdown"]
    assert risk["worst_month"] is None
    assert risk["complete_months"] == 0


def test_interior_missing_close_invalidates_path_but_not_matched_month_endpoints() -> None:
    row = _series(
        ["2024-01-31", "2024-02-05", "2024-02-06", "2024-02-29"],
        [1.0, 0.8, None, 1.1],
        [1.0, 1.2, 1.1, 1.1],
        start="2024-02-01",
        end="2024-02-29",
    )
    risk = row["loss_risk"]
    assert row["points"][1]["relative_drawdown"] == pytest.approx(0.8 / 1.2 - 1)
    assert row["points"][-1]["relative_wealth"] == pytest.approx(1.0)
    assert row["points"][-1]["relative_drawdown"] is None
    assert risk["drawdown"] is risk["relative_drawdown"] is None
    assert risk["max_relative_drawdown"] is risk["max_drawdown_gap"] is None
    assert risk["worst_month"]["return"] == pytest.approx(0.1)
    assert risk["down_months"]["count"] == 0
    assert risk["down_months"]["mean_return"] is None


def test_month_end_gap_invalidates_both_adjacent_months_and_calendar_minima() -> None:
    row = _series(
        ["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28", "2024-04-30"],
        [1.0, 0.9, None, 1.1, 1.2],
        [1.0, 0.95, 1.0, 1.1, 1.2],
        start="2024-01-12",
        end="2024-04-30",
    )
    risk = row["loss_risk"]
    assert (risk["complete_months"], risk["unavailable_months"]) == (3, 2)
    assert risk["worst_month"] is risk["worst_month_excess"] is None
    assert risk["down_months"]["count"] is None
    assert risk["worst_12m"] is risk["worst_year"] is None


def test_matched_rolling_year_and_calendar_years_are_not_interchangeable() -> None:
    dates = pl.date_range(date(2022, 12, 1), date(2024, 12, 1), "1mo", eager=True)
    days = dates.dt.month_end().dt.to_string().to_list()
    row = _series(
        days,
        [1.0, 2.0] + [0.9] * 11 + [0.8] + [0.95] * 11,
        [1.0] * 12 + [0.7] * 12 + [1.0],
        start="2023-01-01",
        end="2024-12-31",
    )
    risk = row["loss_risk"]
    assert risk["worst_year"]["start_date"] == "2023-01-01"
    assert risk["worst_year_excess"]["start_date"] == "2024-01-01"
    assert risk["worst_year_excess"]["excess_return"] == pytest.approx(0.95 / 0.9 - 1 / 0.7)
    assert risk["worst_12m"]["start_date"] == "2023-02-01"
    assert risk["worst_12m"]["end_date"] == "2024-01-31"
    assert risk["worst_12m"]["return"] == pytest.approx(-0.6)
    assert risk["worst_12m_excess"]["start_date"] == "2024-01-01"
    assert risk["complete_12m"] == 13
    assert risk["unavailable_12m"] == 0


def test_no_loss_has_no_artificial_episode_and_active_ties_keep_first_month() -> None:
    wealth = [1.0, 1.1, 1.3, 1.4]
    row = _series(
        ["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-28"],
        wealth,
        wealth,
        start="2024-01-01",
        end="2024-03-28",
    )
    risk = row["loss_risk"]
    assert risk["max_relative_drawdown"] == pytest.approx(0.0)
    assert risk["drawdown"] is risk["relative_drawdown"] is None
    assert risk["longest_drawdown"] is risk["longest_relative_drawdown"] is None
    assert risk["worst_month_excess"]["start_date"] == "2024-01-01"
    assert risk["down_months"]["count"] == 0


def test_unsealed_midmonth_data_cannot_supply_a_future_month_end() -> None:
    row = _series(
        ["2024-01-31", "2024-02-02", "2024-02-15"],
        [1.0, 0.8, 1.1],
        [1.0, 1.03, 1.01],
        start="2024-02-01",
        end="2024-02-29",
    )
    assert row["loss_risk"]["complete_months"] == 0
    assert row["loss_risk"]["worst_month"] is None
    assert row["loss_risk"]["down_months"]["count"] is None


@pytest.mark.parametrize(
    ("last_close", "factor", "expected"),
    [
        (date(2023, 12, 15), 1.0, 0),  # A flat return is no proof of a close.
        (date(2023, 12, 28), 1.0, 0),  # The following Friday might be missing.
        (date(2023, 12, 29), 1.1, 0),  # Weekend, but the SPY factor disagrees.
        (date(2023, 12, 29), 1.0, 1),
    ],
)
def test_daily_terminal_stamp_requires_a_complete_benchmark_month(
    last_close: date, factor: float, expected: int
) -> None:
    days = [date(2022, 12, 30), date(2023, 1, 31), date(2023, 11, 30), last_close]
    ledger = pl.DataFrame(
        {
            "strategy": ["SPY"] * len(days),
            "valuation_date": days,
            "wealth": [1.0, 1.1, 1.2, 1.2],
            "holding_month": [day.replace(day=1) for day in days],
            "month_factor": [1.0, 1.1, 1.2 / 1.1, factor],
            "sealed_monthly_return": [0.0, 0.1, 1.2 / 1.1 - 1, 0.0],
        }
    )
    view = daily_period_analysis(
        ledger, start=date(2023, 1, 1), end=date(2023, 12, 31), benchmark_strategy="SPY"
    )
    row = view["series"]["SPY"]
    assert view["end_date"] == last_close.isoformat()
    assert row["metrics"]["complete_years"] == expected
    assert row["loss_risk"]["complete_months"] == 11 + expected
    assert row["loss_risk"]["complete_12m"] == expected
    assert (row["loss_risk"]["worst_year"] is not None) == bool(expected)
