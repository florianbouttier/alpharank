"""A valid correlation must use the same return intervals and the named reference."""

from datetime import date

import polars as pl
import pytest

from alpharank.portfolio.daily import daily_correlations


def _prices(days: tuple[int, ...] = (6, 7, 8, 9)) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "strategy": ["A"] * 4 + ["SPY"] * 4,
            "valuation_date": [date(2025, 1, i) for i in [6, 7, 8, 9, *days]],
            "wealth": [1.0, 1.03, 1.01, 1.03, 1.0, 1.02, 1.01, 1.04],
        }
    )


@pytest.mark.parametrize("days", [(6, 7, 8, 10), (6, 7, 8, 8)])
def test_wrong_sessions_rejected_even_when_lengths_match(days: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="calendar"):
        daily_correlations(_prices(days), ("A",), benchmark_strategy="SPY")


def test_duplicate_calendar_for_both_sleeves_rejected() -> None:
    prices = _prices().with_columns(pl.lit(date(2025, 1, 6)).alias("valuation_date"))
    with pytest.raises(ValueError, match="calendar"):
        daily_correlations(prices, ("A",), benchmark_strategy="SPY")


def test_reference_may_already_be_present_in_any_position() -> None:
    result = daily_correlations(_prices().reverse(), ("SPY", "A"), benchmark_strategy="SPY")
    assert result["strategies"] == ["SPY", "A"]
    assert result["active_returns"] == [[None, None], [None, pytest.approx(1.0)]]
    other = daily_correlations(_prices(), ("A",), benchmark_strategy="SPY")
    assert other["active_returns"] == [[pytest.approx(1.0), None], [None, None]]


def test_raw_and_active_dependence_are_separate() -> None:
    import numpy as np

    from alpharank.portfolio.risk import return_correlations

    spy = np.array([0.04, -0.02, 0.06, -0.08])
    tilt = np.array([0.01, 0.0, -0.01, 0.0])
    returns = np.column_stack([spy + tilt, spy - tilt, spy])
    raw, active = return_correlations(returns, spy)
    assert raw[0, 1] > 0.9
    assert active[0, 1] == pytest.approx(-1)
    assert np.isnan(active[2]).all()
    with pytest.raises(ValueError, match="interval"):
        return_correlations(returns, spy[:-1])


def test_undefined_correlations_are_not_treated_as_diversification() -> None:
    import numpy as np

    from alpharank.portfolio.risk import correlation_matrix

    panel = np.array([[1.0, 4.0, 2.0], [1.0, 5.0, np.nan], [1.0, 6.0, 3.0]])
    result = correlation_matrix(panel)
    assert np.isnan(result[[0, 2]]).all()
    assert result[1, 1] == pytest.approx(1.0)
    assert np.isnan(correlation_matrix(panel[:1])).all()
