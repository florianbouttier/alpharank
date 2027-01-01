from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from alpharank.data.quality import freshness
from alpharank.data.quality.freshness import (
    build_data_freshness_summary,
    validate_data_freshness,
)


def _summary() -> dict[str, object]:
    return build_data_freshness_summary(
        prices=pl.DataFrame(
            {
                "ticker": ["AAPL.US"],
                "date": ["2026-08-12"],
                "adjusted_close": [220.0],
            }
        ),
        benchmark_prices=pl.DataFrame({"date": ["2026-08-12"]}),
        financials=pl.DataFrame(
            {
                "date": ["2026-06-30"],
                "filing_date": ["2026-08-07"],
            }
        ),
        earnings_sec_calendar=pl.DataFrame(
            {
                "period_end": ["2026-06-30"],
                "reportDate": ["2026-08-07"],
            }
        ),
        constituents=pl.DataFrame({"Date": ["2026-08-01"], "Ticker": ["AAPL"]}),
    )


def test_freshness_summary_separates_period_end_from_filing_date() -> None:
    summary = _summary()

    assert summary["financials"]["max_fiscal_period_end"] == "2026-06-30"
    assert summary["financials"]["max_sec_filing_date"] == "2026-08-07"
    validate_data_freshness(summary, expected_through="2026-08-13")


def test_freshness_gate_rejects_stale_sec_and_membership_layers() -> None:
    summary = _summary()
    summary["financials"]["max_sec_filing_date"] = "2026-06-05"
    summary["sp500_constituents"]["max_membership_month"] = "2026-07-01"

    with pytest.raises(RuntimeError, match="financials.max_sec_filing_date") as error:
        validate_data_freshness(summary, expected_through="2026-08-13")

    assert "sp500_constituents.max_membership_month" in str(error.value)


def test_stale_members_show_distinct_last_dates_and_exclude_reviewed_terminals() -> None:
    summary = _summary()
    summary["prices"] = {
        "max_market_date": "2026-08-12",
        **freshness._current_member_price_coverage(
            pl.DataFrame(
                {
                    "ticker": ["A.US", "B.US", "C.US", "D.US", "E.US"],
                    "date": ["2026-08-04", "2026-08-06", "2026-08-05", "2026-07-01", "2026-08-12"],
                    "adjusted_close": [1.0] * 5,
                }
            ),
            pl.DataFrame({"Date": ["2026-08-01"] * 5, "Ticker": list("ABCDE")}),
            terminal_tickers=("D",),
        ),
    }
    with pytest.raises(RuntimeError, match="A.US=2026-08-04.*C.US=2026-08-05") as error:
        validate_data_freshness(summary, expected_through="2026-08-13")
    assert "B.US" not in str(error.value)
    assert "D.US" not in str(error.value)


def test_diagnose_attempt_uses_recorded_cutoff_without_rewriting_inputs(tmp_path: Path) -> None:
    registry = tmp_path / "persistent_price_history_registry.parquet"
    pl.DataFrame(
        {
            "ticker": ["A.US", "B.US", "C.US", "D.US"],
            "current_active": [True, True, False, True],
            "terminal_carry_forward": [False, False, False, True],
            "last_date": ["2026-08-05", "2026-08-06", "2026-07-01", "2026-08-03"],
        }
    ).write_parquet(registry)
    contract = {"source_semantics": {"yfinance_prices": {"window": {"end_date": "2026-08-13"}}}}
    (tmp_path / "source_refresh_contract.json").write_text(json.dumps(contract))
    reference = tmp_path / "SP500_Constituents.csv"
    reference.write_text("Date,Ticker\n2026-07-01,A\n")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    result = freshness.diagnose_member_dates(tmp_path, reference)
    assert result["invalid_members"] == {"A.US": "2026-08-05"}
    assert result["reference_month"] == "2026-07-01"
    assert result["expected_month"] == "2026-08-01"
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_confirmed_terminal_member_does_not_stale_the_refreshable_universe() -> None:
    inputs = {
        "prices": pl.DataFrame(
            {
                "ticker": ["AAPL.US", "EA.US"],
                "date": ["2026-08-19", "2026-08-10"],
                "adjusted_close": [230.0, 210.0],
            }
        ),
        "benchmark_prices": pl.DataFrame({"date": ["2026-08-19"]}),
        "financials": pl.DataFrame(
            {"date": ["2026-06-30"], "filing_date": ["2026-08-19"]}
        ),
        "earnings_sec_calendar": pl.DataFrame(
            {"period_end": ["2026-06-30"], "reportDate": ["2026-08-19"]}
        ),
        "constituents": pl.DataFrame(
            {
                "Date": ["2026-08-01", "2026-08-01"],
                "Ticker": ["AAPL", "EA"],
            }
        ),
    }

    stale = build_data_freshness_summary(**inputs)
    with pytest.raises(
        RuntimeError,
        match="current_member_latest_common_market_date=2026-08-10",
    ):
        validate_data_freshness(stale, expected_through="2026-08-20")

    reviewed = build_data_freshness_summary(
        **inputs,
        terminal_tickers=("EA.US",),
    )

    assert reviewed["prices"]["current_member_count"] == 2
    assert reviewed["prices"]["current_member_refreshable_count"] == 1
    assert reviewed["prices"]["current_member_terminal_exclusion_count"] == 1
    assert reviewed["prices"]["current_member_terminal_exclusion_examples"] == [
        "EA.US"
    ]
    assert (
        reviewed["prices"]["current_member_latest_common_market_date"]
        == "2026-08-19"
    )
    validate_data_freshness(reviewed, expected_through="2026-08-20")
