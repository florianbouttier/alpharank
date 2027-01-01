from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import polars as pl

_PRICE_AGE_LIMIT = 7


def _invalid_member_dates(
    last_dates: dict[str, str | None], expected: date, limit: int
) -> dict[str, str | None]:
    return {
        ticker: day
        for ticker, day in sorted(last_dates.items())
        if day is None or not 0 <= (expected - date.fromisoformat(day)).days <= limit
    }


def diagnose_member_dates(run_dir: Path, reference: Path) -> dict[str, Any]:
    """Inspect one attempt's active dates and the supplied CSV without certifying a run."""
    contract = json.loads((run_dir / "source_refresh_contract.json").read_text(encoding="utf-8"))
    end = contract["source_semantics"]["yfinance_prices"]["window"]["end_date"]
    expected = date.fromisoformat(end)
    prices = pl.read_parquet(
        run_dir / "persistent_price_history_registry.parquet",
        columns=["ticker", "last_date", "current_active", "terminal_carry_forward"],
    )
    if prices["current_active"].null_count() or prices["terminal_carry_forward"].null_count():
        raise ValueError("Missing membership or terminal status in the selected price registry")
    active = prices.filter(pl.col("current_active") & ~pl.col("terminal_carry_forward"))
    if (
        active.is_empty()
        or active["ticker"].null_count()
        or active["ticker"].n_unique() != len(active)
    ):
        raise ValueError("Missing or duplicate active ticker in the selected price registry")
    dates = dict(active.select("ticker", pl.col("last_date").cast(pl.String)).iter_rows())
    members = pl.read_csv(reference, columns=["Date"], try_parse_dates=True)
    reference_month = _max_date(members, "Date")
    return {
        "scope": "diagnostic_only",
        "run_directory": str(run_dir.resolve()),
        "expected_through": end,
        "max_price_age_days": _PRICE_AGE_LIMIT,
        "active_count": len(dates),
        "invalid_members": _invalid_member_dates(dates, expected, _PRICE_AGE_LIMIT),
        "reference_file": str(reference.resolve()),
        "reference_month": reference_month,
        "expected_month": str(expected.replace(day=1)),
    }


def build_data_freshness_summary(
    *,
    prices: pl.DataFrame,
    benchmark_prices: pl.DataFrame,
    financials: pl.DataFrame,
    earnings_sec_calendar: pl.DataFrame,
    constituents: pl.DataFrame,
    terminal_tickers: Sequence[str] = (),
) -> dict[str, Any]:
    current_member_coverage = _current_member_price_coverage(
        prices,
        constituents,
        terminal_tickers=terminal_tickers,
    )
    return {
        "prices": {
            "max_market_date": _max_date(prices, "date"),
            **current_member_coverage,
        },
        "benchmark": {"max_market_date": _max_date(benchmark_prices, "date")},
        "financials": {
            "max_fiscal_period_end": _max_date(financials, "date"),
            "max_sec_filing_date": _max_date(financials, "filing_date"),
        },
        "earnings_sec_calendar": {
            "max_period_end": _max_date(earnings_sec_calendar, "period_end"),
            "max_sec_filing_date": _max_date(earnings_sec_calendar, "reportDate"),
        },
        "sp500_constituents": {
            "max_membership_month": _max_date(constituents, "Date"),
        },
    }


def validate_data_freshness(
    summary: dict[str, Any],
    *,
    expected_through: str | date,
    max_price_age_days: int = _PRICE_AGE_LIMIT,
    max_sec_filing_age_days: int = 45,
) -> None:
    expected = date.fromisoformat(str(expected_through))
    failures: list[str] = []

    for layer in ("prices", "benchmark"):
        observed = _parse_required_date(summary[layer]["max_market_date"], f"{layer}.max_market_date")
        age = (expected - observed).days
        if age < 0 or age > max_price_age_days:
            failures.append(f"{layer}.max_market_date={observed} age_days={age} limit={max_price_age_days}")

    missing_members = int(summary["prices"].get("current_member_missing_count", 0))
    if missing_members:
        failures.append(
            "prices.current_member_missing_count="
            f"{missing_members} examples={summary['prices'].get('current_member_missing_examples', [])}"
        )
    invalid = _invalid_member_dates(
        summary["prices"].get("current_member_last_dates", {}), expected, max_price_age_days
    )
    common = summary["prices"].get("current_member_latest_common_market_date")
    if common is None:
        failures.append("missing prices.current_member_latest_common_market_date")
    else:
        common_age = (expected - date.fromisoformat(str(common))).days
        if common_age < 0 or common_age > max_price_age_days:
            failures.append(
                "prices.current_member_latest_common_market_date="
                f"{common} age_days={common_age} limit={max_price_age_days}"
            )
    if invalid:
        examples = ", ".join(f"{key}={value}" for key, value in list(invalid.items())[:20])
        failures.append(f"prices.invalid_member_count={len(invalid)} examples=[{examples}]")

    filing_date = _parse_required_date(
        summary["financials"]["max_sec_filing_date"],
        "financials.max_sec_filing_date",
    )
    filing_age = (expected - filing_date).days
    if filing_age < 0 or filing_age > max_sec_filing_age_days:
        failures.append(
            "financials.max_sec_filing_date="
            f"{filing_date} age_days={filing_age} limit={max_sec_filing_age_days}"
        )

    membership_month = _parse_required_date(
        summary["sp500_constituents"]["max_membership_month"],
        "sp500_constituents.max_membership_month",
    )
    expected_month = expected.replace(day=1)
    if membership_month != expected_month:
        failures.append(
            f"sp500_constituents.max_membership_month={membership_month} expected={expected_month}"
        )

    if failures:
        raise RuntimeError("Data freshness gate failed before publication: " + "; ".join(failures))


def _max_date(frame: pl.DataFrame, column: str) -> str | None:
    if frame.is_empty() or column not in frame.columns:
        return None
    value = frame.select(
        pl.col(column).cast(pl.String).str.to_date(strict=False).max()
    ).item()
    return str(value) if value is not None else None


def _parse_required_date(value: object, field: str) -> date:
    if value is None:
        raise RuntimeError(f"Data freshness gate failed before publication: missing {field}")
    return date.fromisoformat(str(value))


def _current_member_price_coverage(
    prices: pl.DataFrame,
    constituents: pl.DataFrame,
    *,
    terminal_tickers: Sequence[str] = (),
) -> dict[str, Any]:
    if prices.is_empty() or constituents.is_empty() or not {"Date", "Ticker"}.issubset(constituents.columns):
        return {
            "current_member_count": 0,
            "current_member_refreshable_count": 0,
            "current_member_terminal_exclusion_count": 0,
            "current_member_terminal_exclusion_examples": [],
            "current_member_missing_count": 0,
            "current_member_missing_examples": [],
            "current_member_latest_common_market_date": None,
        }
    normalized_constituents = constituents.select(
        pl.col("Date").cast(pl.String).str.to_date(strict=False),
        (pl.col("Ticker").cast(pl.String).str.to_uppercase() + pl.lit(".US")).alias("ticker"),
    )
    latest_month = normalized_constituents.select(pl.col("Date").max()).item()
    all_members = (
        normalized_constituents.filter(pl.col("Date") == latest_month)
        .select("ticker")
        .unique()
    )
    normalized_terminal_tickers = sorted(
        {
            f"{str(ticker).upper().removesuffix('.US')}.US"
            for ticker in terminal_tickers
        }
    )
    terminal_members = all_members.filter(
        pl.col("ticker").is_in(normalized_terminal_tickers)
    )
    members = all_members.filter(
        ~pl.col("ticker").is_in(normalized_terminal_tickers)
    )
    coverage = (
        prices.select(
            pl.col("ticker").cast(pl.String).str.to_uppercase(),
            pl.col("date").cast(pl.String).str.to_date(strict=False),
            pl.col("adjusted_close").cast(pl.Float64, strict=False),
        )
        .filter(pl.col("adjusted_close").is_not_null())
        .group_by("ticker")
        .agg(pl.col("date").max().alias("max_date"))
    )
    joined = members.join(coverage, on="ticker", how="left").sort("ticker")
    missing = joined.filter(pl.col("max_date").is_null())
    latest_common = joined.select(pl.col("max_date").min()).item()
    return {
        "current_member_last_dates": dict(
            joined.select("ticker", pl.col("max_date").cast(pl.String)).iter_rows()
        ),
        "current_member_count": all_members.height,
        "current_member_refreshable_count": members.height,
        "current_member_terminal_exclusion_count": terminal_members.height,
        "current_member_terminal_exclusion_examples": (
            terminal_members.get_column("ticker").sort().head(20).to_list()
        ),
        "current_member_missing_count": missing.height,
        "current_member_missing_examples": missing.get_column("ticker").head(20).to_list(),
        "current_member_latest_common_market_date": (
            str(latest_common) if latest_common is not None else None
        ),
    }
