from __future__ import annotations

from pathlib import Path

import polars as pl
from _legacy_export_support import _write_minimal_legacy_reference

from alpharank.data.open_source.legacy_export import (
    _build_earnings_legacy_frame,
    _build_financial_legacy_frame,
)


def test_strict_sec_earnings_export_preserves_two_economic_periods_at_one_filing(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    _write_minimal_legacy_reference(reference, ticker="AAP.US", code="AAP", name="Advance Auto")
    earnings = pl.DataFrame(
        {
            "ticker": ["AAP.US", "AAP.US"],
            "period_end": ["2011-10-08", "2011-12-31"],
            "reportDate": ["2012-02-28", "2012-02-28"],
            "earningsDatetime": [None, None],
            "epsActual": [0.68, 1.03],
            "epsEstimate": [None, None],
            "surprisePercent": [None, None],
        },
        schema_overrides={"earningsDatetime": pl.String, "epsEstimate": pl.Float64, "surprisePercent": pl.Float64},
    )
    strict = _build_earnings_legacy_frame(earnings, reference, strict_sec_periods=True)
    result = strict.select("date", "reportDate", "epsActual")
    assert result.rows() == [
        ("2011-10-08", "2012-02-28", 0.68),
        ("2011-12-31", "2012-02-28", 1.03),
    ]


def test_strict_sec_income_keeps_economic_periods_and_filing_availability(tmp_path: Path) -> None:
    pl.DataFrame(
        schema={
            "ticker": pl.String,
            "date": pl.String,
            "filing_date": pl.String,
            "totalRevenue": pl.Float64,
            "netIncome": pl.Float64,
            "grossProfit": pl.Float64,
        }
    ).write_parquet(tmp_path / "US_Income_statement.parquet")
    facts = pl.DataFrame(
        [
            ("AAP.US", "2011-10-08", "2011-11-16", "revenue", 1_464_988_000.0, 2011, "Q3"),
            ("AAP.US", "2011-10-08", "2011-11-20", "net_income", 105_553_000.0, 2011, "Q3"),
            ("AAP.US", "2011-10-08", None, "gross_profit", 724_503_000.0, 2011, "Q3"),
            ("AAP.US", "2011-12-31", "2011-12-30", "gross_profit", 150.0, 2011, "Q4"),
            ("AAP.US", "2011-10-08", "2012-01-15", "operating_income", 150.0, 2011, "Q3"),
            ("MCK.US", "2009-06-30", "2009-07-28", "revenue", 26_657_000_000.0, 2010, "Q1"),
            ("AAP.US", "2011-12-31", "2012-02-28", "net_income", 66_439_000.0, 2011, "Q4"),
        ],
        schema=[
            "ticker",
            "date",
            "filing_date",
            "metric",
            "value",
            "selected_fiscal_year",
            "selected_fiscal_period",
        ],
        orient="row",
    ).with_columns(
        pl.lit("income_statement").alias("statement"),
        pl.lit("sec_companyfacts").alias("selected_source"),
    )

    def project(frame: pl.DataFrame) -> pl.DataFrame:
        return _build_financial_legacy_frame(
            statement="income_statement",
            consolidated_financials=frame,
            consolidated_lineage=None,
            general_reference=pl.DataFrame(),
            reference_data_dir=tmp_path,
            strict_sec_income_periods=True,
        )

    earlier = project(facts.head(-1))
    projected = project(facts)

    assert projected.filter(pl.col("filing_date") <= "2011-11-30").equals(earlier)
    assert projected.equals(project(facts.reverse()))
    assert projected.rows() == [
        ("AAP.US", "2011-10-08", "2011-11-20", 1_464_988_000.0, 105_553_000.0, None),
        ("AAP.US", "2011-12-31", "2012-02-28", None, 66_439_000.0, None),
        ("MCK.US", "2009-06-30", "2009-07-28", 26_657_000_000.0, None, None),
    ]
