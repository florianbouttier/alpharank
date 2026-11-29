from __future__ import annotations

import polars as pl

from alpharank.data.sources.earnings import (
    build_sec_companyfacts_earnings_actuals,
    empty_earnings_actuals_frame,
)
from alpharank.data.sources.sec_only import build_sec_only_earnings


def _calendar(period_end: str, filed: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": ["APTV.US"],
            "period_end": [period_end],
            "reportDate": [filed],
            "earningsDatetime": [f"{filed} 13:49:19"],
            "accession_number": ["0001521332-17-000013"],
            "form": ["10-K"],
            "fiscal_period": ["Q4"],
            "fiscal_year": [2016],
            "source": ["sec_submissions"],
            "source_label": ["reportDate"],
        }
    )


def _actuals(periods: list[str], dates: list[str], values: list[float]) -> pl.DataFrame:
    n = len(periods)
    return pl.DataFrame(
        {
            "ticker": ["APTV.US"] * n,
            "period_end": periods,
            "reportDate": dates,
            "epsActual": values,
            "source": ["sec_companyfacts"] * n,
            "source_label": ["EarningsPerShareDiluted"] * n,
            "form": ["10-K"] * n,
            "fiscal_period": ["Q4"] * n,
            "fiscal_year": [2016] * n,
        }
    )


def test_strict_sec_earnings_keep_original_period_and_availability() -> None:
    calendar = _calendar("2016-12-31", "2017-02-06")
    actuals = _actuals(["2015-12-31", "2016-12-31"], ["2017-02-06", "2018-02-05"], [0.68, 1.03])
    consolidated, lineage, long_frame = build_sec_only_earnings(
        sec_calendar=calendar, sec_actuals=actuals, strict_evidence=True
    )
    assert consolidated.select("period_end", "reportDate", "epsActual").rows() == [
        ("2015-12-31", "2017-02-06", 0.68),
        ("2016-12-31", "2017-02-06", None),
        ("2016-12-31", "2018-02-05", 1.03),
    ]
    assert lineage.select("sec_actual_filing_date", "sec_eps_evidence_status").rows() == [
        ("2017-02-06", "actual_at_own_filing"),
        (None, "calendar_eps_unavailable"),
        ("2018-02-05", "actual_at_own_filing"),
    ]
    assert long_frame.select("date", "filing_date", "value").rows() == [
        ("2015-12-31", "2017-02-06", 0.68),
        ("2016-12-31", "2018-02-05", 1.03),
    ]


def test_strict_sec_earnings_use_first_evidence_and_require_matching_accession_for_hour() -> None:
    calendar = _calendar("2016-12-31", "2017-02-06")
    actuals = _actuals(["2016-12-31"] * 2, ["2017-02-06", "2018-02-05"], [1.03, 2.0])
    for accession, expected_time in (
        (None, None),
        ("other", None),
        ("0001521332-17-000013", "2017-02-06 13:49:19"),
    ):
        facts = actuals.with_columns(pl.lit(accession, dtype=pl.String).alias("accession_number"))
        consolidated, lineage, _ = build_sec_only_earnings(
            sec_calendar=calendar, sec_actuals=facts, strict_evidence=True
        )
        assert consolidated.select("reportDate", "epsActual", "earningsDatetime").rows() == [
            ("2017-02-06", 1.03, expected_time)
        ]
        assert lineage.select("sec_actual_accession_number", "sec_calendar_earnings_datetime").row(
            0
        ) == (accession, "2017-02-06 13:49:19")


def test_strict_sec_derived_eps_require_matching_period_and_latest_input_date() -> None:
    calendar = _calendar("2016-12-31", "2017-02-06")
    financials = pl.DataFrame(
        {
            "ticker": ["APTV.US"] * 3,
            "metric": ["net_income", "outstanding_shares", "weighted_average_diluted_shares"],
            "date": ["2016-12-31", "2015-12-31", "2016-12-31"],
            "filing_date": ["2017-02-06", "2017-02-06", "2017-03-01"],
            "value": [200.0, 80.0, 100.0],
            "selected_source": ["sec_companyfacts"] * 3,
            "selected_fiscal_year": [2016] * 3,
            "selected_fiscal_period": ["Q4"] * 3,
            "selected_form": ["10-K"] * 3,
        }
    )
    consolidated, lineage, _ = build_sec_only_earnings(
        sec_calendar=calendar,
        sec_actuals=empty_earnings_actuals_frame(),
        sec_financials=financials,
        strict_evidence=True,
    )
    assert consolidated.select("reportDate", "epsActual", "actual_source").rows() == [
        ("2017-02-06", None, None),
        ("2017-03-01", 2.0, "sec_derived_eps"),
    ]
    assert lineage.filter(pl.col("actual_source") == "sec_derived_eps").select(
        "sec_actual_filing_date",
        "sec_eps_income_filing_date",
        "sec_eps_shares_filing_date",
    ).row(0) == ("2017-03-01", "2017-02-06", "2017-03-01")

    late_reported = _actuals(["2016-12-31"], ["2018-02-05"], [1.03])
    with_future, _, _ = build_sec_only_earnings(
        sec_calendar=calendar,
        sec_actuals=late_reported,
        sec_financials=financials,
        strict_evidence=True,
    )
    assert with_future.equals(consolidated)


def test_strict_sec_earnings_decline_conflicting_and_pre_period_values() -> None:
    calendar = _calendar("2016-12-31", "2017-02-06")
    actuals = _actuals(
        ["2016-12-31"] * 4,
        ["2016-12-01", "2017-02-06", "2017-02-06", "2018-02-05"],
        [3.0, 4.0, 5.0, 1.03],
    ).with_columns(
        pl.when(pl.col("epsActual") == 5.0)
        .then(pl.lit("sec_filing"))
        .otherwise(pl.col("source"))
        .alias("source")
    )
    for facts in (actuals, actuals.reverse()):
        consolidated, _, _ = build_sec_only_earnings(
            sec_calendar=calendar,
            sec_actuals=facts,
            strict_evidence=True,
        )
        assert consolidated.select("reportDate", "epsActual").rows() == [
            ("2017-02-06", None),
            ("2018-02-05", 1.03),
        ]


def test_strict_sec_earnings_reject_unproven_sources_and_derived_dates() -> None:
    calendar = _calendar("2016-12-31", "2017-02-06").with_columns(pl.lit("yahoo").alias("source"))
    facts = _actuals(["2015-12-31", "2016-12-31"], ["2017-02-06", "2017-03-01"], [1.03, 2.0])
    facts = facts.with_columns(pl.Series("source", ["sec_companyfacts", "sec_derived_eps"]))
    consolidated, lineage, _ = build_sec_only_earnings(
        sec_calendar=calendar,
        sec_actuals=facts,
        strict_evidence=True,
    )
    assert consolidated.select("reportDate", "epsActual").rows() == [("2017-02-06", 1.03)]
    assert lineage["sec_eps_evidence_status"].to_list() == ["actual_at_own_filing"]


def test_companyfacts_earnings_recovers_unframed_annual_quarter_only_with_filing_proof() -> None:
    accession = "0001521332-17-000013"
    current = {
        "start": "2016-10-01",
        "end": "2016-12-31",
        "val": 1.03,
        "filed": "2017-02-06",
        "accn": accession,
        "fp": "FY",
        "fy": 2016,
        "form": "10-K",
    }
    comparative = {**current, "start": "2015-10-01", "end": "2015-12-31", "val": 0.68}
    annual = {**current, "start": "2016-01-01", "val": 3.14}
    later = {**current, "filed": "2018-02-05", "frame": "CY2016Q4", "accn": "0001521332-18-000006"}
    payload = {"facts": {"us-gaap": {"EarningsPerShareDiluted": {
        "units": {"USD/shares": [current, comparative, annual, later]},
    }}}}
    calendar = pl.DataFrame({
        "ticker": ["APTV.US"],
        "accession_number": [accession],
        "form": ["10-K"],
        "period_end": ["2016-12-31"],
        "reportDate": ["2017-02-06"],
        "source": ["sec_submissions"],
    })

    exact = build_sec_companyfacts_earnings_actuals(
        ticker="APTV", facts_payload=payload, filing_calendar=calendar
    )
    assert exact.select("period_end", "reportDate", "epsActual", "accession_number", "fiscal_period").rows() == [
        ("2016-12-31", "2017-02-06", 1.03, accession, "Q4")
    ]

    wrong_day = calendar.with_columns(pl.lit("2017-02-07").alias("reportDate"))
    ambiguous = pl.concat([calendar, calendar.with_columns(pl.lit("2015-12-31").alias("period_end"))])
    for unproven in (None, wrong_day, ambiguous):
        actuals = build_sec_companyfacts_earnings_actuals(
            ticker="APTV", facts_payload=payload, filing_calendar=unproven
        )
        assert actuals.select("period_end", "reportDate", "epsActual").rows() == [
            ("2016-12-31", "2018-02-05", 1.03)
        ]
