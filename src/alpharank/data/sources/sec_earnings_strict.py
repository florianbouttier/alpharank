"""Resolve SEC earnings on their original period and proven filing date."""

from __future__ import annotations

import polars as pl

from alpharank.data.sources.earnings import (
    earnings_to_long_frame,
    empty_earnings_actuals_frame,
    empty_earnings_calendar_frame,
    empty_earnings_consolidated_frame,
    empty_earnings_lineage_frame,
    resolve_earnings_calendar_duplicates,
)

_PERIOD = ["ticker", "period_end"]
_EVENT = [*_PERIOD, "reportDate"]
_QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
_REPORTED_SOURCES = ["sec_companyfacts", "sec_filing"]
_EVIDENCE = (
    "sec_calendar_earnings_datetime",
    "sec_actual_filing_date",
    "sec_actual_accession_number",
    "sec_actual_source_label",
    "sec_eps_income_filing_date",
    "sec_eps_shares_filing_date",
    "sec_eps_evidence_status",
)


def build_strict_sec_earnings(
    calendar: pl.DataFrame, actuals: pl.DataFrame, financials: pl.DataFrame | None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    if calendar.is_empty():
        calendar = empty_earnings_calendar_frame()
    actuals = (
        empty_earnings_actuals_frame()
        if actuals.is_empty()
        else actuals.filter(pl.col("source").is_in(_REPORTED_SOURCES))
    )
    if financials is not None and not financials.is_empty():
        actuals = pl.concat([actuals, _derive_eps(financials)], how="diagonal_relaxed")
    selected = _first_proven_actuals(actuals)
    calendar = _resolve_calendar(calendar)
    rows = _join_calendar_and_actuals(calendar, selected)
    consolidated = rows.select(empty_earnings_consolidated_frame().columns)
    lineage = rows.select(*empty_earnings_lineage_frame().columns, *_EVIDENCE)
    long_frame = earnings_to_long_frame(consolidated)
    return consolidated, lineage, long_frame


def _date(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).str.to_date("%Y-%m-%d", strict=False).cast(pl.String)


def _first_proven_actuals(actuals: pl.DataFrame) -> pl.DataFrame:
    optional_fields = (
        "accession_number",
        "sec_eps_income_filing_date",
        "sec_eps_shares_filing_date",
    )
    actuals = actuals.with_columns(
        pl.lit(None, dtype=pl.String).alias(name)
        for name in optional_fields
        if name not in actuals.columns
    )
    is_derived = pl.col("actual_source") == "sec_derived_eps"
    candidates = (
        actuals.select(
            "ticker",
            _date("period_end"),
            _date("reportDate"),
            pl.col("epsActual").cast(pl.Float64, strict=False),
            pl.col("source").alias("actual_source"),
            pl.col("source_label").alias("sec_actual_source_label"),
            pl.col("accession_number")
            .cast(pl.String)
            .str.strip_chars()
            .replace("", None)
            .alias("sec_actual_accession_number"),
            *(_date(name) for name in optional_fields[1:]),
            pl.col("form").alias("_actual_form"),
            pl.col("fiscal_period").alias("_actual_fiscal_period"),
            pl.col("fiscal_year").alias("_actual_fiscal_year"),
        )
        .filter(
            pl.col("ticker").is_not_null()
            & pl.col("epsActual").is_finite()
            & (pl.col("reportDate") >= pl.col("period_end"))
            & pl.col("_actual_fiscal_period").is_in(_QUARTERS)
            & pl.col("actual_source").is_in(["sec_companyfacts", "sec_filing", "sec_derived_eps"])
        )
        .with_columns(
            pl.col("actual_source")
            .replace_strict({"sec_companyfacts": 0, "sec_filing": 1, "sec_derived_eps": 2})
            .alias("_source_priority")
        )
    )
    return (
        candidates.filter(is_derived == is_derived.min().over(_EVENT))
        .filter(pl.col("epsActual").n_unique().over(_EVENT) == 1)
        .filter(pl.col("_source_priority") == pl.col("_source_priority").min().over(_EVENT))
        .with_columns(
            pl.when(pl.col("sec_actual_accession_number").n_unique().over(_EVENT) == 1)
            .then(pl.col("sec_actual_accession_number"))
            .alias("sec_actual_accession_number")
        )
        .sort(
            [
                *_EVENT,
                "sec_actual_source_label",
                "sec_eps_income_filing_date",
                "sec_eps_shares_filing_date",
            ]
        )
        .unique(subset=_PERIOD, keep="first", maintain_order=True)
        .with_columns(pl.col("reportDate").alias("sec_actual_filing_date"))
        .drop("_source_priority")
    )


def _resolve_calendar(calendar: pl.DataFrame) -> pl.DataFrame:
    calendar = (
        calendar.filter(pl.col("source") == "sec_submissions")
        .select(
            "ticker",
            _date("period_end"),
            _date("reportDate"),
            "earningsDatetime",
            pl.col("accession_number").cast(pl.String).str.strip_chars().replace("", None),
            "form",
            "fiscal_period",
            "fiscal_year",
        )
        .filter(pl.col("reportDate") >= pl.col("period_end"))
    )
    result, _ = resolve_earnings_calendar_duplicates(calendar)
    audit_fields = {
        "calendar_duplicate_count": pl.UInt32,
        "calendar_candidate_accessions": pl.List(pl.String),
        "calendar_resolution_rule": pl.String,
    }
    return (
        result.with_columns(
            pl.lit(None, dtype=dtype).alias(name)
            for name, dtype in audit_fields.items()
            if name not in result.columns
        )
        .rename({"earningsDatetime": "sec_calendar_earnings_datetime"})
        .with_columns(
            pl.lit("sec_submissions").alias("calendar_source"),
            pl.col("reportDate").alias("sec_reportDate"),
        )
    )


def _join_calendar_and_actuals(calendar: pl.DataFrame, actuals: pl.DataFrame) -> pl.DataFrame:
    by_event = calendar.join(actuals, on=_EVENT, how="left", validate="1:1")
    actual_only = actuals.join(calendar.select(_EVENT), on=_EVENT, how="anti")
    rows = pl.concat([by_event, actual_only], how="diagonal_relaxed")
    anchored = pl.col("calendar_source").is_not_null()
    has_actual = pl.col("actual_source").is_not_null()
    payload = rows.with_columns(
        pl.coalesce("form", "_actual_form").alias("form"),
        pl.coalesce("fiscal_period", "_actual_fiscal_period").alias("fiscal_period"),
        pl.coalesce("fiscal_year", "_actual_fiscal_year").alias("fiscal_year"),
        pl.when(
            ~has_actual
            | (
                pl.col("sec_actual_accession_number").is_not_null()
                & (pl.col("sec_actual_accession_number") == pl.col("accession_number"))
            )
        )
        .then(pl.col("sec_calendar_earnings_datetime"))
        .alias("earningsDatetime"),
        pl.when(anchored)
        .then(pl.concat_str("calendar_source", "actual_source", separator="+", ignore_nulls=True))
        .otherwise(pl.concat_str("actual_source", pl.lit("_only")))
        .alias("selected_source"),
        pl.concat_str("calendar_source", "actual_source", separator=" | ", ignore_nulls=True).alias(
            "candidate_sources"
        ),
        pl.concat_str(
            "calendar_source", "sec_actual_source_label", separator=" | ", ignore_nulls=True
        ).alias("source_label"),
        pl.when(~anchored)
        .then(pl.lit("actual_at_own_filing"))
        .when(has_actual)
        .then(pl.lit("actual_same_period_and_filing_day"))
        .otherwise(pl.lit("calendar_eps_unavailable"))
        .alias("sec_eps_evidence_status"),
        pl.col("epsActual").alias("sec_epsActual"),
        pl.col("epsActual").alias("selected_epsActual"),
    )
    output_schema = (
        empty_earnings_consolidated_frame().schema | empty_earnings_lineage_frame().schema
    )
    return payload.with_columns(
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in output_schema.items()
        if name not in payload.columns
    ).sort(_EVENT)


def _derive_eps(financials: pl.DataFrame) -> pl.DataFrame:
    facts = financials.select(
        "ticker",
        "metric",
        "value",
        _date("date").alias("period_end"),
        _date("filing_date").alias("component_filing_date"),
        "selected_fiscal_year",
        "selected_fiscal_period",
        "selected_source",
        "selected_form",
    ).filter(
        pl.col("selected_fiscal_period").is_in(_QUARTERS)
        & pl.col("selected_fiscal_year").is_not_null()
        & pl.col("selected_source").is_in(_REPORTED_SOURCES)
        & pl.col("value").is_finite()
        & (pl.col("component_filing_date") >= pl.col("period_end"))
    )
    income = facts.filter(pl.col("metric") == "net_income").select(
        *_PERIOD,
        pl.col("value").alias("net_income"),
        pl.col("selected_source").alias("income_source"),
        pl.col("component_filing_date").alias("sec_eps_income_filing_date"),
        pl.col("selected_form").alias("form"),
        pl.col("selected_fiscal_year").alias("fiscal_year"),
        pl.col("selected_fiscal_period").alias("fiscal_period"),
    )
    shares = facts.filter(
        pl.col("metric").is_in(["outstanding_shares", "weighted_average_diluted_shares"])
        & (pl.col("value") > 0.0)
    ).select(
        *_PERIOD,
        "metric",
        pl.col("value").alias("shares"),
        pl.col("selected_fiscal_year").alias("fiscal_year"),
        pl.col("selected_fiscal_period").alias("fiscal_period"),
        pl.col("selected_source").alias("shares_source"),
        pl.col("component_filing_date").alias("sec_eps_shares_filing_date"),
    )
    return (
        income.join(shares, on=[*_PERIOD, "fiscal_year", "fiscal_period"], how="inner")
        .with_columns(
            (pl.col("net_income") / pl.col("shares")).alias("epsActual"),
            pl.max_horizontal("sec_eps_income_filing_date", "sec_eps_shares_filing_date").alias(
                "reportDate"
            ),
            (pl.col("metric") != "outstanding_shares").alias("_base_priority"),
        )
        .filter(pl.col("epsActual").is_finite() & (pl.col("epsActual").abs() <= 1_000.0))
        .filter(pl.col("_base_priority") == pl.col("_base_priority").min().over(_EVENT))
        .select(
            *_EVENT,
            "epsActual",
            pl.lit("sec_derived_eps").alias("source"),
            pl.concat_str(
                pl.lit("derived_from_net_income_and_shares"),
                "income_source",
                "metric",
                "shares_source",
                separator=" | ",
            ).alias("source_label"),
            "form",
            "fiscal_period",
            "fiscal_year",
            "sec_eps_income_filing_date",
            "sec_eps_shares_filing_date",
        )
    )
