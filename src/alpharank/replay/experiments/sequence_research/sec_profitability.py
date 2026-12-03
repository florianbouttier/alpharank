"""Select annual SEC gross profitability as it was known at each decision."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
from polars.datatypes.classes import DataType, DataTypeClass

from alpharank.data.contracts.feature_availability import materialize_feature_availability

KEY = ["decision_month", "ticker"]
FRESHNESS_DAYS = 550
NEW_YORK = ZoneInfo("America/New_York")
_FILING_POLICY_FIELDS = {
    "policy_id": "sec-filing-availability-v1",
    "timezone": "America/New_York",
    "date_only_assumption": "23:59:59",
    "operational_delay_hours": 24,
    "require_filing_version_id": True,
}
_AUDIT_SCHEMA: dict[str, DataTypeClass | DataType] = {
    "gross_profitability": pl.Float64,
    "gross_profit_usd": pl.Float64,
    "total_assets_usd": pl.Float64,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "gross_profit_accession": pl.String,
    "assets_accession": pl.String,
    "gross_profit_filing_date": pl.Date,
    "assets_filing_date": pl.Date,
    "gross_profit_known_at": pl.Datetime(time_zone="UTC"),
    "assets_known_at": pl.Datetime(time_zone="UTC"),
    "known_at": pl.Datetime(time_zone="UTC"),
    "available_at": pl.Datetime(time_zone="UTC"),
    "gross_profit_availability_basis": pl.String,
    "assets_availability_basis": pl.String,
    "period_age_days": pl.Int64,
    "status": pl.String,
}
_FACT_SCHEMA = {
    "cik": pl.String,
    "tag": pl.String,
    "taxonomy": pl.String,
    "unit": pl.String,
    "value": pl.Float64,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "accession": pl.String,
    "form": pl.String,
    "filing_date": pl.Date,
    "accepted_at": pl.Datetime(time_zone="UTC"),
    "is_consolidated": pl.Boolean,
}


def build_gross_profitability(
    decisions: pl.DataFrame,
    facts: pl.DataFrame,
    *,
    filing_policy: Mapping[str, Any],
    freshness_days: int = FRESHNESS_DAYS,
) -> pl.DataFrame:
    """Use direct annual facts for the verified issuer, each version available at cutoff."""
    if freshness_days <= 0:
        raise ValueError("SEC profitability freshness must be positive.")
    validate_profitability_policy(filing_policy)
    decisions = validate_profitability_decisions(decisions)
    evidence = _verified_facts(facts, filing_policy)
    by_issuer = evidence.partition_by("cik", as_dict=True)
    rows = [
        row
        for issuer, group in decisions.partition_by("cik", as_dict=True).items()
        for row in _issuer_profitability(group, by_issuer.get(issuer), freshness_days)
    ]
    return decisions.join(_audit_frame(rows), on=KEY, how="left", validate="1:1").sort(KEY)


def validate_profitability_policy(policy: Mapping[str, Any]) -> None:
    if any(policy.get(key) != value for key, value in _FILING_POLICY_FIELDS.items()):
        raise ValueError("SEC profitability requires the governed 24-hour availability policy.")


def validate_profitability_decisions(decisions: pl.DataFrame) -> pl.DataFrame:
    """Require a unique dated decision key carrying a verified CIK or null."""
    _require_schema(
        decisions,
        {
            "decision_month": pl.Date,
            "ticker": pl.String,
            "decision_at": pl.Datetime(time_zone="UTC"),
            "cik": pl.String,
        },
        "decisions",
    )
    if (
        decisions.is_empty()
        or decisions.select(pl.struct(KEY).n_unique()).item() != decisions.height
    ):
        raise ValueError("SEC profitability requires nonempty, unique monthly decision keys.")
    local_month = (
        pl.col("decision_at").dt.convert_time_zone("America/New_York").dt.date().dt.month_start()
    )
    validity = (
        (pl.col("decision_month") == local_month)
        & (pl.col("ticker").str.strip_chars() != "")
        & (pl.col("cik").is_null() | pl.col("cik").str.contains(r"^\d{10}$"))
    )
    if decisions.filter(~validity.fill_null(False)).height:
        raise ValueError("Invalid SEC profitability decision timestamp, ticker, or CIK.")
    return decisions.select(*KEY, "decision_at", "cik")


def unavailable_profitability(decisions: pl.DataFrame, *, status: str) -> pl.DataFrame:
    return (
        validate_profitability_decisions(decisions)
        .with_columns(
            pl.lit(status if column == "status" else None, dtype=dtype).alias(column)
            for column, dtype in _AUDIT_SCHEMA.items()
        )
        .sort(KEY)
    )


def _require_schema(frame: pl.DataFrame, schema: dict[str, Any], label: str) -> None:
    for column, dtype in schema.items():
        actual = frame.schema.get(column)
        if (
            isinstance(dtype, pl.Datetime)
            and isinstance(actual, pl.Datetime)
            and actual.time_zone == "UTC"
        ):
            continue
        if actual != dtype:
            raise ValueError(
                f"Invalid SEC profitability {label} column {column}: {actual}, expected {dtype}."
            )


def _verified_facts(facts: pl.DataFrame, filing_policy: Mapping[str, Any]) -> pl.DataFrame:
    _require_schema(facts, _FACT_SCHEMA, "facts")
    period_days = (pl.col("period_end") - pl.col("period_start")).dt.total_days()
    gross = (pl.col("tag") == "GrossProfit") & period_days.is_between(350, 380)
    assets = (pl.col("tag") == "Assets") & pl.col("period_start").is_null()
    qualified = (
        facts.select(list(_FACT_SCHEMA))
        .filter(
            (gross | assets)
            & (pl.col("taxonomy") == "us-gaap")
            & (pl.col("unit") == "USD")
            & pl.col("form").is_in(["10-K", "10-K/A"])
            & pl.col("is_consolidated")
        )
        .unique()
    )
    known_day = pl.col("accepted_at").dt.convert_time_zone("America/New_York").dt.date()
    valid = (
        pl.col("cik").str.contains(r"^\d{10}$")
        & pl.col("accession").str.contains(r"^\d{10}-\d{2}-\d{6}$")
        & pl.col("value").is_finite()
        & pl.col("period_end").le(pl.col("filing_date"))
        & (pl.col("accepted_at").is_null() | pl.col("period_end").le(known_day))
    )
    if qualified.filter(~valid.fill_null(False)).height:
        raise ValueError("Invalid SEC filing identity, value, period, or knowledge timestamp.")
    columns = ["cik", "tag", "period_end"]
    if qualified.select(pl.struct(*columns, "accession").n_unique()).item() != qualified.height:
        raise ValueError("Ambiguous SEC annual fact version at accession.")
    if qualified.is_empty():
        return qualified
    available = materialize_feature_availability(
        qualified.with_columns(
            pl.col("cik").alias("ticker"),
            pl.col("tag").alias("feature_name"),
            pl.col("accession").alias("filing_version_id"),
        ),
        policy=filing_policy,
    )
    if available.select(pl.struct(*columns, "available_at").n_unique()).item() != available.height:
        raise ValueError("Ambiguous SEC annual fact version at available_at.")
    return available.sort("cik", "available_at")


def _issuer_profitability(
    decisions: pl.DataFrame, facts: pl.DataFrame | None, freshness_days: int
) -> Iterator[dict[str, Any]]:
    timeline = iter(()) if facts is None else facts.iter_rows(named=True)
    waiting = next(timeline, None)
    versions: dict[str, dict[Any, dict[str, Any]]] = {"GrossProfit": {}, "Assets": {}}
    for decision in decisions.sort("decision_at").iter_rows(named=True):
        cutoff = decision["decision_at"]
        while waiting is not None and waiting["available_at"] <= cutoff:
            versions[waiting["tag"]][waiting["period_end"]] = waiting
            waiting = next(timeline, None)
        key = {column: decision[column] for column in KEY}
        common_periods = versions["GrossProfit"].keys() & versions["Assets"].keys()
        if not common_periods:
            reason = "no_known_annual_pair" if decision["cik"] else "missing_issuer_identity"
            yield key | {"status": reason}
            continue
        period = max(common_periods)
        yield key | _profitability_row(
            versions["GrossProfit"][period], versions["Assets"][period], cutoff, freshness_days
        )


def _profitability_row(
    gross: dict[str, Any], assets: dict[str, Any], cutoff: datetime, freshness_days: int
) -> dict[str, Any]:
    age = (cutoff.astimezone(NEW_YORK).date() - gross["period_end"]).days
    status = "available"
    if age > freshness_days:
        status = "stale_annual_period"
    elif assets["value"] <= 0:
        status = "nonpositive_assets"
    ratio = gross["value"] / assets["value"] if status == "available" else None
    if ratio is not None and not isfinite(ratio):
        ratio = None
        status = "nonfinite_profitability"
    return {
        "gross_profitability": ratio,
        "gross_profit_usd": gross["value"],
        "total_assets_usd": assets["value"],
        "period_start": gross["period_start"],
        "period_end": gross["period_end"],
        "gross_profit_accession": gross["accession"],
        "assets_accession": assets["accession"],
        "gross_profit_filing_date": gross["filing_date"],
        "assets_filing_date": assets["filing_date"],
        "gross_profit_known_at": gross["accepted_at_normalized"],
        "assets_known_at": assets["accepted_at_normalized"],
        "known_at": max(gross["accepted_at_normalized"], assets["accepted_at_normalized"]),
        "available_at": max(gross["available_at"], assets["available_at"]),
        "gross_profit_availability_basis": gross["availability_basis"],
        "assets_availability_basis": assets["availability_basis"],
        "period_age_days": age,
        "status": status,
    }


def _audit_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.from_dicts(
        rows, schema={"decision_month": pl.Date, "ticker": pl.String, **_AUDIT_SCHEMA}
    )
