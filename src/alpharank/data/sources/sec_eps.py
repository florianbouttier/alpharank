"""Select quarterly EPS facts and recognize a proven fiscal year-end context."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import polars as pl

from alpharank.data.open_source.sec import _clean_fact, _extract_unit_records

_ANNUAL_FORMS = {"10-K", "10-K/A"}


def select_best_eps_facts(
    fact_roots: Iterable[str],
    tags: Iterable[str],
    facts_payload: dict[str, Any],
    *,
    ticker: str,
    filing_calendar: pl.DataFrame | None = None,
) -> list[dict[str, object]]:
    """Reclassify FY only when the same dated accession proves this quarter."""
    annual_reports = _annual_report_contexts(filing_calendar, ticker)
    candidates = []
    for tag_priority, tag in enumerate(tags):
        for root in fact_roots:
            units = facts_payload.get(root, {}).get(tag, {}).get("units", {})
            for raw in _extract_unit_records(units, preferred_units=("USD/shares", "pure")):
                fact = _clean_fact("income_statement", tag, raw, tag_priority=tag_priority)
                if (
                    fact is None
                    or fact["duration_days"] is None
                    or not 60 <= fact["duration_days"] <= 130
                ):
                    continue
                accession = raw.get("accn") or fact["accession_number"]
                fact["accession_number"] = accession if isinstance(accession, str) else None
                context = (fact["end"], fact["filed"], fact["form"])
                if (
                    isinstance(accession, str)
                    and fact["fp"] == "FY"
                    and annual_reports.get(accession) == context
                ):
                    fact["fp"] = "Q4"
                if fact["fp"] in {"Q1", "Q2", "Q3", "Q4"}:
                    candidates.append(fact)

    selected: dict[str, dict[str, object]] = {}
    for fact in sorted(candidates, key=_eps_fact_order):
        selected.setdefault(str(fact["end"]), fact)
    return list(selected.values())


def _eps_fact_order(fact: dict[str, Any]) -> tuple[str, int, bool, str]:
    return (
        str(fact["end"]),
        int(fact["tag_priority"]),
        bool(fact["has_dimensions"]),
        str(fact["filed"]),
    )


def _annual_report_contexts(
    calendar: pl.DataFrame | None,
    ticker: str,
) -> dict[str, tuple[str, str, str]]:
    if calendar is None or calendar.is_empty():
        return {}
    reports = (
        calendar.filter(
            (pl.col("ticker") == f"{ticker}.US")
            & (pl.col("source") == "sec_submissions")
            & pl.col("accession_number").is_not_null()
        )
        .select("accession_number", pl.col("period_end", "reportDate").cast(pl.String), "form")
        .unique()
        .with_columns(pl.len().over("accession_number").alias("context_count"))
        .filter(
            (pl.col("context_count") == 1)
            & pl.col("form").is_in(_ANNUAL_FORMS)
            & (
                pl.col("reportDate").str.to_date(strict=False)
                >= pl.col("period_end").str.to_date(strict=False)
            )
        )
        .drop("context_count")
    )
    return {
        accession: (period_end, filed, form)
        for accession, period_end, filed, form in reports.iter_rows()
    }
