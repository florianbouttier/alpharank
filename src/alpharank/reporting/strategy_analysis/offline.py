"""Capture the exact ledger columns used by the interactive report."""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from alpharank.reporting.strategy_analysis.coverage import window_valuation_reconciliation
from alpharank.reporting.strategy_analysis.dataset import AnalysisDataset

LEDGER_COLUMNS = (
    "wealth",
    "holding_month",
    "month_factor",
    "sealed_monthly_return",
    "valuation_monthly_return",
    "transaction_cost",
    "turnover",
    "n_positions",
    "maximum_position_weight",
    "maximum_sector_weight",
    "estimated_close",
)


def _columnar_ledger(ledger: pl.DataFrame) -> dict[str, Any]:
    """Share the calendar and preserve row absence separately from null values."""
    keys = ["strategy", "valuation_date"]
    if not {"strategy", "valuation_date", "wealth"}.issubset(ledger.columns):
        raise ValueError("Offline analysis requires strategy, valuation_date and wealth.")
    if ledger.schema["valuation_date"] != pl.Date or any(ledger[key].null_count() for key in keys):
        raise ValueError("Offline analysis requires non-null keys and native dates.")
    if ledger.select(keys).is_duplicated().any():
        raise ValueError("Duplicate strategy/day in the offline analysis ledger.")
    dates = sorted(ledger["valuation_date"].unique().to_list())
    date_indices = {day: index for index, day in enumerate(dates)}
    columns = [name for name in LEDGER_COLUMNS if name in ledger.columns]
    rows = ledger.select(*keys, *columns).sort("valuation_date")
    if "holding_month" in columns:
        rows = rows.with_columns(pl.col("holding_month").cast(pl.String))
    series = {}
    for (strategy,), frame in rows.partition_by("strategy", as_dict=True).items():
        fields = frame.select(columns).to_dict(as_series=False)
        if frame.height != len(dates):
            fields["date_indices"] = [date_indices[day] for day in frame["valuation_date"]]
        series[str(strategy)] = fields
    return {"dates": [day.isoformat() for day in dates], "series": series}


def offline_inputs(dataset: AnalysisDataset) -> dict[str, Any]:
    """Serialize calculation inputs without modifying the source dataset."""
    return {
        "schema_version": 1,
        "benchmark_strategy": dataset.benchmark_strategy,
        "ledgers": {name: _columnar_ledger(ledger) for name, ledger in dataset.ledgers.items()},
        "valuation_reconciliation": window_valuation_reconciliation(
            dataset, start=date.min, end=date.max
        ),
    }


def attach_offline_inputs(
    dataset: AnalysisDataset, *, analysis: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Add offline inputs to a new or hash-verified archived payload."""
    archived = dataset.payload.get("analysis", {})
    fields = dict(archived if analysis is None else analysis)
    fields["sources"] = dataset.sources
    if dataset.history is not None:
        fields["price_gaps"] = [
            {
                "ticker": row["ticker"],
                "valuation_date": row["valuation_date"].isoformat(),
                "holding_month": row["holding_month"].isoformat(),
                "mark_date": row["mark_date"].isoformat() if row.get("mark_date") else None,
                "mark_value": row.get("mark_value"),
            }
            for row in dataset.history.gaps.iter_rows(named=True)
        ]
    elif "price_gaps" in archived:
        fields.setdefault("price_gaps", archived["price_gaps"])
    fields["offline"] = offline_inputs(dataset)
    return dataset.payload | {"analysis": fields}
