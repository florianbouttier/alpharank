"""Apply a scoped research overlay to documented terminal exits only."""

from __future__ import annotations

from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.portfolio.lineage import load_manifest

SETTLEMENT_POLICY = "sequence_terminal_settlements_v1"
EXIT_KEY = ["ticker", "exit_date"]
_CASH_BASES = {"documented_cash", "cash_floor_unpriced_cvr", "equity_write_down_scenario"}


def resolve_terminal_exits(
    strict: pl.DataFrame, prices: pl.DataFrame, config: Path, *, composition_id: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep strict observations intact and resolve exactly the named missing terminal exits."""
    payload = load_manifest(config)
    if payload.get("schema_version") != 1 or payload.get("composition_id") != composition_id:
        raise ValueError("Terminal scenario must name the exact sealed price composition.")
    quotes = prices.select("ticker", pl.col("date").cast(pl.String).str.to_date(), "open", "volume")
    evidence = pl.DataFrame(
        [_settlement_mark(event, quotes, composition_id) for event in payload["events"]],
        infer_schema_length=None,
    )
    if evidence.is_empty() or evidence.select(EXIT_KEY).is_duplicated().any():
        raise ValueError("Terminal scenario must contain unique ticker and exit-date keys.")
    missing = strict.filter(pl.col("valuation_status") == "exit_quote_unavailable")
    required_keys = missing.select(EXIT_KEY).unique().sort(EXIT_KEY)
    if not required_keys.equals(evidence.select(EXIT_KEY).sort(EXIT_KEY)):
        raise ValueError("Terminal evidence must cover exactly the unavailable terminal exit keys.")

    overlay = missing.join(evidence, on=EXIT_KEY, validate="m:1", suffix="_scenario")
    if overlay.filter(
        ~pl.col("exit_event_date_scenario").is_between(
            "scheduled_open_date", "exit_date", closed="none"
        )
        | (pl.col("exit_event_known_at_scenario") >= pl.col("exit_at"))
    ).height:
        raise ValueError(
            "Terminal terms must become effective in the holding interval and known before exit."
        )
    fields = [name for name in evidence.columns if name in strict.columns and name not in EXIT_KEY]
    replacements = overlay.with_columns(
        pl.lit("resolved_terminal_event").alias("valuation_status"),
        *(pl.col(f"{name}_scenario").cast(strict.schema[name]).alias(name) for name in fields),
    ).select(strict.columns)
    resolved = pl.concat(
        [strict.filter(pl.col("valuation_status") != "exit_quote_unavailable"), replacements]
    )
    return resolved.sort("strategy", "holding_month", "ticker"), evidence.sort(EXIT_KEY)


def _settlement_mark(
    event: dict[str, Any], quotes: pl.DataFrame, composition_id: str
) -> dict[str, object]:
    basis = event["basis"]
    cash = float(event["cash_per_share"])
    successor = event["successor_ticker"]
    ratio = event["exchange_ratio"]
    exit_date = date.fromisoformat(event["exit_date"])
    known_at = datetime.fromisoformat(event["known_at"])
    source_url = event["source_url"]
    if (
        known_at.utcoffset() is None
        or not source_url.startswith("https://")
        or not event["notes"].strip()
        or not event["event_id"].strip()
        or not isfinite(cash)
        or cash < 0
    ):
        raise ValueError(f"Invalid settlement provenance or cash amount for {event['ticker']}.")
    event_type = "cash_merger"
    if basis == "documented_exchange" and successor and ratio is not None:
        ratio = float(ratio)
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("A stock settlement requires a positive exchange ratio.")
        mark, volume = _successor_mark(successor, quotes, exit_date)
        event_type = "stock_merger"
    elif basis in _CASH_BASES and successor is None and ratio is None:
        mark, volume = None, None
        if basis == "equity_write_down_scenario":
            event_type = "bankruptcy"
    else:
        raise ValueError(f"Inconsistent settlement basis for {event['ticker']}.")
    if cash == 0 and mark is None and basis != "equity_write_down_scenario":
        raise ValueError("Only the explicit equity write-down scenario can value an exit at zero.")
    return {
        "ticker": event["ticker"],
        "exit_date": exit_date,
        "exit_event_id": event["event_id"],
        "exit_event_type": event_type,
        "exit_event_date": date.fromisoformat(event["effective_date"]),
        "exit_event_known_at": known_at.astimezone(timezone.utc),
        "exit_event_source": SETTLEMENT_POLICY,
        "exit_event_source_url": source_url,
        "exit_event_price_vintage_id": composition_id,
        "terminal_cash_per_share": cash,
        "terminal_stock_per_share": mark * ratio if mark is not None else None,
        "successor_ticker": successor,
        "successor_ratio": ratio,
        "successor_open": mark,
        "successor_volume": volume,
        "scenario_basis": basis,
        "successor_mark_source": "sealed_snapshot" if mark is not None else None,
        "scenario_notes": event["notes"],
    }


def _successor_mark(successor: str, quotes: pl.DataFrame, exit_date: date) -> tuple[float, float]:
    matching = quotes.filter((pl.col("ticker") == successor) & (pl.col("date") == exit_date))
    if matching.height != 1:
        raise ValueError(f"Missing or duplicate opening for successor {successor}.")
    row = matching.row(0, named=True)
    mark, volume = float(row["open"]), float(row["volume"])
    if not isfinite(mark) or mark <= 0 or not isfinite(volume) or volume <= 0:
        raise ValueError("Successor opening must have a finite positive price and volume.")
    return mark, volume
