"""Read the original monthly mix from a sealed selection replay, never a variant."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.portfolio.daily import daily_period_analysis
from alpharank.portfolio.daily.contracts import DailySeriesView
from alpharank.portfolio.daily.statistics import close_window_metrics

_SCOPE = "40/40/20"
_STRATEGY = "Origine"
_SOURCES = {"Legacy", "Boosting Top 10", "Boosting Top 10 + Legacy"}


def _verified_bytes(root: Path, name: str, hashes: dict[str, str]) -> bytes:
    raw = (root / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes.get(name):
        raise ValueError(f"Missing or mismatched replay hash for {name}.")
    return raw


def _check_contract(manifest: dict, report: dict) -> None:
    if manifest.get("publication_eligible") is not False:
        raise ValueError("Expected an unpromoted research replay.")
    if not re.fullmatch(r"REPLAY-[0-9]+", manifest["task"]):
        raise ValueError("Invalid replay identifier.")
    if not re.fullmatch(r"[a-f0-9]{64}", manifest["composition_id"]):
        raise ValueError("Invalid composition identifier.")
    if (
        manifest["timing"] != "legacy_month_only"
        or manifest["valuation"] != "last_observed_mark_v1"
    ):
        raise ValueError("Unexpected replay timing or daily valuation convention.")
    expected = {
        "composition_id": manifest["composition_id"],
        "months": manifest["closed_months"],
        "cost_bps": manifest["cost_bps"],
        "sources": ["Legacy · Frequency", "Boosting · Top 10"],
        "benchmark_ticker": "SPY.US",
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Inconsistent replay composition, sources or convention.")
    if not math.isfinite(report["cost_bps"]) or report["cost_bps"] < 0:
        raise ValueError("Invalid internal transaction costs.")


def _read_ledger(raw: bytes) -> pl.DataFrame:
    ledger = (
        pl.read_parquet(BytesIO(raw))
        .filter(
            pl.col("scope") == _SCOPE,
            pl.col("currency") == "EUR",
            pl.col("strategy").is_in([_STRATEGY, "SPY"]),
        )
        .sort("strategy", "valuation_date")
    )
    if set(ledger["strategy"]) != {_STRATEGY, "SPY"}:
        raise ValueError("Missing original EUR basket or benchmark.")
    schema = {
        "holding_month": pl.Date,
        "valuation_date": pl.Date,
        "wealth": pl.Float64,
        "estimated_close": pl.Boolean,
    }
    if any(
        ledger.schema[key] != dtype or ledger[key].null_count() for key, dtype in schema.items()
    ):
        raise ValueError("Missing or mistyped daily marks.")
    if ledger.filter(~pl.col("wealth").is_finite() | (pl.col("wealth") <= 0)).height:
        raise ValueError("Expected strictly positive daily wealth.")
    first = ledger.group_by("strategy").agg(pl.col("wealth").first())
    if not (first["wealth"] == 1.0).all():
        raise ValueError("Every wealth series must start at one.")
    if not ledger.filter(pl.col("strategy") == _STRATEGY)["holding_month"].equals(
        ledger.filter(pl.col("strategy") == "SPY")["holding_month"]
    ):
        raise ValueError("Inconsistent holding calendars.")
    return ledger


def _positions(rows: list[dict]) -> list[dict]:
    positions = [
        {"ticker": "SPY", "weight": 0.4, "source": "S&P 500"},
        {"ticker": "VGK", "weight": 0.2, "source": "Europe"},
    ]
    seen = {"SPY", "VGK"}
    for row in rows:
        ticker = row["ticker"].removesuffix(".US")
        if not re.fullmatch(r"[A-Z0-9.-]+\.US", row["ticker"]) or ticker in seen:
            raise ValueError("Invalid or duplicate historical ticker.")
        if row["sources"] not in _SOURCES or not 0 < row["original"] <= 1:
            raise ValueError("Invalid signal source or original weight.")
        seen.add(ticker)
        positions.append(
            {"ticker": ticker, "weight": 0.4 * row["original"], "source": row["sources"]}
        )
    if not math.isclose(math.fsum(row["weight"] for row in positions), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Historical portfolio weights do not sum to one.")
    return sorted(positions, key=lambda row: (-row["weight"], row["ticker"]))


def _next_month(day: date) -> date:
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def _month_marks(portfolio: pl.DataFrame, spy: pl.Series) -> dict[date, dict]:
    """Include the preceding close in each window, without adding it to the month."""
    dates = portfolio["valuation_date"].to_list()
    starts: dict[date, int] = {}
    for i, month in enumerate(portfolio["holding_month"]):
        if i and dates[i].replace(day=1) != month:
            raise ValueError("Daily mark outside the declared holding month.")
        starts.setdefault(month, max(0, i - 1))
    wealth, benchmark = portfolio["wealth"].to_numpy(), spy.to_numpy()
    marks = {}
    ends = [*list(starts.values())[1:], len(dates) - 1]
    for (month, start), end in zip(starts.items(), ends, strict=True):
        if end <= start or _next_month(dates[start]) != month:
            raise ValueError("Incomplete monthly valuation window.")
        window = slice(start, end + 1)
        days = tuple(dates[window])
        ref = benchmark[window]
        marks[month] = {
            "signal": days[0].isoformat(),
            "close": days[-1].isoformat(),
            "wealth": float(wealth[end]),
            "spy": float(benchmark[end]),
            "return": close_window_metrics(wealth[window], ref, days)["total_return"],
            "spy_return": close_window_metrics(ref, ref, days)["total_return"],
            "estimated": bool(portfolio["estimated_close"][end]),
        }
    return marks


def _months(report: dict, portfolio: pl.DataFrame, spy: pl.Series) -> list[dict]:
    marks = _month_marks(portfolio, spy)
    if len(marks) != report["months"]:
        raise ValueError("Unexpected number of closed months.")
    last = portfolio["valuation_date"][-1]
    marks[_next_month(last)] = {
        "signal": last.isoformat(),
        "close": None,
        "wealth": None,
        "spy": None,
        "return": None,
        "spy_return": None,
        "estimated": None,
    }
    grouped: dict[date, list[dict]] = defaultdict(list)
    for row in report["targets"]:
        month = date.fromisoformat(row["holding_month"])
        if month not in marks or marks[month]["signal"] != row["signal_date"]:
            raise ValueError("The monthly target differs from the valuation calendar.")
        if (
            date.fromisoformat(row["signal_date"]).replace(day=1).isoformat()
            != row["decision_month"]
        ):
            raise ValueError("The declared decision month does not contain its signal.")
        grouped[month].append(row)
    if grouped.keys() != marks.keys():
        raise ValueError("Missing monthly decision or pending target.")
    return [
        {"month": month.strftime("%Y-%m"), "positions": _positions(grouped[month]), **mark}
        for month, mark in marks.items()
    ]


def _check_summary(report: dict, name: str, view: DailySeriesView) -> None:
    def selected(row: dict) -> bool:
        return (row["scope"], row["currency"], row["strategy"]) == (_SCOPE, "EUR", name)

    metrics = [r for r in report["metrics"] if selected(r) and r["period"] == "Complet"]
    if len(metrics) != 1:
        raise ValueError("Expected one full-period summary per series.")
    for key, value in {**view["metrics"], **view["coverage"]}.items():
        stored = metrics[0][key]
        if stored != value and not (
            stored is not None
            and value is not None
            and math.isclose(stored, value, rel_tol=1e-10, abs_tol=1e-12)
        ):
            raise ValueError(f"Summary and daily marks disagree on {key}.")
    annual = sorted((r["year"], r["total_return"]) for r in report["annual"] if selected(r))
    if annual != [(r["year"], r["return"]) for r in view["annual"]]:
        raise ValueError("Annual summary and daily marks disagree.")


def load_portfolio_history(root: Path) -> dict[str, Any]:
    """Validate a selection replay and expose only public EUR series and original targets.

    The first close is an anchor. Monthly returns are fractions. The last target
    is outside realized performance and has null valuation and return fields.
    """
    manifest = json.loads((root / "manifest.json").read_bytes())
    report = json.loads(_verified_bytes(root, "comparaison.json", manifest["hashes"]))
    _check_contract(manifest, report)
    ledger = _read_ledger(_verified_bytes(root, "valorisations.parquet", manifest["hashes"]))
    start, end = ledger["valuation_date"].min(), ledger["valuation_date"].max()
    if (start.isoformat(), end.isoformat()) != (report["start"], report["end"]):
        raise ValueError("Report bounds differ from the observed closes.")
    series = daily_period_analysis(ledger, start=start, end=end, benchmark_strategy="SPY")["series"]
    for name, view in series.items():
        _check_summary(report, name, view)
    primary, reference = series[_STRATEGY], series["SPY"]
    portfolio = ledger.filter(pl.col("strategy") == _STRATEGY)
    spy = ledger.filter(pl.col("strategy") == "SPY")["wealth"]
    return {
        "task": manifest["task"],
        "composition_id": manifest["composition_id"],
        "publication_eligible": False,
        "scope": _SCOPE,
        "strategy": _STRATEGY,
        "currency": "EUR",
        "cost_bps": report["cost_bps"],
        "estimated_count": primary["coverage"]["estimated_closes"],
        "months": _months(report, portfolio, spy),
        "curve": [
            {
                "date": point["date"],
                "wealth": point["wealth"],
                "spy": other["wealth"],
                "estimated": estimated,
            }
            for point, other, estimated in zip(
                primary["points"], reference["points"], portfolio["estimated_close"], strict=True
            )
        ],
        "metrics": {"portfolio": primary["metrics"], "spy": reference["metrics"]},
        "annual": [
            {"year": row["year"], "portfolio": row["return"], "spy": other["return"]}
            for row, other in zip(primary["annual"], reference["annual"], strict=True)
        ],
    }
