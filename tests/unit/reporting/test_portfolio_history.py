from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from alpharank.portfolio.daily import daily_period_analysis
from alpharank.reporting.strategy_analysis.portfolio_history import load_portfolio_history


def _seal(root: Path, comparison: dict, ledger: pl.DataFrame) -> None:
    (root / "comparaison.json").write_text(json.dumps(comparison), encoding="utf-8")
    ledger.write_parquet(root / "valorisations.parquet")
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("comparaison.json", "valorisations.parquet")
    }
    manifest = {
        "task": "REPLAY-023",
        "composition_id": "f" * 64,
        "closed_months": 2,
        "cost_bps": 10,
        "hashes": hashes,
        "publication_eligible": False,
        "timing": "legacy_month_only",
        "valuation": "last_observed_mark_v1",
        "runtime": "/Users/secret",
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def replay(tmp_path: Path) -> tuple[dict, pl.DataFrame]:
    days = [date(2025, 12, 31), date(2026, 1, 2), date(2026, 1, 30), date(2026, 2, 27)]
    holdings = [date(2026, i, 1) for i in [1, 1, 1, 2]]
    ledger = pl.DataFrame(
        {
            "strategy": ["Origine"] * 4 + ["SPY"] * 4,
            "valuation_date": days * 2,
            "holding_month": holdings * 2,
            "wealth": [1.0, 0.95, 1.10, 0.99, 1.0, 1.01, 1.05, 1.05],
            "estimated_close": [False, True, False, False] + [False] * 4,
            "currency": ["EUR"] * 8,
            "scope": ["40/40/20"] * 8,
        }
    )
    comparison = {
        "composition_id": "f" * 64,
        "cost_bps": 10,
        "months": 2,
        "start": days[0].isoformat(),
        "end": days[-1].isoformat(),
        "sources": ["Legacy · Frequency", "Boosting · Top 10"],
        "benchmark_ticker": "SPY.US",
        "targets": [
            {
                "decision_month": signal.replace(day=1).isoformat(),
                "holding_month": date(2026, i, 1).isoformat(),
                "signal_date": signal.isoformat(),
                "ticker": "AAA.US",
                "sources": "Boosting Top 10 + Legacy",
                "original": 1.0,
            }
            for i, signal in enumerate((days[0], days[2], days[3]), start=1)
        ],
        "metrics": [],
        "annual": [],
    }
    view = daily_period_analysis(ledger, start=days[0], end=days[-1], benchmark_strategy="SPY")
    for name, series in view["series"].items():
        label = dict(currency="EUR", scope="40/40/20", strategy=name)
        comparison["metrics"].append(
            {**label, "period": "Complet", **series["metrics"], **series["coverage"]}
        )
        for row in series["annual"]:
            comparison["annual"].append(
                {**label, "year": row["year"], "total_return": row["return"]}
            )
    _seal(tmp_path, comparison, ledger)
    return comparison, ledger


def test_history_preserves_anchor_pending_target_and_december_rollover(
    tmp_path: Path, replay
) -> None:
    history = load_portfolio_history(tmp_path)
    assert "/Users/" not in json.dumps(history, allow_nan=False)
    assert history["curve"][0]["date"] == "2025-12-31"
    assert history["estimated_count"] == 1
    assert history["annual"][0]["portfolio"] == pytest.approx(-0.01)
    assert history["metrics"]["spy"]["total_return"] == pytest.approx(0.05)
    jan, feb, mar = history["months"]
    assert jan["month"] == "2026-01"
    assert jan["return"] == pytest.approx(0.1)
    assert feb["return"] == pytest.approx(-0.1)
    assert feb["spy_return"] == pytest.approx(0)
    assert mar["signal"] == feb["close"]
    assert mar["return"] is mar["wealth"] is mar["close"] is None
    assert {row["ticker"]: row["weight"] for row in jan["positions"]} == {
        "AAA": 0.4,
        "SPY": 0.4,
        "VGK": 0.2,
    }


@pytest.mark.parametrize("filename", ["valorisations.parquet", "comparaison.json"])
def test_input_tampering_is_rejected_before_decode(tmp_path: Path, replay, filename: str) -> None:
    (tmp_path / filename).write_bytes(b"bad")
    with pytest.raises(ValueError, match="hash"):
        load_portfolio_history(tmp_path)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("signal_date", "2025-12-30"),
        ("holding_month", "2026-02-01"),
        ("ticker", "SPY.US"),
        ("sources", "Diversifié"),
        ("original", 0.9),
    ],
)
def test_bad_target_is_not_rendered(tmp_path: Path, replay, field, bad) -> None:
    comparison, ledger = replay
    comparison["targets"][0][field] = bad
    _seal(tmp_path, comparison, ledger)
    with pytest.raises(ValueError):
        load_portfolio_history(tmp_path)


def test_wrong_strategy_or_calendar_cannot_replace_the_mix(tmp_path: Path, replay) -> None:
    comparison, ledger = replay
    for bad in [
        ledger.slice(1),
        ledger.with_columns(pl.col("strategy").replace("Origine", "Origine consolidée")),
    ]:
        _seal(tmp_path, comparison, bad)
        with pytest.raises(ValueError):
            load_portfolio_history(tmp_path)
