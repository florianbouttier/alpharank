"""Verify the sealed replay adapter on a one-month history and a pending basket."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from alpharank.governance_contracts.common import sha256_path
from alpharank.replay.experiments.selection_inputs import load_selection_inputs

_JAN = date(2024, 1, 1)
_FEB = date(2024, 2, 1)
_MAR = date(2024, 3, 1)
_CUTOFF = date(2024, 2, 29)
_DETAIL = "legacy_detailed_returns_polars.parquet"
_HISTORY = "comparison_common_holdings.parquet"
_MONTHLY = "comparison_common_monthly.parquet"
_LIVE = "boosting_live_score_holdings.parquet"
_SPY = "SP500Price.parquet"
_STOCKS = "US_Finalprice.parquet"


def _record(path: Path) -> dict[str, str]:
    return {"path": path.name, "sha256": sha256_path(path)}


def _write(path: Path, payload: dict[str, Any]) -> dict[str, str]:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return _record(path)


def _seal(folder: Path) -> Path:
    calendar = {
        "start_holding_month": _FEB.isoformat(),
        "end_holding_month": _FEB.isoformat(),
        "months": 1,
        "latest_month_status": "complete_realized_one_month_return",
    }
    outputs = {name: sha256_path(folder / name) for name in (_SPY, _STOCKS)}
    snapshot = _write(
        folder / "snapshot.json", {"composition_id": "test", "output_sha256": outputs}
    )
    inputs = {"final_price": outputs[_STOCKS], "sp500_price": outputs[_SPY]}
    legacy = _write(
        folder / "data_input_manifest.json", {"run_config": {"source_input_sha256": inputs}}
    )
    model = _write(folder / "boosting.json", {})
    predictions = _record(folder / "predictions.parquet")
    artifacts = {name: _record(folder / name) for name in (_HISTORY, _MONTHLY, _LIVE)}
    artifacts["manifest.json"] = _write(
        folder / "manifest.json",
        {
            "comparison_eligible": True,
            "lineage_check": {"passed": True},
            "ticker_exclusion_check": {"passed": True},
            "price_eligibility_check": {"passed": True},
            "calendar": calendar,
            "sources": {
                "legacy_run_manifest": legacy,
                "boosting_manifest": model,
                "boosting_predictions": predictions,
            },
            "artifacts": {
                "holdings": artifacts[_HISTORY],
                "monthly_parquet": artifacts[_MONTHLY],
                "boosting_live_score_holdings": artifacts[_LIVE],
            },
            "transaction_cost_policy": {"bps_times_turnover": 10.0},
        },
    )
    receipt = folder / "models_receipt.json"
    _write(
        receipt,
        {
            "stage": "common",
            "passed": True,
            "composition_id": "test",
            "decision_session": _CUTOFF.isoformat(),
            "decision_month": _FEB.isoformat(),
            "live_holding_month": _MAR.isoformat(),
            "common_realized_calendar": calendar,
            "snapshot_manifest": snapshot,
            "legacy_artifacts": {
                "data_input_manifest.json": legacy,
                _DETAIL: _record(folder / _DETAIL),
            },
            "common_artifacts": artifacts,
            "boosting_artifacts": {"manifest": model, "predictions": predictions},
        },
    )
    return receipt


@pytest.fixture
def replay(tmp_path: Path) -> Path:
    history = pl.DataFrame(
        {
            "strategy": ["Legacy", "Boosting Top 10", "Other strategy"],
            "decision_month": _JAN,
            "holding_month": _FEB,
            "ticker": "A.US",
            "target_weight": 1.0,
            "realized_return": [0.07, 0.07, None],
            "benchmark_return": 0.01,
            "future_target": 123.0,
        }
    )
    history.write_parquet(tmp_path / _HISTORY)
    history.filter(pl.col("strategy") == "Boosting Top 10").with_columns(
        decision_month=_FEB, holding_month=_MAR, realized_return=None, benchmark_return=None
    ).write_parquet(tmp_path / _LIVE)
    frequency = "Combined_Frequency"
    first, second = "Legacy_Optuna_11", "Legacy_Optuna_12"
    pl.DataFrame(
        {
            "portfolio_model": [frequency] * 3 + [first, second, second],
            "year_month": [_FEB] + [_MAR] * 5,
            "ticker": ["A.US", "B.US", "A.US", "B.US", "B.US", "A.US"],
            "weight_normalized": [1.0, 2 / 3, 1 / 3, None, None, None],
            "date": [None] * 3 + [_CUTOFF] * 3,
        }
    ).write_parquet(tmp_path / _DETAIL)
    pl.DataFrame(
        {
            "strategy": ["Legacy", "Boosting Top 10", "SPY total return", "Other strategy"],
            "decision_month": _JAN,
            "holding_month": _FEB,
            "gross_return": [0.07, 0.07, 0.01, 0.07],
            "turnover": 0.0,
            "transaction_cost": 0.0,
            "net_return": [0.07, 0.07, 0.01, 0.07],
            "benchmark_return": 0.01,
            "active_return": [0.06, 0.06, 0.0, 0.06],
            "relative_return": [0.06 / 1.01, 0.06 / 1.01, 0.0, 0.06 / 1.01],
            "n_positions": [1, 1, 0, 1],
        }
    ).write_parquet(tmp_path / _MONTHLY)
    spy = pl.DataFrame(
        {
            "date": ["2024-01-31", "2024-02-29", "2024-03-01"],
            "ticker": "SPY.US",
            "adjusted_close": [100.0, 101.0, 99.0],
        }
    )
    spy.write_parquet(tmp_path / _SPY)
    stocks = pl.DataFrame({"ticker": ["A.US", "B.US", "OTHER.US"]})
    stocks.join(spy.drop("ticker"), how="cross").write_parquet(tmp_path / _STOCKS)
    pl.DataFrame({"score": [0.5]}).write_parquet(tmp_path / "predictions.parquet")
    return tmp_path


def test_selections_are_distinct_from_realizations(replay: Path) -> None:
    receipt = _seal(replay)
    result = load_selection_inputs(receipt)
    assert result.composition_id == "test"
    assert result.cost_bps == 10.0
    assert result.source_paths.keys() == result.hashes.keys()
    assert result.hashes[_DETAIL] == sha256_path(replay / _DETAIL)
    assert result.hashes["models_receipt.json"] == sha256_path(receipt)
    assert result.signals.columns == [
        "strategy",
        "decision_month",
        "holding_month",
        "ticker",
        "target_weight",
    ]
    assert result.signals.height == 5
    assert ("Legacy", _FEB, _MAR, "B.US", 2 / 3) in result.signals.rows()
    assert result.outcomes.rows() == [(_JAN, _FEB, "A.US", 0.07, 0.01)]
    assert result.reference["strategy"].to_list() == ["Boosting Top 10", "Legacy", "SPY"]
    assert set(result.prices["ticker"]) == {"A.US", "B.US", "SPY.US"}
    assert result.prices["date"].max() == _MAR
    changed = pl.read_parquet(replay / _HISTORY).with_columns(realized_return=-0.2)
    changed.write_parquet(replay / _HISTORY)
    assert load_selection_inputs(_seal(replay)).signals.equals(result.signals)


@pytest.mark.parametrize("filename", [_STOCKS, _SPY, _DETAIL, _HISTORY, "predictions.parquet"])
def test_stale_hash_is_rejected(replay: Path, filename: str) -> None:
    receipt = _seal(replay)
    (replay / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_selection_inputs(receipt)


@pytest.mark.parametrize(
    ("filename", "change", "error"),
    [
        (
            _HISTORY,
            pl.when(pl.col("strategy") == "Legacy")
            .then(0.0)
            .otherwise(0.07)
            .alias("realized_return"),
            "Overlapping",
        ),
        (_HISTORY, pl.lit(None, dtype=pl.Float64).alias("realized_return"), "missing"),
        (_HISTORY, pl.lit(0.02).alias("benchmark_return"), "benchmark differs"),
        (_HISTORY, pl.lit("Legacy").alias("strategy"), "calendar"),
        (_LIVE, pl.lit(0.1).alias("realized_return"), "Pending Boosting"),
        (_LIVE, pl.lit(_JAN).alias("decision_month"), "calendar"),
        (_DETAIL, pl.col("weight_normalized").round(1), "Legacy Frequency"),
        (_DETAIL, pl.lit(_MAR).alias("date"), "Legacy votes"),
        (_MONTHLY, pl.lit(2).alias("n_positions"), "position counts"),
        (_SPY, pl.lit(99.0).alias("adjusted_close"), "benchmark differs"),
    ],
)
def test_resealed_but_inconsistent_artifacts_fail(
    replay: Path, filename: str, change: pl.Expr, error: str
) -> None:
    path = replay / filename
    pl.read_parquet(path).with_columns(change).write_parquet(path)
    with pytest.raises(ValueError, match=error):
        load_selection_inputs(_seal(replay))


@pytest.mark.parametrize(
    ("filename", "missing", "error"),
    [(_SPY, "2024-03-01", "SPY cannot confirm"), (_STOCKS, "2024-02-29", "Missing decision close")],
)
def test_decision_close_needs_a_complete_month(
    replay: Path, filename: str, missing: str, error: str
) -> None:
    path = replay / filename
    pl.read_parquet(path).filter(pl.col("date") != missing).write_parquet(path)
    with pytest.raises(ValueError, match=error):
        load_selection_inputs(_seal(replay))
