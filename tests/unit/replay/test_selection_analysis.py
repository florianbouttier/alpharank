"""Small independent currency, portfolio composition and evidence checks."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from alpharank.governance_contracts.common import sha256_path
from alpharank.replay.experiments.selection_analysis import currency_paths, measure_selection
from alpharank.replay.experiments.selection_package import run_selection_study, verify_archive

_DAYS = [
    date(2025, 12, 29),
    date(2025, 12, 30),
    date(2025, 12, 31),
    date(2026, 1, 2),
    date(2026, 1, 5),
]


def _rates() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "valuation_date": _DAYS,
            "fx_date": [*_DAYS[:-1], _DAYS[-2]],
            "usd_per_eur": [1.0, 1.0, 1.0, 1.2, 1.2],
        }
    )


def _sleeve(label: str, gain: float) -> pl.DataFrame:
    factor = 1 + gain
    return pl.DataFrame(
        {
            "strategy": label,
            "valuation_date": _DAYS,
            "holding_month": [date(2025, 12, 1)] * 3 + [date(2026, 1, 1)] * 2,
            "wealth": [1.0, 1.0, factor, factor, factor**2],
            "month_factor": [1.0, 1.0, factor, 1.0, factor],
            "sealed_monthly_return": gain,
            "valuation_monthly_return": gain,
            "estimated_close": False,
            "transaction_cost": 0.0,
            "turnover": 0.0,
        }
    )


def _ledger() -> pl.DataFrame:
    return pl.concat(
        [
            _sleeve("Legacy", 0.08),
            _sleeve("Boosting Top 10", 0.12),
            _sleeve("Origine consolidée", 0.10),
            _sleeve("Équipondéré", 0.06),
            _sleeve("Sharpe", 0.15),
            _sleeve("SPY", 0.05),
        ]
    )


def test_two_scopes_two_currencies_and_period_anchors() -> None:
    archive = pl.concat([_sleeve("Europe · VGK", 0.02), _sleeve("40/40/20", 0.064)])
    result = measure_selection(_ledger(), archive, _rates().reverse())
    assert result.max_baseline_error < 1e-12
    assert len(result.metrics) == 60
    assert len(result.annual) == 40
    gains = {
        (r["scope"], r["currency"], r["period"], r["strategy"]): r["total_return"]
        for r in result.metrics
    }
    assert gains["AlphaRank", "USD", "Complet", "Origine"] == pytest.approx(1.1**2 - 1)
    assert gains["40/40/20", "USD", "Avant 2026", "Sharpe"] == pytest.approx(0.084)
    assert gains["40/40/20", "EUR", "2026", "Sharpe"] == pytest.approx(1.084 / 1.2 - 1)
    assert gains["40/40/20", "EUR", "Complet", "SPY"] == pytest.approx(1.05**2 / 1.2 - 1)


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf"), None])
def test_bad_fx_rejected(rate: float | None) -> None:
    with pytest.raises(ValueError, match="fixing"):
        currency_paths(_ledger(), _rates().with_columns(usd_per_eur=pl.lit(rate, dtype=pl.Float64)))


def test_missing_or_future_fixing_rejected() -> None:
    for rates in (_rates().tail(4), _rates().with_columns(fx_date=pl.lit(_DAYS[-1]))):
        with pytest.raises(ValueError, match="fixing"):
            currency_paths(_ledger(), rates)


def test_reference_drift_is_blocking() -> None:
    archive = pl.concat([_sleeve("Europe · VGK", 0.02), _sleeve("40/40/20", 0.065)])
    with pytest.raises(ValueError, match="wealth changed"):
        measure_selection(_ledger(), archive, _rates())


def test_archive_requires_matching_hash_and_composition(tmp_path: Path) -> None:
    data = tmp_path / "input.txt"
    data.write_text("sealed", encoding="utf-8")
    hashes = {f"prefix/{tmp_path.name}/input.txt": sha256_path(data)}
    (tmp_path / "manifest.json").write_text(
        json.dumps({"composition_id": "id", "hashes": hashes}), encoding="utf-8"
    )
    args = (tmp_path, "manifest.json", ("input.txt",))
    assert len(verify_archive(*args, "id")) == 2
    with pytest.raises(ValueError, match="snapshot"):
        verify_archive(*args, "other")
    data.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_archive(*args, "id")


def test_existing_delivery_is_never_reused(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        run_selection_study(
            models_receipt=tmp_path, portfolio_dir=tmp_path, index_dir=tmp_path, output_dir=tmp_path
        )


def test_three_sleeve_reference_matches_its_own_archive() -> None:
    ledger = pl.concat([_ledger(), _sleeve("Third", 0.02)])
    archive = pl.concat([_sleeve("Europe · VGK", 0.02), _sleeve("40/40/20", 0.048)])
    result = measure_selection(
        ledger,
        archive,
        _rates(),
        source_weights={"Legacy": 0.25, "Boosting Top 10": 0.25, "Third": 0.5},
    )
    assert result.max_baseline_error < 1e-12
