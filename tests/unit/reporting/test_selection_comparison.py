"""Contract checks for the immutable research comparison and its lightweight view."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from alpharank.governance_contracts.common import sha256_path
from alpharank.reporting import selection_comparison
from alpharank.reporting._performance_report_html import render_performance_report_html
from alpharank.reporting.selection_comparison import write_selection_report
from alpharank.reporting.strategy_analysis.version_catalog import (
    load_analysis_collection,
    write_analysis_collection,
)

_TIME = datetime(2026, 3, 5, tzinfo=timezone.utc)
_STRATEGIES = ("Origine", "Origine consolidée", "Équipondéré", "Sharpe", "SPY")


def _comparison() -> dict[str, Any]:
    views = [
        {"currency": currency, "scope": scope, "strategy": strategy}
        for currency in ("EUR", "USD")
        for scope in ("40/40/20", "AlphaRank")
        for strategy in _STRATEGIES
    ]
    supplied = {
        "total_return": -0.12,
        "cagr": 0.1729,
        "annualized_volatility": 0.19,
        "max_drawdown": -0.20,
        "sharpe": 1.15,
        "sortino": 1.9,
        "annualized_turnover": 1.4,
        "total_transaction_cost": 0.012,
        "beta": None,
        "tracking_error": 0.08,
        "estimated_closes": 0,
    }
    return {
        "composition_id": "fixture",
        "sources": ["Legacy", "Boosting"],
        "start": "2026-01-30",
        "end": "2026-02-27",
        "months": 1,
        "cost_bps": 10.0,
        "lookback": 252,
        "minimum": 63,
        "max_weight": 0.10,
        "mean_shrinkage": 0.75,
        "status_counts": {"max_sharpe": 1},
        "metrics": [
            item | supplied | {"period": period}
            for item in views
            for period in ("Complet", "Avant 2026", "2026")
        ],
        "annual": [item | {"year": 2026, "total_return": 0.075} for item in views],
        "targets": [
            {
                "holding_month": month,
                "ticker": "AAA.US",
                "sources": "Legacy <Boosting>",
                "observations": 252,
                "status": "max_sharpe",
                "equal": 0.125,
                "original": 0.08,
                "sharpe": 0.0,
            }
            for month in ("2026-02-01", "2026-03-01")
        ],
    }


def _snapshot(directory: Path, price: float) -> dict[str, Any]:
    directory.mkdir()
    hashes = {}
    for ticker, name, last in [
        ("AAA.US", "US_Finalprice.parquet", price),
        ("SPY.US", "SP500Price.parquet", 105.0),
    ]:
        pl.DataFrame(
            {
                "ticker": [ticker] * 3,
                "date": ["2026-01-30", "2026-02-02", "2026-02-27"],
                "adjusted_close": [100.0, 102.0, last],
            }
        ).write_parquet(directory / name)
        hashes[name] = sha256_path(directory / name)
    manifest = directory / "snapshot_manifest.json"
    manifest.write_text(json.dumps({"composition_id": "fixture", "output_sha256": hashes}))
    return {"role": "snapshot_manifest", "path": str(manifest), "sha256": sha256_path(manifest)}


def _version_report(tmp_path: Path, name: str, price: float) -> Path:
    directory = tmp_path / name
    snapshot = _snapshot(directory, price)
    names = ["Legacy", "Boosting", "SPY"]
    dates = {"decision_month": "2026-01-01", "holding_month": "2026-02-01"}
    payload = {
        "strategy_order": names,
        "strategies": [{"label": k, "family": "Benchmark" if k == "SPY" else k} for k in names],
        "monthly": [
            dates
            | {
                "strategy": k,
                "net_return": 0.05 if k == "SPY" else price / 100 - 1,
                "transaction_cost": 0.0,
                "turnover": 0.0,
                "n_positions": 1,
            }
            for k in names
        ],
        "holdings": [
            dates
            | {
                "strategy": k,
                "ticker": "AAA.US",
                "target_weight": 1.0,
                "realized_return": price / 100 - 1,
            }
            for k in names[:2]
        ],
        "calendar": {"start": "2026-02-01", "end": "2026-02-01", "months": 1},
        "metric_fields": ["sharpe", "total_return"],
        "lineage": {"composition_id": "fixture", "source_files": [snapshot]},
        "current_portfolio": {"holding_month": "2026-03-01", "holdings": []},
        "portfolio_composer": {"strategy_order": names[:2]},
        "strategy_frontiers": {"strategy_order": names[:2]},
    }
    report = directory / "source.html"
    report.write_text(render_performance_report_html(payload), encoding="utf-8")
    return report


def _with_previous_panel(source: Path) -> None:
    report = source / "backtest_performance_report.html"
    raw = report.read_text(encoding="utf-8")
    page = raw.replace("</head>", "<style>#precedent{display:block}</style></head>", 1)
    report.write_text(
        page.replace("<body>", '<body><aside id="precedent">Archives</aside>', 1), encoding="utf-8"
    )
    manifest = source / "analysis_manifest.json"
    info = json.loads(manifest.read_text())
    info["report"]["sha256"] = sha256_path(report)
    manifest.write_text(json.dumps(info), encoding="utf-8")
    catalog = source / "versions_catalog.json"
    data = json.loads(catalog.read_text())
    data["entries"][0]["report"]["sha256"] = sha256_path(report)
    data["entries"][0]["analysis_manifest"]["sha256"] = sha256_path(manifest)
    catalog.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture()
def source(tmp_path: Path) -> Path:
    current = _version_report(tmp_path, "current", 110.0)
    previous = _version_report(tmp_path, "previous", 120.0)
    directory = tmp_path / "source" / "rapport"
    write_analysis_collection(
        current, archive_reports=[previous], output_dir=directory, generated_at_utc=_TIME
    )
    _with_previous_panel(directory)
    return directory


def test_report_preserves_source_panels_archive_ledgers_and_economic_identity(
    tmp_path: Path, source: Path
) -> None:
    hashes = {path: sha256_path(path) for path in source.rglob("*") if path.is_file()}
    before = load_analysis_collection(source)
    destination = tmp_path / "comparison" / "rapport"
    report = write_selection_report(source, destination, _comparison(), _TIME)
    after = load_analysis_collection(destination)

    assert before.default_version_id == after.default_version_id
    assert before.datasets.keys() == after.datasets.keys()
    for path, digest in hashes.items():
        assert sha256_path(path) == digest
        if path.suffix == ".parquet" or "versions" in path.parts:
            assert sha256_path(destination / path.relative_to(source)) == digest
    full = report.read_text()
    assert '<details id="selection-source">' in full
    assert "#precedent{display:block}" in full and '<aside id="precedent">' in full
    archive = f"archive-{before.metadata['entries'][1]['id']}"
    assert (archive in full) == (archive in (source / report.name).read_text())
    assert '<div id="app">' in full
    light = (destination.parent / "comparaison.html").read_text()
    assert 'href="rapport/backtest_performance_report.html"' in light
    for page in [full, light]:
        assert "17,29 %" in page and "−12,00 %" in page
        assert "7,50 %" in page and "Cible non réalisée" in page
        assert '<option value="0">mars 2026</option>' in page
        assert "Legacy &lt;Boosting&gt;" in page and "Legacy <Boosting>" not in page
        assert page.count('<template id="selection-metrics-') == 12


@pytest.mark.parametrize(
    ("key", "changed"),
    [("composition_id", "other"), ("start", "2026-02-02"), ("end", "2026-03-01")],
)
def test_comparison_rejects_mismatched_inputs_before_writing(
    tmp_path: Path, source: Path, key: str, changed: str
) -> None:
    destination = tmp_path / "comparison" / "rapport"
    with pytest.raises(ValueError, match=key):
        write_selection_report(source, destination, _comparison() | {key: changed}, _TIME)
    assert not destination.exists()


def test_refuse_existing_output_and_missing_live_month(tmp_path: Path, source: Path) -> None:
    destination = tmp_path / "comparison" / "rapport"
    comparison = _comparison()
    comparison["targets"].pop()
    with pytest.raises(ValueError, match="pending"):
        write_selection_report(source, destination, comparison, _TIME)
    destination.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        write_selection_report(source, destination, _comparison(), _TIME)


def test_old_renderer_preserves_newer_embedded_ui_and_rejects_missing_archives(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def old_renderer(payload: dict[str, Any]) -> str:
        pytest.fail("The old renderer must not replace a sealed offline frontend.")

    monkeypatch.setattr(selection_comparison, "render_performance_report_html", old_renderer)
    sealed = (
        b"<head><style>body{color:navy}</style></head><body><aside>Old panel</aside>"
        b'<div id="app"></div><script id="archive-old">compressed</script></body>'
    )
    catalog = {
        "default_version_id": "current",
        "entries": [{"id": "old", "report": {"path": "versions/old/report.html"}}],
    }
    payload = {"analysis": {"offline_versions": ["old"]}}
    page = selection_comparison._render_base(tmp_path, catalog, payload, sealed)
    assert page.count("<aside>Old panel</aside>") == 1
    assert '<script id="archive-old">compressed</script>' in page
    assert page.count("body{color:navy}") == 1
    with pytest.raises(ValueError, match="embedded version"):
        selection_comparison._render_base(
            tmp_path, catalog, payload, sealed.replace(b"archive-old", b"missing")
        )


def test_changed_source_report_is_rejected_before_render(tmp_path: Path, source: Path) -> None:
    destination = tmp_path / "comparison" / "rapport"
    report = source / "backtest_performance_report.html"
    report.write_bytes(report.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        write_selection_report(source, destination, _comparison(), _TIME)
    assert not destination.exists()


def _diversification() -> dict[str, Any]:
    comparison = _comparison()
    names = ("Plafond", "Concentration", "Corrélation brute", "Corrélation active", "Diversifié")
    for section in ("metrics", "annual"):
        comparison[section] += [
            row | {"strategy": name}
            for row in comparison[section]
            if row["strategy"] == "Sharpe"
            for name in names
        ]
    for row in comparison["targets"]:
        row.update(
            status="diversified",
            cap=0.07,
            concentration=0.06,
            raw=0.05,
            active=0.04,
            diversified=0.03,
        )
    comparison["targets"][0]["status"] = "equal_short_history"
    return comparison | {
        "study": "diversification",
        "threshold": 0.6,
        "concentration": 0.25,
        "raw": 0.5,
        "active": 0.5,
        "status_counts": {"equal_short_history": 1},
    }


def test_diversification_distinguishes_the_ceiling_and_each_penalty(
    tmp_path: Path, source: Path
) -> None:
    destination = tmp_path / "study" / "rapport"
    comparison = _diversification() | {"max_weight": 0.12}
    full = write_selection_report(source, destination, comparison, _TIME)
    assert len(load_analysis_collection(destination).datasets) == 2
    for report in (full, destination.parent / "comparaison.html"):
        page = report.read_text(encoding="utf-8")
        assert "trois façons" not in page
        assert "de 12,00 % par action" in page
        assert "Le poids est plafonné à 12,00 %" in page
        assert "60,00 %" in page and "0,25" in page and "0,50" in page
        assert "Poids égaux pour historique court (1)" in page
        assert "Sharpe maximal (0)" not in page
        assert "Cible non réalisée" in page
        assert page.count('<tr class="focus"><th scope="row">Diversifié</th>') == 12
        history = page.split('id="selection-annual-0-0">')[1].split("</template>")[0]
        assert history.count("<td>7,50 %</td>") == 10
        assert all(
            f'<th scope="col">{name}</th>' in history
            for name in ("Corrélation brute", "Corrélation active", "Plafond", "Concentration")
        )
        basket = page.split('id="selection-basket-0">')[1].split("</template>")[0]
        for percent in ("3,00", "4,00", "5,00", "6,00", "7,00", "8,00", "12,50", "0,00"):
            assert f"<td>{percent} %</td>" in basket


@pytest.mark.parametrize("section", ["metrics", "annual"])
def test_diversification_rejects_missing_control(
    section: str, tmp_path: Path, source: Path
) -> None:
    comparison = _diversification()
    comparison[section].pop()
    destination = tmp_path / "study" / "rapport"
    with pytest.raises(ValueError, match="weighting"):
        write_selection_report(source, destination, comparison, _TIME)
    assert not destination.exists()


def test_risk_diagnostics_distinguish_eligible_and_short_months(
    tmp_path: Path, source: Path
) -> None:
    comparison = _diversification()
    comparison["risk"] = [
        dict(
            strategy="Diversifié",
            max_weight=0.1,
            hhi=0.075,
            effective_count=13.4,
            raw_exposure=0.012,
            active_exposure=0.006,
            pair_months=1,
        )
    ]
    report = write_selection_report(source, tmp_path / "study" / "rapport", comparison, _TIME)
    page = report.read_text(encoding="utf-8")
    assert "Concentration et corrélations à la décision" in page
    assert "13,40" in page and "1 mois suffisamment documentés" in page
