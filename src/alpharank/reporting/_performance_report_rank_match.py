"""Load and render the sealed historical rank-match supplement."""

from __future__ import annotations

import json
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio.contracts import validate_holdings, validate_monthly_returns
from alpharank.portfolio.daily import build_monthly_reference_ledger
from alpharank.reporting._performance_report_html import render_performance_report_html
from alpharank.reporting.strategy_analysis.dataset import AnalysisDataset
from alpharank.reporting.strategy_analysis.report import _write_ledgers, _write_manifests
from alpharank.reporting.strategy_analysis.service import AnalysisQuery, query_analysis
from alpharank.reporting.strategy_analysis.versions import backtest_version

RANK_MATCH_SOURCE_STRATEGY = "Boosting | Legacy sector weights"
RANK_MATCH_LABEL = "Boosting · Poids Legacy par secteur"


def append_rank_match_report_data(
    package_dir: Path,
    source_paths: dict[str, Path],
    composition_id: str | None,
    common_holdings: pl.DataFrame,
    common_monthly: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Validate the supplement and attach its historical series and source paths."""
    root = package_dir.resolve()
    paths = {
        "rank_match_manifest": root / "manifest.json",
        "rank_match_holdings": root / "rank_match_holdings.parquet",
        "rank_match_monthly": root / "rank_match_monthly.parquet",
    }
    manifest = json.loads(paths["rank_match_manifest"].read_text(encoding="utf-8"))
    if (
        not composition_id
        or not isinstance(manifest, dict)
        or manifest.get("composition_id") != composition_id
    ):
        raise ValueError("Rank-match composition differs from the report snapshot.")
    if manifest.get("timing_policy") != "legacy_month_only":
        raise ValueError("Rank-match requires the archived monthly timing policy.")
    _validate_matching_sources(source_paths, manifest.get("inputs"))
    _attach_verified_files(paths, root, manifest.get("files"))

    holdings = pl.read_parquet(paths["rank_match_holdings"])
    monthly = pl.read_parquet(paths["rank_match_monthly"])
    validate_holdings(holdings)
    validate_monthly_returns(monthly)
    if holdings.filter(~pl.col("realized_return").is_finite().fill_null(False)).height:
        raise ValueError("Rank-match package contains an unvalued historical holding.")
    for frame in (holdings, monthly):
        if set(frame["strategy"].unique().to_list()) != {RANK_MATCH_SOURCE_STRATEGY}:
            raise ValueError("Rank-match package must contain only the historical challenger.")
    keys = ["decision_month", "holding_month"]
    reference = common_monthly.filter(pl.col("strategy") == "Legacy")
    if not monthly.select(keys).sort(keys).equals(
        reference.select(keys).sort(keys)
    ) or not holdings.select(keys).unique().sort(keys).equals(monthly.select(keys).sort(keys)):
        raise ValueError("Rank-match holdings and returns must cover the archived Legacy calendar.")
    benchmark = monthly.select(*keys, "benchmark_return").join(
        reference.select(*keys, "benchmark_return"),
        on=keys,
        suffix="_reference",
        validate="1:1",
    )
    if benchmark.filter(
        (pl.col("benchmark_return") - pl.col("benchmark_return_reference")).abs() > 1e-12
    ).height:
        raise ValueError("Rank-match benchmark differs from the archived Legacy benchmark.")
    source_paths.update(paths)
    return (
        pl.concat([common_holdings, holdings], how="diagonal_relaxed"),
        pl.concat([common_monthly, monthly], how="diagonal_relaxed"),
    )


def _validate_matching_sources(source_paths: dict[str, Path], inputs: Any) -> None:
    for role in ("common_holdings", "common_monthly"):
        _require_hash(source_paths[role], inputs, role)
    matching_paths = {
        "common_manifest": source_paths["common_manifest"],
        "snapshot_manifest": source_paths["snapshot_manifest"],
        "market_prices": source_paths["snapshot_manifest"].parent / "SP500Price.parquet",
        "legacy_manifest": source_paths["legacy_holdings"].parent / "data_input_manifest.json",
    } | {
        role: source_paths[source_role]
        for role, source_role in {
            "sector_manifest": "sector_release_manifest",
            "sector_history": "sector_history",
        }.items()
        if source_role in source_paths
    }
    for role, path in matching_paths.items():
        if role in inputs:
            _require_hash(path, inputs, role)


def _attach_verified_files(paths: dict[str, Path], root: Path, files: Any) -> None:
    for role in ("rank_match_holdings", "rank_match_monthly"):
        _require_hash(paths[role], files, paths[role].name)
    for role in ("rank_match_substitutions", "rank_match_monthly_effects", "rank_match_bootstrap"):
        filename = role + ".parquet"
        if filename in files:
            path = root / filename
            _require_hash(path, files, filename)
            paths[role] = path


def _require_hash(path: Path, records: Any, key: str) -> None:
    if not isinstance(records, dict) or records.get(key) != sha256_path(path):
        raise ValueError(f"Rank-match source hash mismatch for {key!r}.")


def write_rank_match_report(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    generated_at_utc: datetime,
    snapshot_manifest: Path,
    benchmark_strategy: str,
) -> dict[str, Path]:
    """Keep the shared analysis UI active with one sealed monthly source."""
    report = output_dir / "backtest_performance_report.html"
    if report.exists() or (output_dir / "analysis_manifest.json").exists():
        raise ValueError(f"Refusing to overwrite an archived analysis report: {output_dir}")
    dataset = _monthly_dataset(payload, snapshot_manifest, benchmark_strategy)
    source = dataset.sources["monthly_reference"]
    initial = query_analysis(
        dataset,
        AnalysisQuery(
            date.fromisoformat(source["min_date"]),
            date.fromisoformat(source["max_date"]),
            source="monthly_reference",
        ),
    )
    version = backtest_version(dataset)
    payload["analysis"] = {
        "schema_version": 1,
        "endpoint": "/api/analysis",
        "default_source": "monthly_reference",
        "default_start": source["min_date"],
        "default_end": source["max_date"],
        "selected_strategies": ["Legacy · Frequency", RANK_MATCH_LABEL],
        "sources": dataset.sources,
        "versions": {
            "current_version_id": version["id"],
            "default_version_id": version["id"],
            "entries": [version],
        },
        "initial_view": initial,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    ledgers = _write_ledgers(dataset, output_dir)
    report.write_text(render_performance_report_html(payload), encoding="utf-8")
    analysis_manifest, manifest = _write_manifests(
        dataset, report, ledgers, generated_at_utc, source_report=None
    )
    return {"report": report, "manifest": manifest, "analysis_manifest": analysis_manifest}


def _monthly_dataset(
    payload: dict[str, Any],
    snapshot_manifest: Path,
    benchmark_strategy: str,
) -> AnalysisDataset:
    manifest = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    prices = snapshot_manifest.parent / "SP500Price.parquet"
    _require_hash(prices, manifest.get("output_sha256"), prices.name)
    benchmark_sessions = (
        pl.read_parquet(prices, columns=["ticker", "date"])
        .filter(pl.col("ticker") == "SPY.US")
        .select(
            pl.col("date").cast(pl.String).str.to_date("%Y-%m-%d").alias("valuation_date"),
            pl.lit(benchmark_strategy).alias("strategy"),
        )
    )
    monthly = pl.DataFrame(payload["monthly"], infer_schema_length=None).with_columns(
        pl.col("holding_month").str.to_date()
    )
    ledger = build_monthly_reference_ledger(
        monthly, benchmark_sessions, benchmark_strategy=benchmark_strategy
    )
    end = date.fromisoformat(payload["calendar"]["end"])
    return AnalysisDataset(
        payload,
        {"monthly_reference": ledger},
        {
            "monthly_reference": {
                "label": "Historique mensuel scellé",
                "min_date": payload["calendar"]["start"],
                "max_date": end.replace(day=monthrange(end.year, end.month)[1]).isoformat(),
                "last_close": str(ledger["valuation_date"].max()),
                "SP500Price.parquet_sha256": manifest["output_sha256"][prices.name],
                "warning": "Rendements mensuels archivés après frais, avec les marques terminales "
                "de l’archive. Le risque est mesuré aux fins de mois. Convention "
                "mensuelle historique, hors exécution stricte d’ouverture à ouverture.",
            }
        },
        benchmark_strategy,
    )
