"""Reproduce the sequence comparison from one immutable common replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance import capture_runtime_provenance, reserve_run_directory
from alpharank.governance_contracts.common import atomic_replace_json, sha256_path
from alpharank.portfolio.artifacts import write_common_portfolio_artifacts
from alpharank.portfolio.lineage import load_manifest
from alpharank.replay.experiments.rank_match import INTENT_COLUMNS, match_legacy_rank_intents
from alpharank.replay.experiments.sequence_research.execution import (
    evaluate_rank_sequence_experiment,
)
from alpharank.replay.experiments.sequence_research.panel import (
    CHANNELS,
    HORIZON,
    KEY,
    LOOKBACK,
    build_identified_targets,
    build_market_sequences,
    canonical_candidate_keys,
)
from alpharank.replay.experiments.sequence_research.walk_forward import (
    FIRST_OOS_MONTH,
    FIRST_TRAIN_MONTH,
    MODELS,
    SEED,
    train_walk_forward,
)
from alpharank.replay.sector_allocation import attach_point_in_time_sector_classifications

LAST_HOLDING_MONTH = date(2026, 9, 1)
ENTRYPOINT = "scripts/experiments/portfolio/run_sequence_research.py"
STUDY_PATH = "src/alpharank/replay/experiments/sequence_research"


@dataclass(frozen=True, slots=True)
class SequenceStudyConfig:
    """Explicit local source packages and a new destination for a research run."""

    common_dir: Path
    sector_release_dir: Path
    output_dir: Path
    project_root: Path
    command_argv: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StudySources:
    snapshot_dir: Path
    composition_id: str
    exclusions: list[str]
    paths: dict[str, Path]
    hashes: dict[str, str]


def _verified(path: Path, expected: str) -> Path:
    if sha256_path(path) != expected:
        raise ValueError(f"Sealed source hash differs for {path.name}.")
    return path


def read_sources(config: SequenceStudyConfig) -> StudySources:
    """Validate the transitive source hashes used for training and replay."""
    manifest_path = config.common_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    if not manifest["comparison_eligible"] or not manifest["lineage_check"]["passed"]:
        raise ValueError("A sealed comparable common source is required.")
    if date.fromisoformat(manifest["calendar"]["end_holding_month"]) != LAST_HOLDING_MONTH:
        raise ValueError("Source replay ends outside the locked research calendar.")
    paths = _common_source_paths(config.common_dir, manifest)
    legacy = paths["legacy_run_manifest"].parent
    snapshot = legacy / "input_snapshot"
    paths["snapshot_manifest"] = snapshot / "snapshot_manifest.json"
    snap = load_manifest(paths["snapshot_manifest"])
    paths["sector_manifest"] = config.sector_release_dir / "manifest.json"
    sector = load_manifest(paths["sector_manifest"])
    paths["sector_history"] = _verified(
        config.sector_release_dir / "sector_history.parquet",
        sector["files"]["sector_history.parquet"]["sha256"],
    )
    for role, name in (
        ("asset_prices", "US_Finalprice.parquet"),
        ("benchmark_prices", "SP500Price.parquet"),
        ("constituents", "SP500_Constituents.csv"),
    ):
        paths[role] = _verified(snapshot / name, snap["output_sha256"][name])
    return StudySources(
        snapshot,
        snap["composition_id"],
        manifest["ticker_exclusion_check"]["left_excluded_tickers"],
        paths,
        {role: sha256_path(path) for role, path in paths.items()},
    )


def _common_source_paths(directory: Path, manifest: dict[str, Any]) -> dict[str, Path]:
    sources = manifest["sources"]
    artifacts = manifest["artifacts"]
    paths = {"common_manifest": directory / "manifest.json"}
    for role in ("legacy_run_manifest", "boosting_manifest", "boosting_predictions"):
        paths[role] = _verified(Path(sources[role]["path"]), sources[role]["sha256"])
    for role, name in (
        ("holdings", "comparison_common_holdings.parquet"),
        ("terminal_entry_journal", "terminal_entry_journal.parquet"),
    ):
        paths[role] = _verified(directory / name, artifacts[role]["sha256"])
    return paths


def run_sequence_research(config: SequenceStudyConfig) -> dict[str, Any]:
    """Train and score every arm, then replay on the strict common execution engine."""
    source = read_sources(config)
    destination = reserve_run_directory(config.output_dir)
    provenance = _record_provenance(config, source, destination)
    prices = pl.read_parquet(source.paths["asset_prices"])
    spy = pl.read_parquet(source.paths["benchmark_prices"]).filter(pl.col("ticker") == "SPY.US")
    archived = pl.read_parquet(source.paths["boosting_predictions"])
    legacy = _legacy_orders(source.paths["holdings"])
    candidates = _matched_candidates(source, prices, legacy, archived)
    panel = build_market_sequences(candidates, prices, spy)
    targets = build_identified_targets(panel.metadata, prices, spy)
    _write_table(destination, "training_target_ledger", targets)
    _write_table(destination, "candidate_keys", panel.metadata.drop("row_id"))
    fit = train_walk_forward(panel, targets)
    _write_table(destination, "scores", fit.scores)
    _write_table(destination, "folds", fit.folds)
    _write_table(destination, "prediction_metrics", fit.metrics)
    intents = _comparison_intents(source, legacy, archived, fit.scores)
    _write_table(destination, "frozen_orders", intents)
    execution = evaluate_rank_sequence_experiment(
        intents,
        source.snapshot_dir,
        destination / "strict_execution",
        composition_id=source.composition_id,
        holding_months=legacy["holding_month"].unique().sort().to_list(),
    )
    if execution.holdings is not None and execution.monthly is not None:
        write_common_portfolio_artifacts(
            output_dir=destination, holdings=execution.holdings, monthly_returns=execution.monthly
        )
    if execution.attribution is not None:
        _write_table(destination, "position_return_attribution", execution.attribution)
    manifest = {
        "schema_version": 1,
        "status": execution.status,
        "publication_eligible": False,
        "composition_id": source.composition_id,
        "inputs": source.hashes,
        "runtime_provenance": provenance,
        "training_status_counts": targets["target_status_h6"].value_counts().to_dicts(),
        "score_rows": fit.scores.height,
        "ordered_positions": intents.height,
        "files": {
            path.relative_to(destination).as_posix(): sha256_path(path)
            for path in sorted(destination.rglob("*"))
            if path.is_file()
        },
    }
    atomic_replace_json(destination / "manifest.json", manifest)
    return manifest


def _record_provenance(
    config: SequenceStudyConfig, source: StudySources, destination: Path
) -> dict[str, Any]:
    return capture_runtime_provenance(
        entrypoint=ENTRYPOINT,
        project_root=config.project_root,
        command_argv=config.command_argv,
        resolved_config={
            "models": MODELS,
            "feature_policy": "market_prices_only_v1",
            "channels": CHANNELS,
            "lookback_sessions": LOOKBACK,
            "target_horizon_months": HORIZON,
            "target_policy": "identified_top_decile_exact_close",
            "first_train_month": FIRST_TRAIN_MONTH.isoformat(),
            "first_oos_month": FIRST_OOS_MONTH.isoformat(),
            "last_holding_month": LAST_HOLDING_MONTH.isoformat(),
            "execution": "rebalance_open_to_rebalance_open_v1",
        },
        seeds={"base_seed": SEED},
        data_identifiers={"composition_id": source.composition_id, "sha256": source.hashes},
        critical_files=(
            ENTRYPOINT,
            "pyproject.toml",
            "src/alpharank/multihorizon/splits.py",
            "src/alpharank/replay/experiments/rank_match.py",
            "src/alpharank/portfolio/opening_orders.py",
            "src/alpharank/portfolio/simulation.py",
            "src/alpharank/replay/sector_allocation.py",
            "src/alpharank/data/price_eligibility.py",
            *(
                f"{STUDY_PATH}/{name}.py"
                for name in ("estimators", "execution", "panel", "study", "walk_forward")
            ),
        ),
        patch_path=destination / "runtime_git_patch.json",
    )


def _legacy_orders(path: Path) -> pl.DataFrame:
    start = date(FIRST_OOS_MONTH.year, FIRST_OOS_MONTH.month + 1, 1)
    return (
        pl.read_parquet(path)
        .filter(
            (pl.col("strategy") == "Legacy")
            & pl.col("holding_month").is_between(start, LAST_HOLDING_MONTH)
        )
        .select(INTENT_COLUMNS)
    )


def _matched_candidates(
    source: StudySources,
    prices: pl.DataFrame,
    legacy: pl.DataFrame,
    archived: pl.DataFrame,
) -> pl.DataFrame:
    end = legacy["decision_month"].max()
    if not isinstance(end, date):
        raise ValueError("The fixed Legacy reference calendar is absent.")
    keys = canonical_candidate_keys(
        prices,
        pl.read_csv(source.paths["constituents"]),
        excluded_tickers=source.exclusions,
        from_month=FIRST_TRAIN_MONTH,
        through_month=end,
    )
    oos = keys.filter(pl.col("decision_month") >= FIRST_OOS_MONTH)
    frozen = (
        archived.filter(pl.col("decision_month").is_between(FIRST_OOS_MONTH, end))
        .select(KEY)
        .sort(KEY)
    )
    if not oos.equals(frozen):
        extra = oos.join(frozen, on=KEY, how="anti").height
        missing = frozen.join(oos, on=KEY, how="anti").height
        raise ValueError(f"Rebuilt price membership differs from sealed H6: +{extra}, -{missing}.")
    return keys


def _comparison_intents(
    source: StudySources,
    legacy: pl.DataFrame,
    archived: pl.DataFrame,
    scores: pl.DataFrame,
) -> pl.DataFrame:
    cutoff_table = scores.select("decision_month", "decision_at").unique()
    history = pl.read_parquet(source.paths["sector_history"])
    blocks = pl.read_parquet(source.paths["terminal_entry_journal"]).select(KEY)
    eligible = scores.join(blocks, on=KEY, how="anti")
    archived_eligible = archived.join(
        cutoff_table.select("decision_month"), on="decision_month", how="semi"
    ).join(blocks, on=KEY, how="anti")
    sectors = attach_point_in_time_sector_classifications(
        eligible.select(KEY).unique(), history, cutoff_table
    ).select(*KEY, "Sector", "decision_at")
    reference = legacy.join(
        sectors.rename({"Sector": "sector"}), on=KEY, how="left", validate="1:1"
    )
    parts = [
        reference.with_columns(
            pl.col("decision_at").alias("feature_max_asof_at"),
            pl.col("decision_at").alias("signal_cutoff_at"),
        ).drop("decision_at")
    ]
    comparisons = [("Boosting H6 archive", archived_eligible.select(*KEY, "score"))]
    comparisons.extend(
        (str(arm["model"][0]), arm.select(*KEY, "score"))
        for arm in eligible.partition_by("model", maintain_order=True)
    )
    for strategy, arm in comparisons:
        positions = match_legacy_rank_intents(
            legacy, arm.join(sectors, on=KEY, validate="1:1"), strategy=strategy
        )
        parts.append(
            positions.join(cutoff_table, on="decision_month", validate="m:1")
            .with_columns(
                pl.col("decision_at").alias("feature_max_asof_at"),
                pl.col("decision_at").alias("signal_cutoff_at"),
            )
            .drop("decision_at")
        )
    return pl.concat(parts, how="diagonal_relaxed").sort(["strategy", *KEY])


def _write_table(directory: Path, name: str, table: pl.DataFrame) -> None:
    table.write_parquet(directory / f"{name}.parquet")
