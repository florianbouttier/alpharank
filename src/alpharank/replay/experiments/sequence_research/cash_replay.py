"""Replay the sealed price-only experiment with cash for unfilled new positions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance import capture_runtime_provenance, reserve_run_directory
from alpharank.governance_contracts.common import atomic_replace_json, sha256_path
from alpharank.multihorizon.confirmation import paired_block_bootstrap
from alpharank.portfolio.allocation import CASH_WEIGHT_KEY
from alpharank.portfolio.artifacts import write_common_portfolio_artifacts
from alpharank.portfolio.contracts import REBALANCE_OPEN_POLICY_ID
from alpharank.portfolio.lineage import load_manifest
from alpharank.replay.common import standard_v2_cost_model
from alpharank.replay.experiments.sequence_research.execution import (
    freeze_sequence_intents,
    simulate_sequence_holdings,
    value_executed_intents,
)
from alpharank.replay.experiments.sequence_research.study import SequenceStudyConfig, read_sources
from alpharank.replay.experiments.sequence_research.terminal_settlements import (
    EXIT_KEY,
    SETTLEMENT_POLICY,
    resolve_terminal_exits,
)

CASH_POLICY = "unfilled_new_positions_cash_v1"
ENTRYPOINT = "scripts/experiments/portfolio/run_sequence_cash_replay.py"
BOOTSTRAP_SEED = 42
MONTH_KEY = ["strategy", "decision_month", "holding_month"]
ORDER_KEY = [*MONTH_KEY, "ticker"]
_SEALED_FILES = (
    "frozen_orders.parquet",
    "strict_execution/opening_execution_journal.parquet",
    "strict_execution/rebalance_valuation_journal.parquet",
    "strict_execution/sequence_execution_receipt.json",
)


@dataclass(frozen=True, slots=True)
class CashReplayResult:
    holdings: pl.DataFrame
    monthly: pl.DataFrame
    snapshot_manifest: Path
    evidence: Path


def run_sequence_cash_replay(
    config: SequenceStudyConfig, *, sealed_study: Path, settlement_config: Path
) -> CashReplayResult:
    """Verify the frozen input lineage, apply the scenario and write common artifacts."""
    source = read_sources(config)
    sealed_manifest = sealed_study / "manifest.json"
    manifest = load_manifest(sealed_manifest)
    if (
        manifest["inputs"] != source.hashes
        or manifest["composition_id"] != source.composition_id
        or manifest["runtime_provenance"]["resolved_config"]["feature_policy"]
        != "market_prices_only_v1"
    ):
        raise ValueError("The replay requires frozen price-only orders on these same sources.")
    bound_files = _verify_sealed_files(sealed_study, manifest)
    frozen, opening, strict_exits = (
        pl.read_parquet(sealed_study / name) for name in _SEALED_FILES[:3]
    )
    receipt = load_manifest(sealed_study / _SEALED_FILES[3])
    holding_months = [date.fromisoformat(month) for month in receipt["holding_months"]]
    frozen = freeze_sequence_intents(frozen, holding_months)
    _verify_order_keys(frozen, opening, strict_exits)
    prices = pl.read_parquet(
        source.paths["asset_prices"], columns=["ticker", "date", "open", "volume"]
    )
    settled, settlement_ledger = resolve_terminal_exits(
        strict_exits, prices, settlement_config, composition_id=source.composition_id
    )
    holdings, refused = value_cash_scenario(frozen, opening, settled, settlement_ledger)
    monthly, attribution = simulate_sequence_holdings(holdings)
    if monthly.height != (frozen["strategy"].n_unique() + 1) * len(receipt["holding_months"]):
        raise ValueError("The scenario must preserve the full calendar for all arms and SPY.")

    destination = reserve_run_directory(config.output_dir)
    provenance = _record_provenance(
        config,
        destination,
        source.hashes,
        settlement_config,
        manifest["runtime_provenance"]["seeds"],
    )
    refused.write_parquet(destination / "unfilled_cash_orders.parquet")
    settlement_ledger.write_parquet(destination / "terminal_settlement_ledger.parquet")
    attribution.write_parquet(destination / "position_return_attribution.parquet")
    _paired_legacy_intervals(monthly).write_parquet(destination / "paired_legacy_bootstrap.parquet")
    write_common_portfolio_artifacts(
        output_dir=destination,
        holdings=holdings,
        monthly_returns=monthly,
        return_contract="(1 - transaction_cost) * (1 + gross_return) - 1 = net_return",
    )
    evidence = destination / "manifest.json"
    atomic_replace_json(
        evidence,
        {
            "schema_version": 1,
            "status": "complete_research_scenario",
            "strict_status": receipt["status"],
            "publication_eligible": False,
            "composition_id": source.composition_id,
            "holding_return_policy": REBALANCE_OPEN_POLICY_ID,
            "cash_policy": CASH_POLICY,
            "settlement_policy": SETTLEMENT_POLICY,
            "cost_scenario_id": standard_v2_cost_model().scenario_id,
            "holding_months": receipt["holding_months"],
            "unfilled_orders": refused.height,
            "terminal_scenario_exits": strict_exits.filter(
                pl.col("valuation_status") == "exit_quote_unavailable"
            ).height,
            "frozen_study_manifest_sha256": sha256_path(sealed_manifest),
            "frozen_study_files": bound_files,
            "settlement_config_sha256": sha256_path(settlement_config),
            "inputs": source.hashes,
            "runtime_provenance": provenance,
            "files": {path.name: sha256_path(path) for path in sorted(destination.iterdir())},
        },
    )
    return CashReplayResult(holdings, monthly, source.paths["snapshot_manifest"], evidence)


def _verify_sealed_files(root: Path, manifest: dict[str, Any]) -> dict[str, str]:
    checksums = {name: sha256_path(root / name) for name in _SEALED_FILES}
    if any(digest != manifest["files"].get(name) for name, digest in checksums.items()):
        raise ValueError("Frozen orders or strict execution evidence failed their sealed hashes.")
    return checksums


def _verify_order_keys(frozen: pl.DataFrame, openings: pl.DataFrame, exits: pl.DataFrame) -> None:
    order_weights = [*ORDER_KEY, "target_weight"]
    keys = frozen.select(order_weights).sort(ORDER_KEY)
    for journal in (openings, exits):
        if not keys.equals(journal.select(order_weights).sort(ORDER_KEY)):
            raise ValueError("Strict execution evidence does not reconcile to the frozen orders.")


def value_cash_scenario(
    frozen: pl.DataFrame,
    openings: pl.DataFrame,
    exits: pl.DataFrame,
    settlement_ledger: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Value confirmed fills and put only unfilled new targets into residual cash."""
    invested = pl.col("execution_status") == "opening_quote_observed"
    observed_openings = openings.filter(invested)
    refused = exits.filter(~invested)
    if refused.filter(
        ~pl.col("execution_status").is_in(
            ["opening_quote_unavailable", "known_pre_open_suspension"]
        )
        | ~pl.col("benchmark_open_usable").fill_null(False)
        | ~pl.col("benchmark_adjusted_exit").is_finite().fill_null(False)
        | (pl.col("benchmark_adjusted_exit") <= 0)
    ).height:
        raise ValueError("An unfilled-order cash scenario requires an observed SPY interval.")
    holdings = value_executed_intents(frozen, observed_openings, exits.filter(invested))
    if holdings.height != observed_openings.height:
        raise ValueError("An invested position still lacks a defensible terminal or observed mark.")
    _reject_held_refusals(holdings, refused)
    holdings = holdings.join(
        exits.select(*ORDER_KEY, "exit_date"), on=ORDER_KEY, validate="1:1"
    ).join(
        settlement_ledger.select(*EXIT_KEY, "scenario_basis"),
        on=EXIT_KEY,
        how="left",
        validate="m:1",
    )
    holdings = holdings.with_columns(
        pl.when(pl.col("scenario_basis").is_not_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("realized_return"))
        .alias("observed_return"),
        pl.coalesce("scenario_basis", "return_resolution_reason").alias("return_resolution_reason"),
        pl.when(pl.col("scenario_basis").is_not_null())
        .then(pl.lit("research_terminal_overlay"))
        .otherwise(pl.col("manual_review_status"))
        .alias("manual_review_status"),
    )
    cash = _cash_positions(refused)
    journal = refused.select(
        *ORDER_KEY,
        "target_weight",
        "execution_status",
        "scheduled_open_at",
        pl.lit(0.0).alias("executed_weight"),
        pl.lit(None, dtype=pl.Float64).alias("observed_return"),
        pl.lit(0.0).alias("cash_return"),
        pl.lit(CASH_POLICY).alias("scenario_policy"),
    ).sort(ORDER_KEY)
    return pl.concat([holdings, cash], how="diagonal_relaxed").sort(ORDER_KEY), journal


def _reject_held_refusals(holdings: pl.DataFrame, refused: pl.DataFrame) -> None:
    prior = holdings.select(
        "strategy",
        pl.col("holding_month").dt.offset_by("1mo"),
        pl.col("ending_ticker").alias("ticker"),
    ).unique()
    if refused.join(prior, on=["strategy", "holding_month", "ticker"], how="semi").height:
        raise ValueError(
            "A previously held security cannot be converted into cash by a missing opening."
        )


def _cash_positions(refused: pl.DataFrame) -> pl.DataFrame:
    return (
        refused.group_by(MONTH_KEY)
        .agg(
            pl.col("target_weight").sum(),
            ((pl.col("benchmark_adjusted_exit") / pl.col("benchmark_adjusted_open")) - 1)
            .first()
            .alias("benchmark_return"),
            pl.col("exit_at").first().alias("holding_return_end_at"),
            pl.col("signal_cutoff_at").first(),
        )
        .with_columns(
            pl.lit(CASH_WEIGHT_KEY).alias("ticker"),
            pl.lit(CASH_WEIGHT_KEY).alias("ending_ticker"),
            pl.lit(0.0).alias("realized_return"),
            pl.lit(REBALANCE_OPEN_POLICY_ID).alias("execution_policy_id"),
            pl.lit(CASH_POLICY).alias("return_resolution"),
        )
    )


def _paired_legacy_intervals(monthly: pl.DataFrame) -> pl.DataFrame:
    legacy = monthly.filter(pl.col("strategy") == "Legacy").select(
        "holding_month", pl.col("net_return").alias("legacy_net_return")
    )
    challengers = monthly.filter(~pl.col("strategy").is_in(["Legacy", "SPY"]))
    comparisons = []
    for arm in challengers.partition_by("strategy", maintain_order=True):
        paired = arm.join(legacy, on="holding_month", validate="1:1").sort("holding_month")
        if paired.height != legacy.height:
            raise ValueError("Every challenger requires the same months as Legacy.")
        comparisons.append(
            paired_block_bootstrap(
                paired, comparator_columns={"Legacy": "legacy_net_return"}, seed=BOOTSTRAP_SEED
            ).with_columns(pl.lit(arm["strategy"][0]).alias("strategy"))
        )
    return pl.concat(comparisons).sort("strategy")


def _record_provenance(
    config: SequenceStudyConfig,
    destination: Path,
    inputs: dict[str, str],
    settlement_config: Path,
    frozen_model_seeds: dict[str, int],
) -> dict[str, Any]:
    research = Path(__file__).parent.relative_to(config.project_root)
    return capture_runtime_provenance(
        entrypoint=ENTRYPOINT,
        project_root=config.project_root,
        command_argv=config.command_argv,
        resolved_config={
            "cash_policy": CASH_POLICY,
            "settlement_policy": SETTLEMENT_POLICY,
            "settlement_config": str(settlement_config),
        },
        seeds={**frozen_model_seeds, "replay_bootstrap_seed": BOOTSTRAP_SEED},
        data_identifiers={"sha256": inputs},
        critical_files=(
            ENTRYPOINT,
            "pyproject.toml",
            "src/alpharank/multihorizon/confirmation.py",
            "src/alpharank/reporting/frozen_order_research.py",
            "src/alpharank/reporting/performance_report.py",
            "src/alpharank/reporting/strategy_analysis/report.py",
            "src/alpharank/reporting/analysis_ui/client.bundle.js",
            *(
                str(research / name)
                for name in (
                    "cash_replay.py",
                    "execution.py",
                    "terminal_settlements.py",
                    "study.py",
                )
            ),
            *(
                f"src/alpharank/portfolio/{name}.py"
                for name in (
                    "allocation",
                    "attribution",
                    "contracts",
                    "costs",
                    "opening_orders",
                    "simulation",
                )
            ),
        ),
        patch_path=destination / "runtime_git_patch.json",
    )
