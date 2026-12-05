"""Render the METH-025 frozen-order scenario with the common report engine."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio.allocation import CASH_WEIGHT_KEY
from alpharank.portfolio.contracts import (
    REBALANCE_OPEN_POLICY_ID,
    validate_holdings,
    validate_monthly_returns,
)
from alpharank.reporting.performance_report import (
    BENCHMARK_STRATEGY,
    REPORT_SCHEMA_VERSION,
    StrategySpec,
    _holding_rows,
    _report_analysis,
    _report_lineage,
)
from alpharank.reporting.strategy_analysis.report import write_monthly_reference_report

_STRATEGIES = (
    StrategySpec("Legacy · Frequency", "frozen_orders", "Legacy", "Legacy", "Recherche", "#40588f"),
    StrategySpec(
        "Boosting · H6 archivé",
        "frozen_orders",
        "Boosting H6 archive",
        "Boosting",
        "Recherche",
        "#1c7182",
    ),
    StrategySpec("Ridge", "frozen_orders", "ridge", "Séquences", "Recherche", "#7754ad"),
    StrategySpec("CNN 1D", "frozen_orders", "cnn", "Séquences", "Recherche", "#a35236"),
    StrategySpec("LSTM", "frozen_orders", "lstm", "Séquences", "Recherche", "#436e54"),
    StrategySpec(BENCHMARK_STRATEGY, "opening_prices", "SPY", "Benchmark", "Référence", "#777d87"),
)
_SEQUENCE_LABELS = ("Ridge", "CNN 1D", "LSTM")
_MONTH_KEYS = ("strategy", "decision_month", "holding_month")
_VALUATION_POLICY = "frozen_orders_cash_and_documented_exit_scenario"
_CASH_LABEL = "Liquidités USD"
_WARNING = (
    "Scénario de recherche avec des valorisations terminales estimées. Les achats refusés restent en "
    "liquidités non rémunérées. Les rendements nets suivent les ouvertures de rééquilibrage. Les dates "
    "de fin de mois repèrent les périodes du graphique. La volatilité et le drawdown sont mesurés "
    "sur ces observations mensuelles."
)


def write_frozen_order_research_report(
    *,
    monthly: pl.DataFrame,
    holdings: pl.DataFrame,
    snapshot_manifest: Path,
    evidence: Path,
    output_dir: Path,
    source_files: Mapping[str, Path] | None = None,
    generated_at_utc: datetime | None = None,
) -> dict[str, Path]:
    """Render the already valued common-engine ledgers and their captured evidence."""
    generated_at = generated_at_utc or datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        raise ValueError("Report generation time must include a timezone.")
    manifest, lineage = _verify_sources(
        monthly, holdings, snapshot_manifest, evidence, source_files
    )
    payload = _report_payload(monthly, holdings, manifest, lineage, generated_at)
    return write_monthly_reference_report(
        payload,
        output_dir=output_dir,
        generated_at_utc=generated_at,
        snapshot_manifest=snapshot_manifest,
        benchmark_strategy=BENCHMARK_STRATEGY,
        selected_strategies=payload["strategy_order"],
        label="Ordres figés · Rendements mensuels estimés",
        warning=_WARNING,
        valuation_policy=_VALUATION_POLICY,
    )


def _verify_sources(
    monthly: pl.DataFrame,
    holdings: pl.DataFrame,
    snapshot_manifest: Path,
    evidence: Path,
    source_files: Mapping[str, Path] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(evidence.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    if (
        not snapshot.get("composition_id")
        or snapshot["composition_id"] != manifest.get("composition_id")
        or sha256_path(snapshot_manifest) != manifest.get("inputs", {}).get("snapshot_manifest")
    ):
        raise ValueError("Frozen-order evidence differs from the report snapshot.")
    if manifest.get("status") != "complete_research_scenario":
        raise ValueError("Frozen-order report requires a complete research scenario.")
    _validate_comparison(monthly, holdings)
    paths = dict(source_files or {}) | {
        "common_manifest": evidence,
        "snapshot_manifest": snapshot_manifest,
    }
    for role, name in (
        ("common_monthly", "portfolio_common_monthly.parquet"),
        ("common_holdings", "portfolio_common_holdings.parquet"),
        ("unfilled_cash_orders", "unfilled_cash_orders.parquet"),
        ("terminal_settlement_ledger", "terminal_settlement_ledger.parquet"),
    ):
        path = evidence.parent / name
        if manifest.get("files", {}).get(name) != sha256_path(path):
            raise ValueError(f"Frozen-order evidence SHA-256 differs: {name}.")
        paths[role] = path
    for role, frame, keys in (
        ("common_monthly", monthly, _MONTH_KEYS),
        ("common_holdings", holdings, (*_MONTH_KEYS, "ticker")),
    ):
        archived = pl.read_parquet(paths[role])
        if not archived.sort(keys).equals(frame.sort(keys)):
            raise ValueError(f"Frozen-order frames differ from the sealed ledger: {role}.")
    source_paths = {role: path.resolve() for role, path in paths.items()}
    return manifest, _report_lineage(manifest, snapshot, source_paths)


def _validate_comparison(monthly: pl.DataFrame, holdings: pl.DataFrame) -> None:
    validate_monthly_returns(monthly)
    strategy_names = {spec.source_strategy for spec in _STRATEGIES}
    if set(monthly["strategy"].unique()) != strategy_names:
        raise ValueError("Frozen-order report requires five strategy arms and SPY.")
    if set(holdings["strategy"].unique()) - (strategy_names - {"SPY"}):
        raise ValueError("Frozen-order holdings contain an unexpected strategy.")
    benchmark = monthly.filter(pl.col("strategy") == "SPY").select(
        "holding_month", pl.col("net_return").alias("spy_return")
    )
    benchmarks = monthly.join(benchmark, on="holding_month", how="left", validate="m:1")
    if benchmarks.filter(
        ((pl.col("benchmark_return") - pl.col("spy_return")).abs() > 1e-12).fill_null(True)
    ).height:
        raise ValueError("Frozen-order monthly returns disagree with the common SPY series.")


def _report_payload(
    monthly: pl.DataFrame,
    holdings: pl.DataFrame,
    manifest: Mapping[str, Any],
    lineage: dict[str, Any],
    generated_at: datetime,
) -> dict[str, Any]:
    labels = {spec.source_strategy: spec.label for spec in _STRATEGIES}
    monthly = monthly.with_columns(
        pl.col("strategy").replace_strict(labels),
        pl.when(pl.col("strategy") == "SPY")
        .then(None)
        .otherwise(pl.col("maximum_sector_weight"))
        .alias("maximum_sector_weight"),
    ).sort(_MONTH_KEYS)
    holdings = holdings.with_columns(pl.col("strategy").replace_strict(labels))
    if "sector" not in holdings.columns:
        holdings = holdings.with_columns(pl.lit(None, dtype=pl.String).alias("sector"))
    display = _display_holdings(holdings, monthly)
    securities = display.filter(pl.col("ticker") != _CASH_LABEL)
    analysis = _report_analysis(
        monthly, securities, specs=_STRATEGIES, frontier_strategy_order=_SEQUENCE_LABELS
    )
    analysis["holdings"] = _holding_rows(display)
    analysis["data_quality"].update(
        {
            "unfilled_orders": manifest.get("unfilled_orders"),
            "terminal_scenario_exits": manifest.get("terminal_scenario_exits"),
            "residual_cash_rows": display.height - securities.height,
        }
    )
    display_month = display.filter(pl.col("holding_month") == monthly["holding_month"].max())
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": generated_at.isoformat(),
        "title": "AlphaRank · METH-025 · Ordres figés et liquidités résiduelles",
        "status": {
            "publication_eligible": False,
            "comparison_eligible": False,
            "methodology_status": "research_frozen_orders_estimated",
            "message": _WARNING,
        },
        "current_portfolio": {
            "status": "archived_historical_basket",
            "decision_month": str(display_month["decision_month"].max()),
            "holding_month": str(display_month["holding_month"].max()),
            "holdings": _holding_rows(display_month),
        },
        "methodologies": _methodology_cards(),
        "contracts": {
            "report_task": "METH-025",
            "timing": manifest.get("holding_return_policy", REBALANCE_OPEN_POLICY_ID),
            "transaction_cost": {
                "scenario_id": manifest.get("cost_scenario_id"),
                "application": "avant réinvestissement",
            },
            "benchmark": "SPY.US, prix ajustés, ouverture de rééquilibrage à ouverture de rééquilibrage",
            "monthly_valuation": _VALUATION_POLICY,
            "settlement_policy": manifest.get("settlement_policy"),
            "cash": "Liquidités USD non rémunérées. Hors compte des titres et secteurs.",
            "kpi_engine": "alpharank.portfolio.performance.portfolio_period_statistics",
        },
        "lineage": lineage,
    } | analysis


def _methodology_cards() -> list[dict[str, Any]]:
    return [
        {
            "title": "METH-025 · Ordres figés et liquidités résiduelles",
            "status": "Scénario estimé, non promu",
            "summary": _WARNING,
            "pseudo_code": [
                "Reprendre les intentions scellées Legacy, Boosting H6, Ridge, CNN et LSTM.",
                "Conserver en liquidités USD le poids des achats dont l’ouverture est indisponible.",
                "Valoriser les sorties avec prix observés, opérations sur titres documentées et "
                "hypothèses de scénario identifiées dans le journal.",
                "Comparer les rendements nets et SPY sur le même calendrier.",
            ],
        },
        {
            "title": "Hypothèses terminales et risque mensuel",
            "status": "Diagnostic",
            "summary": (
                "ABMD est valorisé à 380 USD par action. Les droits conditionnels (CVR) conservés ne sont "
                "pas valorisés. SIVB est marqué à zéro au 3 avril 2023 comme hypothèse de stress, en "
                "l’absence de cotation OTC scellée. Les valorisations terminales peuvent modifier les "
                "rendements, les poids avant rééquilibrage et les frais. Le risque intra-mois reste hors "
                "de la couverture."
            ),
        },
        {
            "title": "Comparaison des allocations",
            "status": "Exploratoire",
            "summary": "Le compositeur couvre les cinq bras. La frontière combine Ridge, CNN 1D et LSTM "
            "par pas de 5 % et plafonne chaque poche à 70 %. Les résultats dépendent de la fenêtre étudiée.",
        },
    ]


def _display_holdings(holdings: pl.DataFrame, monthly: pl.DataFrame) -> pl.DataFrame:
    validate_holdings(holdings)
    if holdings.filter(~pl.col("realized_return").is_finite().fill_null(False)).height:
        raise ValueError("Frozen-order report cannot display unvalued positions.")
    security = holdings.filter(pl.col("ticker") != CASH_WEIGHT_KEY)
    cash = holdings.filter(pl.col("ticker") == CASH_WEIGHT_KEY)
    if cash.filter((pl.col("realized_return") != 0.0).fill_null(True)).height:
        raise ValueError("Frozen-order residual cash must have a zero return.")
    strategy_months = monthly.filter(pl.col("strategy") != BENCHMARK_STRATEGY)
    if (
        not holdings.select(_MONTH_KEYS)
        .unique()
        .sort(_MONTH_KEYS)
        .equals(strategy_months.select(_MONTH_KEYS).sort(_MONTH_KEYS))
    ):
        raise ValueError("Frozen-order holdings and returns use different monthly calendars.")
    counts = strategy_months.select(*_MONTH_KEYS, "n_positions").join(
        security.group_by(_MONTH_KEYS).len(), on=_MONTH_KEYS, how="left", validate="1:1"
    )
    if counts.filter((pl.col("n_positions") != pl.col("len").fill_null(0)).fill_null(True)).height:
        raise ValueError("Frozen-order monthly title counts include cash or differ from holdings.")
    return holdings.with_columns(
        pl.col("ticker").replace({CASH_WEIGHT_KEY: _CASH_LABEL}),
        pl.when(pl.col("ticker") == CASH_WEIGHT_KEY)
        .then(None)
        .otherwise(pl.col("sector"))
        .alias("sector"),
    ).sort([*_MONTH_KEYS, "ticker"])
