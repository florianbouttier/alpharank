"""Replay frozen matched orders on the common opening execution contract."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import polars as pl

from alpharank.governance import reserve_run_directory
from alpharank.governance_contracts.common import atomic_replace_json, sha256_path
from alpharank.portfolio.attribution import portfolio_return_attribution
from alpharank.portfolio.comparison import reference_monthly_series
from alpharank.portfolio.contracts import REBALANCE_OPEN_POLICY_ID, validate_holdings
from alpharank.portfolio.lineage import load_manifest
from alpharank.portfolio.opening_orders import (
    evaluate_opening_intents,
    evaluate_rebalance_exits,
    record_opening_execution,
    record_rebalance_exits,
    validate_opening_execution,
    value_rebalance_holdings,
)
from alpharank.portfolio.simulation import simulate_weighted_portfolio
from alpharank.portfolio.terminal_event_registry import load_terminal_event_registry
from alpharank.portfolio.terminal_price_registry import (
    DEFAULT_SUCCESSOR_OPENING_REGISTRY,
    REVIEWED_SUCCESSOR_OPENING_POLICY_ID,
    load_reviewed_successor_openings,
)
from alpharank.replay.common import standard_v2_cost_model
from alpharank.replay.experiments.rank_match import INTENT_COLUMNS

ExecutionStatus = Literal["complete", "blocked_opening", "blocked_valuation"]
_INTENT_KEYS = ("strategy", "decision_month", "holding_month", "ticker")
_MATCHED_SLOTS = ("holding_month", "sector", "target_weight")
_TIMING = ("feature_max_asof_at", "signal_cutoff_at")
_SNAPSHOT_MANIFEST = "snapshot_manifest.json"
_STOCK_PRICES = "US_Finalprice.parquet"
_SPY_PRICES = "SP500Price.parquet"


@dataclass(frozen=True, slots=True)
class SequenceExecutionResult:
    """Full order evidence and, only when every month is observable, economic results."""

    status: ExecutionStatus
    opening_journal: pl.DataFrame
    valuation_journal: pl.DataFrame
    holdings: pl.DataFrame | None = None
    monthly: pl.DataFrame | None = None
    attribution: pl.DataFrame | None = None


def evaluate_rank_sequence_experiment(
    intents: pl.DataFrame,
    snapshot_dir: Path,
    output_dir: Path,
    *,
    composition_id: str,
    holding_months: Sequence[date],
) -> SequenceExecutionResult:
    """Replay the exact predeclared months for all arms, or record every refusal."""
    frozen = freeze_sequence_intents(intents, holding_months)
    prices, spy = _load_snapshot_prices(snapshot_dir, composition_id)
    destination = reserve_run_directory(output_dir)
    registry = load_terminal_event_registry()
    successor_sha256 = sha256_path(DEFAULT_SUCCESSOR_OPENING_REGISTRY)
    reviewed = load_reviewed_successor_openings(registry, expected_sha256=successor_sha256)
    openings = evaluate_opening_intents(frozen, prices, spy, registry.pre_execution_blocks())
    context = ["sector", *(column for column in ("score", "legacy_ticker") if column in frozen)]
    openings = openings.join(
        frozen.select(*_INTENT_KEYS, *context), on=_INTENT_KEYS, validate="1:1"
    ).sort(_INTENT_KEYS)
    exits = evaluate_rebalance_exits(
        openings,
        prices,
        spy,
        registry.terminal_consideration_events(price_vintage_id=composition_id),
        reviewed_successor_openings=reviewed,
    )
    exits = _attach_signal_clock(exits, frozen)
    status = _record_execution(openings, exits, destination, composition_id, registry.sha256)
    result = SequenceExecutionResult(status, openings, exits)
    if status == "complete":
        result = _value_exact_calendar(frozen, result)
    atomic_replace_json(
        destination / "sequence_execution_receipt.json",
        {
            "status": status,
            "composition_id": composition_id,
            "snapshot_manifest_sha256": sha256_path(snapshot_dir / _SNAPSHOT_MANIFEST),
            "holding_return_policy": REBALANCE_OPEN_POLICY_ID,
            "benchmark": "SPY.US adjusted rebalance opening to adjusted rebalance opening",
            "cost_scenario_id": standard_v2_cost_model().scenario_id,
            "fee_timing": "deduct_before_reinvestment",
            "settlement_policy": REVIEWED_SUCCESSOR_OPENING_POLICY_ID,
            "terminal_registry_sha256": registry.sha256,
            "successor_opening_registry_sha256": successor_sha256,
            "holding_months": [month.isoformat() for month in holding_months],
            "opening_status_counts": _status_counts(openings, "execution_status"),
            "exit_status_counts": _status_counts(exits, "valuation_status"),
            "files": {
                name: sha256_path(destination / name)
                for name in (
                    "opening_execution_journal.parquet",
                    "opening_execution_receipt.json",
                    "rebalance_valuation_journal.parquet",
                )
            },
        },
    )
    return result


def freeze_sequence_intents(intents: pl.DataFrame, holding_months: Sequence[date]) -> pl.DataFrame:
    """Validate the comparison calendar and keep only intention data."""
    columns = {*INTENT_COLUMNS, "sector"}
    missing = sorted(columns - set(intents.columns))
    if missing:
        raise ValueError(f"Missing frozen intention columns: {', '.join(missing)}.")
    optional = [
        column
        for column in ("selection_rank", "score", "legacy_ticker", *_TIMING)
        if column in intents
    ]
    frozen = intents.select(*INTENT_COLUMNS, "sector", *optional).with_columns(
        pl.lit(None, dtype=pl.Float64).alias(column)
        for column in ("realized_return", "benchmark_return")
    )
    if "selection_rank" not in frozen:
        frozen = frozen.with_columns(pl.lit(None, dtype=pl.Int64).alias("selection_rank"))
    if frozen.select(pl.any_horizontal(pl.col(*_INTENT_KEYS).is_null()).any()).item():
        raise ValueError("Frozen intentions contain a null key.")
    validate_holdings(frozen)
    _validate_matched_calendar(frozen, holding_months)
    _validate_signal_columns(frozen)
    return frozen.sort(_INTENT_KEYS)


def _validate_matched_calendar(frozen: pl.DataFrame, holding_months: Sequence[date]) -> None:
    months = list(holding_months)
    calendar = pl.Series("holding_month", months, dtype=pl.Date)
    expected = calendar.shift(1).dt.offset_by("1mo").drop_nulls()
    if not months or calendar[0].day != 1 or not calendar[1:].equals(expected):
        raise ValueError("The fixed evaluation calendar must be consecutive month starts.")
    legacy = frozen.filter(pl.col("strategy") == "Legacy")
    arms = frozen.partition_by("strategy")
    if legacy.is_empty() or len(arms) < 2 or "SPY" in frozen["strategy"].to_list():
        raise ValueError("Matched execution requires Legacy and at least one challenger.")
    legacy_slots = legacy.select(_MATCHED_SLOTS).sort(_MATCHED_SLOTS)
    unknown_names = legacy.filter(pl.col("sector").is_null()).select("holding_month", "ticker")
    for arm in arms:
        if arm["holding_month"].unique().sort().to_list() != months:
            raise ValueError("Every strategy must cover the entire fixed evaluation calendar.")
        if not arm.select(_MATCHED_SLOTS).sort(_MATCHED_SLOTS).equals(legacy_slots):
            raise ValueError("Every strategy must preserve the Legacy slot weights by sector.")
        arm_unknown = arm.filter(pl.col("sector").is_null()).select("holding_month", "ticker")
        if not unknown_names.sort(unknown_names.columns).equals(
            arm_unknown.sort(arm_unknown.columns)
        ):
            raise ValueError("Every strategy must hold the same unclassified Legacy names.")
        _validate_retained_weights(legacy, arm)


def _validate_retained_weights(legacy: pl.DataFrame, arm: pl.DataFrame) -> None:
    columns = [*_MATCHED_SLOTS, "ticker"]
    retained = legacy.select(columns).join(
        arm.select(columns), on=["holding_month", "ticker"], validate="1:1", suffix="_challenger"
    )
    if retained.filter(
        ~pl.col("sector").eq_missing(pl.col("sector_challenger"))
        | (pl.col("target_weight") != pl.col("target_weight_challenger"))
    ).height:
        raise ValueError("A retained Legacy position changed its sector or slot weight.")


def _validate_signal_columns(frozen: pl.DataFrame) -> None:
    if not set(_TIMING).intersection(frozen.columns):
        return
    for column in _TIMING:
        dtype = frozen.schema.get(column)
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
            raise ValueError("Provided feature and signal timestamps must both use UTC.")
    if frozen.filter(
        pl.col("feature_max_asof_at").is_null() != pl.col("signal_cutoff_at").is_null()
    ).height:
        raise ValueError("Provided feature and signal timestamps must be paired.")
    invalid = frozen.filter(
        (pl.col("feature_max_asof_at") > pl.col("signal_cutoff_at"))
        | (pl.col("signal_cutoff_at").dt.date().dt.truncate("1mo") != pl.col("decision_month"))
    )
    if invalid.height:
        raise ValueError("Provided feature and signal timestamps violate the decision clock.")


def _load_snapshot_prices(
    snapshot_dir: Path, composition_id: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    manifest = load_manifest(snapshot_dir / _SNAPSHOT_MANIFEST)
    if manifest.get("scope") != "alpharank_composed_model_input":
        raise ValueError("Execution requires a sealed composed price snapshot.")
    if manifest.get("composition_id") != composition_id:
        raise ValueError("Price snapshot composition differs from the frozen experiment.")
    validation, hashes = manifest.get("validation"), manifest.get("output_sha256")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        raise ValueError("The composed snapshot must have passed its publication checks.")
    if not isinstance(hashes, dict) or not {_STOCK_PRICES, _SPY_PRICES}.issubset(hashes):
        raise ValueError("The composed snapshot must seal both execution price tables.")
    # The archive's serialized IPC fingerprint depends on the Polars worker count.
    for name in (_STOCK_PRICES, _SPY_PRICES):
        if sha256_path(snapshot_dir / name) != hashes[name]:
            raise ValueError(f"Sealed price bytes do not match {name}.")
    prices = pl.read_parquet(
        snapshot_dir / _STOCK_PRICES,
        columns=["ticker", "date", "open", "close", "adjusted_close", "volume"],
    )
    spy = pl.read_parquet(snapshot_dir / _SPY_PRICES)
    if spy["ticker"].unique().to_list() != ["SPY.US"]:
        raise ValueError("The sealed benchmark price table must contain SPY.US.")
    return prices, spy


def _record_execution(
    openings: pl.DataFrame,
    exits: pl.DataFrame,
    output_dir: Path,
    composition_id: str,
    terminal_registry_sha256: str,
) -> ExecutionStatus:
    opening_blocked = exit_blocked = False
    try:
        record_opening_execution(
            openings,
            output_dir,
            composition_id=composition_id,
            terminal_registry_sha256=terminal_registry_sha256,
        )
    except RuntimeError as error:
        if not str(error).startswith("Opening execution blocked"):
            raise
        opening_blocked = True
    try:
        record_rebalance_exits(exits, output_dir)
    except RuntimeError as error:
        if not str(error).startswith("Rebalance valuation"):
            raise
        exit_blocked = True
    if opening_blocked:
        return "blocked_opening"
    if exit_blocked or "pending_next_market_open" in exits["valuation_status"]:
        return "blocked_valuation"
    return "complete"


def _value_exact_calendar(
    frozen: pl.DataFrame, result: SequenceExecutionResult
) -> SequenceExecutionResult:
    holdings = value_executed_intents(frozen, result.opening_journal, result.valuation_journal)
    monthly, attribution = simulate_sequence_holdings(holdings)
    return SequenceExecutionResult(
        result.status,
        result.opening_journal,
        result.valuation_journal,
        holdings,
        monthly,
        attribution,
    )


def value_executed_intents(
    frozen: pl.DataFrame, openings: pl.DataFrame, exits: pl.DataFrame
) -> pl.DataFrame:
    """Value only invested intentions and reconcile them to the audited fills."""
    supplied_timing = set(_TIMING).issubset(frozen.columns)
    inputs = frozen.drop(*_TIMING) if supplied_timing else frozen
    holdings = value_rebalance_holdings(inputs, exits)
    if supplied_timing:
        holdings = (
            holdings.join(
                exits.select(*_INTENT_KEYS, "feature_max_asof_at_supplied"),
                on=_INTENT_KEYS,
                validate="1:1",
            )
            .with_columns(
                pl.coalesce("feature_max_asof_at_supplied", "feature_max_asof_at").alias(
                    "feature_max_asof_at"
                )
            )
            .drop("feature_max_asof_at_supplied")
        )
    validate_opening_execution(openings, holdings)
    return holdings.sort(_INTENT_KEYS)


def simulate_sequence_holdings(holdings: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply the common cost, benchmark and position attribution contracts."""
    monthly = simulate_weighted_portfolio(holdings, transaction_cost_model=standard_v2_cost_model())
    attribution = portfolio_return_attribution(holdings, monthly)
    spy = reference_monthly_series(monthly, strategy="SPY", return_column="benchmark_return")
    return pl.concat([monthly, spy], how="diagonal_relaxed").sort(
        "strategy", "holding_month"
    ), attribution


def _attach_signal_clock(exits: pl.DataFrame, frozen: pl.DataFrame) -> pl.DataFrame:
    archived_basis = "benchmark_last_session_16h_new_york"
    if "signal_cutoff_at" not in frozen.columns:
        return exits.with_columns(pl.lit(archived_basis).alias("signal_cutoff_basis"))
    joined = exits.join(
        frozen.select(*_INTENT_KEYS, *_TIMING).rename(
            {"feature_max_asof_at": "feature_max_asof_at_supplied"}
        ),
        on=_INTENT_KEYS,
        validate="1:1",
        suffix="_supplied",
    )
    if joined.filter(
        pl.col("signal_cutoff_at_supplied").dt.date() != pl.col("signal_cutoff_at").dt.date()
    ).height:
        raise ValueError("Provided signal timestamp must fall on the scheduled decision session.")
    return joined.with_columns(
        pl.when(pl.col("signal_cutoff_at_supplied").is_not_null())
        .then(pl.lit("supplied_decision_clock"))
        .otherwise(pl.lit(archived_basis))
        .alias("signal_cutoff_basis"),
        pl.coalesce("signal_cutoff_at_supplied", "signal_cutoff_at").alias("signal_cutoff_at"),
    ).drop("signal_cutoff_at_supplied")


def _status_counts(frame: pl.DataFrame, column: str) -> dict[str, int]:
    return dict(frame.group_by(column).len().iter_rows())
