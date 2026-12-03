"""Replay a change of stock selection at fixed Legacy sector allocations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance_contracts.common import sha256_path
from alpharank.multihorizon.confirmation import paired_block_bootstrap
from alpharank.portfolio.contracts import HOLDINGS_REQUIRED_COLUMNS, validate_holdings
from alpharank.portfolio.lineage import load_manifest
from alpharank.portfolio.simulation import simulate_weighted_portfolio
from alpharank.replay.sector_allocation import (
    attach_point_in_time_sector_classifications,
    build_market_signal_cutoffs,
)

RANK_MATCH_STRATEGY = "Boosting | Legacy sector weights"
KEY = ["decision_month", "ticker"]
SECTOR_KEY = ["decision_month", "sector"]
TOLERANCE = 1e-12
INTENT_COLUMNS = ("strategy", "decision_month", "holding_month", "ticker", "target_weight")


def match_legacy_rank(
    legacy: pl.DataFrame, candidates: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return candidate holdings and substitutions at each observed Legacy weight.

    An unclassified Legacy position is held identically. Known sectors get
    exactly their Legacy number of names and weights. Names shared by both arms
    keep their original weights. Top scores receive vacated weights in
    descending order, with ticker ordering for ties. Realized returns are
    inspected only once all selections are fixed.
    """
    selected = match_legacy_rank_intents(legacy, candidates, strategy=RANK_MATCH_STRATEGY)
    slots = legacy.select(HOLDINGS_REQUIRED_COLUMNS).join(
        candidates.select(*KEY, "score"), on=KEY, validate="1:1"
    )
    both = _join_realized(
        candidates, pl.concat([selected.select(KEY), legacy.select(KEY)]).unique()
    )
    _require_matching_legacy_returns(legacy, both)
    # Keep the original archive's column order and multiplicity.
    challenger = (
        selected.drop("strategy")
        .join(both, on=KEY, validate="1:1")
        .with_columns(pl.lit(RANK_MATCH_STRATEGY).alias("strategy"))
        .sort(KEY)
    )
    validate_holdings(challenger)
    return challenger, _substitutions(challenger, slots)


def match_legacy_rank_intents(
    legacy: pl.DataFrame, candidates: pl.DataFrame, *, strategy: str
) -> pl.DataFrame:
    """Freeze challenger slots from Legacy weights and finite point-in-time scores."""
    reference = legacy.select(INTENT_COLUMNS)
    validate_holdings(
        reference.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(column)
            for column in ("realized_return", "benchmark_return")
        )
    )
    if reference.is_empty() or reference["strategy"].unique().to_list() != ["Legacy"]:
        raise ValueError("The reference must contain one nonempty Legacy strategy.")
    scores = candidates.select(*KEY, pl.col("Sector").alias("sector"), "score")
    if scores.filter(
        pl.any_horizontal(pl.col(*KEY).is_null(), ~pl.col("score").is_finite().fill_null(False))
    ).height:
        raise ValueError("Common candidates contain missing keys or nonfinite scores.")
    slots = reference.join(scores, on=KEY, how="left", validate="1:1")
    outside = slots.filter(pl.col("score").is_null())
    if outside.height:
        raise ValueError(f"Legacy position outside common universe: {outside.select(KEY).head()}")
    selected = _choose_slots(slots, scores)
    weights = [*SECTOR_KEY, "target_weight"]
    if not slots.select(weights).sort(weights).equals(selected.select(weights).sort(weights)):
        raise ValueError("Challenger weights differ from Legacy by decision and sector.")
    return selected.with_columns(pl.lit(strategy).alias("strategy")).sort(KEY)


def _choose_slots(slots: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    allocation = ["decision_month", "holding_month", "ticker", "target_weight", "sector", "score"]
    known = slots.filter(pl.col("sector").is_not_null()).select(allocation)
    frozen = slots.filter(pl.col("sector").is_null()).select(allocation)
    counts = known.group_by(SECTOR_KEY).len(name="slots")
    picks = (
        scores.join(counts, on=SECTOR_KEY, validate="m:1")
        .sort([*SECTOR_KEY, "score", "ticker"], descending=[False, False, True, False])
        .with_columns(pl.col("ticker").cum_count().over(SECTOR_KEY).alias("score_rank"))
        .filter(pl.col("score_rank") <= pl.col("slots"))
    )
    shared = known.join(picks.select(KEY), on=KEY, how="semi")
    outgoing = (
        known.join(picks.select(KEY), on=KEY, how="anti")
        .sort([*SECTOR_KEY, "target_weight", "ticker"], descending=[False, False, True, False])
        .with_columns(pl.col("ticker").cum_count().over(SECTOR_KEY).alias("slot"))
        .rename({"ticker": "legacy_ticker"})
        .drop("score")
    )
    incoming = (
        picks.join(known.select(KEY), on=KEY, how="anti")
        .sort([*SECTOR_KEY, "score_rank"])
        .with_columns(pl.col("ticker").cum_count().over(SECTOR_KEY).alias("slot"))
        .join(outgoing, on=[*SECTOR_KEY, "slot"], validate="1:1")
    )
    if incoming.height != outgoing.height or shared.height + incoming.height != picks.height:
        raise ValueError("Boosting candidates cannot fill every Legacy sector slot.")
    return pl.concat(
        [frozen, shared, incoming.select(allocation)],
        how="vertical",
    ).join(incoming.select(*KEY, "legacy_ticker"), on=KEY, how="left", validate="1:1")


def _join_realized(candidates: pl.DataFrame, selected: pl.DataFrame) -> pl.DataFrame:
    realized = selected.join(
        candidates.select(
            *KEY,
            "target_status_1m",
            pl.col("future_return_1m").alias("realized_return"),
            pl.col("benchmark_future_return_1m").alias("benchmark_return"),
        ),
        on=KEY,
        how="left",
        validate="1:1",
    )
    valid = (
        (pl.col("target_status_1m") == "evaluable")
        & pl.col("realized_return").is_finite()
        & pl.col("benchmark_return").is_finite()
    )
    invalid = realized.filter(~valid.fill_null(False))
    if invalid.height:
        raise ValueError(f"Selected position without evaluable return: {invalid.head().to_dicts()}")
    return realized


def _require_matching_legacy_returns(legacy: pl.DataFrame, realized: pl.DataFrame) -> None:
    common = legacy.select(*KEY, "realized_return", "benchmark_return").join(
        realized, on=KEY, validate="1:1", suffix="_candidate"
    )
    equal_returns = pl.all_horizontal(
        (pl.col(column) - pl.col(f"{column}_candidate")).abs() <= TOLERANCE
        for column in ("realized_return", "benchmark_return")
    )
    if not common.select(equal_returns.fill_null(False).all()).item():
        raise ValueError("Legacy and Boosting returns disagree on a reference position.")


def _substitutions(challenger: pl.DataFrame, legacy: pl.DataFrame) -> pl.DataFrame:
    return (
        challenger.filter(pl.col("legacy_ticker").is_not_null())
        .select(
            "decision_month",
            "holding_month",
            "sector",
            "legacy_ticker",
            "target_weight",
            pl.col("ticker").alias("boosting_ticker"),
            pl.col("score").alias("boosting_score"),
            pl.col("realized_return").alias("boosting_return"),
        )
        .join(
            legacy.select(
                "decision_month",
                pl.col("ticker").alias("legacy_ticker"),
                pl.col("score").alias("legacy_ticker_boosting_score"),
                pl.col("realized_return").alias("legacy_return"),
            ),
            on=["decision_month", "legacy_ticker"],
            validate="1:1",
        )
        .with_columns(
            ((pl.col("boosting_return") - pl.col("legacy_return")) * pl.col("target_weight")).alias(
                "gross_contribution_delta"
            )
        )
        .sort(["holding_month", "sector", "legacy_ticker"])
    )


def _monthly_effects(
    legacy: pl.DataFrame, challenger: pl.DataFrame, substitutions: pl.DataFrame
) -> pl.DataFrame:
    fields = ("gross_return", "net_return", "turnover", "transaction_cost")
    left = legacy.select("holding_month", *(pl.col(c).alias(f"legacy_{c}") for c in fields))
    right = challenger.select("holding_month", *(pl.col(c).alias(f"boosting_{c}") for c in fields))
    effects = (
        left.join(right, on="holding_month", validate="1:1")
        .with_columns(
            (pl.col(f"boosting_{c}") - pl.col(f"legacy_{c}")).alias(f"delta_{c}") for c in fields
        )
        .join(
            substitutions.group_by("holding_month").agg(
                pl.len().alias("substitutions"),
                pl.col("gross_contribution_delta").sum(),
            ),
            on="holding_month",
            how="left",
            validate="1:1",
        )
        .with_columns(pl.col("substitutions", "gross_contribution_delta").fill_null(0))
        .sort("holding_month")
    )
    if effects.height != legacy.height or challenger.height != legacy.height:
        raise ValueError("The challenger did not cover the sealed reference calendar.")
    if effects.filter(
        ((pl.col("delta_gross_return") - pl.col("gross_contribution_delta")).abs() > TOLERANCE)
        | (
            (
                pl.col("delta_net_return")
                - pl.col("delta_gross_return")
                + pl.col("delta_transaction_cost")
            ).abs()
            > TOLERANCE
        )
    ).height:
        raise ValueError("Substitution or net cost attribution did not reconcile.")
    return effects


def _verify_files(sources: dict[str, tuple[Path, str]]) -> dict[str, str]:
    digests = {role: sha256_path(path) for role, (path, _) in sources.items()}
    for role, (path, expected) in sources.items():
        if digests[role] != expected:
            raise ValueError(f"Source hash differs from its manifest: {path}")
    return digests


def run_rank_match(common_dir: Path, sector_release_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Use one sealed common replay to write a monthly research comparison."""
    manifest_path = common_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    legacy = manifest["sources"]["legacy_run_manifest"]
    predictions = manifest["sources"]["boosting_predictions"]
    legacy_manifest_path = Path(legacy["path"])
    snapshot_path = legacy_manifest_path.parent / "input_snapshot/snapshot_manifest.json"
    snapshot = load_manifest(snapshot_path)
    sector_path = sector_release_dir / "manifest.json"
    sector = load_manifest(sector_path)
    sources = _source_files(
        common_dir, sector_release_dir, manifest, snapshot_path, snapshot, sector
    )
    sources.update(
        legacy_manifest=(legacy_manifest_path, legacy["sha256"]),
        predictions=(Path(predictions["path"]), predictions["sha256"]),
    )
    hashes = _verify_files(sources)
    hashes.update(
        common_manifest=sha256_path(manifest_path),
        snapshot_manifest=sha256_path(snapshot_path),
        sector_manifest=sha256_path(sector_path),
    )
    if not manifest["comparison_eligible"]:
        raise ValueError("Source replay did not pass its common comparison gates.")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    frames, counts = _replay_matched(sources, manifest)
    output_dir.mkdir(parents=True, exist_ok=False)
    files = _write_tables(frames, output_dir)
    receipt = {
        "schema_version": 1,
        "status": "archive_monthly_research",
        "promotion_eligible": False,
        "composition_id": snapshot["composition_id"],
        "sector_release_id": sector["release_id"],
        "cost_bps_times_turnover": manifest["transaction_cost_policy"]["bps_times_turnover"],
        "benchmark": "SPY total return from adjusted_close",
        "timing_policy": "legacy_month_only",
        "implementation_sha256": sha256_path(Path(__file__)),
        "calendar": manifest["calendar"],
        "inputs": hashes,
        "counts": counts,
        "files": files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def _source_files(
    common_dir: Path,
    sector_release: Path,
    manifest: dict[str, Any],
    snapshot_path: Path,
    snapshot: dict[str, Any],
    sector: dict[str, Any],
) -> dict[str, tuple[Path, str]]:
    artifacts = manifest["artifacts"]
    return {
        "common_holdings": (
            common_dir / "comparison_common_holdings.parquet",
            artifacts["holdings"]["sha256"],
        ),
        "common_monthly": (
            common_dir / "comparison_common_monthly.parquet",
            artifacts["monthly_parquet"]["sha256"],
        ),
        "terminal_entries": (
            common_dir / "terminal_entry_journal.parquet",
            artifacts["terminal_entry_journal"]["sha256"],
        ),
        "market_prices": (
            snapshot_path.with_name("SP500Price.parquet"),
            snapshot["output_sha256"]["SP500Price.parquet"],
        ),
        "sector_history": (
            sector_release / "sector_history.parquet",
            sector["files"]["sector_history.parquet"]["sha256"],
        ),
    }


def _replay_matched(
    sources: dict[str, tuple[Path, str]], manifest: dict[str, Any]
) -> tuple[dict[str, pl.DataFrame], dict[str, int]]:
    legacy = pl.read_parquet(sources["common_holdings"][0]).filter(pl.col("strategy") == "Legacy")
    reference = pl.read_parquet(sources["common_monthly"][0]).filter(pl.col("strategy") == "Legacy")
    predictions = pl.read_parquet(sources["predictions"][0]).join(
        legacy.select("decision_month").unique(), on="decision_month", how="semi"
    )
    blocks = pl.read_parquet(sources["terminal_entries"][0]).select(KEY)
    candidates = attach_point_in_time_sector_classifications(
        predictions.join(blocks, on=KEY, how="anti"),
        pl.read_parquet(sources["sector_history"][0]),
        build_market_signal_cutoffs(pl.read_parquet(sources["market_prices"][0])),
    )
    if candidates.height != manifest["terminal_entry_gate"]["completed_predictions_after_gate"]:
        raise ValueError("Common candidate counts differ from the sealed realized universe.")
    challenger, swaps = match_legacy_rank(legacy, candidates)
    monthly = simulate_weighted_portfolio(
        pl.concat([legacy, challenger], how="diagonal_relaxed"),
        transaction_cost_bps=manifest["transaction_cost_policy"]["bps_times_turnover"],
        causal_timing_policy="legacy_month_only",
    )
    _require_legacy_parity(monthly.filter(pl.col("strategy") == "Legacy"), reference)
    monthly = monthly.filter(pl.col("strategy") == RANK_MATCH_STRATEGY)
    effects = _monthly_effects(reference, monthly, swaps)
    confidence = paired_block_bootstrap(
        effects.select(pl.col("boosting_net_return").alias("net_return"), "legacy_net_return"),
        comparator_columns={"Legacy": "legacy_net_return"},
    )
    return {
        "rank_match_holdings": challenger,
        "rank_match_monthly": monthly,
        "rank_match_substitutions": swaps,
        "rank_match_monthly_effects": effects,
        "rank_match_bootstrap": confidence,
    }, {
        "months": effects.height,
        "candidate_rows": candidates.height,
        "position_rows": challenger.height,
        "unclassified_positions_held_fixed": challenger["sector"].null_count(),
        "unclassified_candidate_rows": candidates["Sector"].null_count(),
        "swaps": swaps.height,
    }


def _require_legacy_parity(replayed: pl.DataFrame, reference: pl.DataFrame) -> None:
    keys = ["decision_month", "holding_month"]
    metrics = ["gross_return", "net_return", "benchmark_return", "transaction_cost", "turnover"]
    compared = replayed.select(*keys, *metrics).join(
        reference.select(*keys, *metrics), on=keys, suffix="_reference", validate="1:1"
    )
    equal = pl.all_horizontal(
        (pl.col(column) - pl.col(f"{column}_reference")).abs() <= TOLERANCE for column in metrics
    )
    if compared.height != reference.height or replayed.height != reference.height:
        raise ValueError("Replayed Legacy does not cover the sealed reference calendar.")
    if not compared.select(equal.fill_null(False).all()).item():
        raise ValueError("Replayed Legacy does not match the sealed reference returns and costs.")


def _write_tables(frames: dict[str, pl.DataFrame], output_dir: Path) -> dict[str, str]:
    files = {}
    for name, frame in frames.items():
        parquet = output_dir / f"{name}.parquet"
        csv = output_dir / f"{name}.csv"
        frame.write_parquet(parquet)
        frame.write_csv(csv)
        files.update({parquet.name: sha256_path(parquet), csv.name: sha256_path(csv)})
    return files
