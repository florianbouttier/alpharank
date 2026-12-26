"""Adapt a sealed classical replay to independent selections and realized observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio.contracts import validate_holdings, validate_monthly_returns
from alpharank.portfolio.lineage import input_hashes_from_manifest, load_manifest

_LEGACY = "Legacy"
_BOOSTING = "Boosting Top 10"
_SOURCES = (_LEGACY, _BOOSTING)
_MONTHS = ["decision_month", "holding_month"]
_KEY = [*_MONTHS, "ticker"]
_INTENTS = ["strategy", *_KEY, "target_weight"]
_RETURNS = ["realized_return", "benchmark_return"]
_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class SelectionInputs:
    """Source targets include the pending month. Realizations exclude it entirely."""

    signals: pl.DataFrame
    outcomes: pl.DataFrame
    reference: pl.DataFrame
    prices: pl.DataFrame
    hashes: dict[str, str]
    composition_id: str
    cost_bps: float
    source_paths: dict[str, Path]


def _verified_files(
    receipt_path: Path, receipt: dict[str, Any]
) -> tuple[dict[str, Path], dict[str, str]]:
    if receipt["stage"] != "common" or receipt["passed"] is not True:
        raise ValueError("A verified common replay receipt is required.")
    records = {
        "snapshot_manifest.json": receipt["snapshot_manifest"],
        **receipt["legacy_artifacts"],
        **receipt["common_artifacts"],
        "boosting_manifest.json": receipt["boosting_artifacts"]["manifest"],
        "predictions.parquet": receipt["boosting_artifacts"]["predictions"],
    }
    files = {name: receipt_path.parent / rec["path"] for name, rec in records.items()}
    hashes = {"models_receipt.json": sha256_path(receipt_path)}
    for name, path in files.items():
        hashes[name] = sha256_path(path)
        if hashes[name] != records[name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}.")
    return files, hashes


def _check_common_manifest(
    manifest: dict[str, Any], receipt: dict[str, Any], hashes: dict[str, str]
) -> float:
    checks = ("lineage_check", "ticker_exclusion_check", "price_eligibility_check")
    if manifest["comparison_eligible"] is not True or any(
        manifest[key]["passed"] is not True for key in checks
    ):
        raise ValueError("Common replay did not pass comparison checks.")
    if manifest["calendar"] != receipt["common_realized_calendar"]:
        raise ValueError("Common replay and receipt calendars differ.")
    bindings = {
        "legacy_run_manifest": "data_input_manifest.json",
        "boosting_manifest": "boosting_manifest.json",
        "boosting_predictions": "predictions.parquet",
        "holdings": "comparison_common_holdings.parquet",
        "monthly_parquet": "comparison_common_monthly.parquet",
        "boosting_live_score_holdings": "boosting_live_score_holdings.parquet",
    }
    evidence = {**manifest["sources"], **manifest["artifacts"]}
    for role, name in bindings.items():
        if evidence[role]["sha256"] != hashes[name]:
            raise ValueError(f"Common replay has a different binding for {role}.")
    cost_bps = float(manifest["transaction_cost_policy"]["bps_times_turnover"])
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Invalid common transaction cost.")
    return cost_bps


def _snapshot_prices(
    files: dict[str, Path], hashes: dict[str, str], receipt: dict[str, Any], signals: pl.DataFrame
) -> pl.DataFrame:
    snapshot = files["snapshot_manifest.json"]
    meta = load_manifest(snapshot)
    if not meta["composition_id"] or meta["composition_id"] != receipt["composition_id"]:
        raise ValueError("Snapshot composition differs from the replay receipt.")
    inputs = input_hashes_from_manifest(load_manifest(files["data_input_manifest.json"]))
    cutoff = date.fromisoformat(receipt["decision_session"])
    symbols = signals["ticker"].unique().to_list()
    panels = []
    for name, key in (
        ("US_Finalprice.parquet", "final_price"),
        ("SP500Price.parquet", "sp500_price"),
    ):
        path = snapshot.parent / name
        files[name] = path
        hashes[name] = sha256_path(path)
        if hashes[name] != meta["output_sha256"][name] or hashes[name] != inputs[key]:
            raise ValueError(f"Snapshot or Legacy SHA-256 mismatch for {name}.")
        requested = symbols if key == "final_price" else ["SPY.US"]
        panels.append(
            pl.scan_parquet(path)
            .filter(pl.col("ticker").is_in(requested))
            .select(pl.col("date").str.to_date("%Y-%m-%d"), "ticker", "adjusted_close")
            .collect()
        )
    prices = pl.concat(panels).sort("date", "ticker")
    _check_price_anchors(prices, signals, cutoff)
    return prices


def _check_price_anchors(prices: pl.DataFrame, signals: pl.DataFrame, cutoff: date) -> None:
    valid = pl.col("adjusted_close").is_finite() & (pl.col("adjusted_close") > 0)
    if not prices.select(valid.fill_null(False).all()).item():
        raise ValueError("Invalid adjusted close for selected securities.")
    if prices.select("date", "ticker").is_duplicated().any():
        raise ValueError("Duplicate market price key.")
    spy = prices.filter(pl.col("ticker") == "SPY.US")
    anchors = spy.group_by(pl.col("date").dt.truncate("1mo").alias("decision_month")).agg(
        pl.col("date").max()
    )
    pending = signals["holding_month"].max()
    if cutoff not in anchors["date"] or pending not in anchors["decision_month"]:
        raise ValueError("SPY cannot confirm the last decision session and next month.")
    selected = (
        signals.select("decision_month", "ticker")
        .unique()
        .join(anchors, on="decision_month", how="left", validate="m:1")
    )
    missing = selected.join(prices, on=["date", "ticker"], how="anti")
    if missing.height:
        raise ValueError(f"Missing decision close for selected ticker: {missing.row(0)}.")


def _calendar(receipt: dict[str, Any]) -> pl.DataFrame:
    declared = receipt["common_realized_calendar"]
    start = date.fromisoformat(declared["start_holding_month"])
    end = date.fromisoformat(declared["end_holding_month"])
    cutoff = date.fromisoformat(receipt["decision_session"])
    calendar = pl.DataFrame({"holding_month": pl.date_range(start, end, "1mo", eager=True)})
    if (
        start.day != 1
        or start > end
        or calendar.height != declared["months"]
        or end != cutoff.replace(day=1)
        or end.isoformat() != receipt["decision_month"]
        or declared["latest_month_status"] != "complete_realized_one_month_return"
    ):
        raise ValueError("Invalid realized calendar or decision session.")
    return calendar.with_columns(
        pl.col("holding_month").dt.offset_by("-1mo").alias("decision_month")
    )


def _require_calendar(frame: pl.DataFrame, calendar: pl.DataFrame, names: list[str]) -> None:
    expected = calendar.join(pl.DataFrame({"strategy": names}), how="cross")
    keys = ["strategy", *_MONTHS]
    observed = frame.select(keys).unique().sort(keys)
    if not observed.equals(expected.select(keys).sort(keys)):
        raise ValueError("Incomplete or unexpected strategy calendar.")


def _legacy_signals(path: Path, history: pl.DataFrame, pending: date, cutoff: date) -> pl.DataFrame:
    detailed = pl.read_parquet(
        path, columns=["portfolio_model", "year_month", "ticker", "weight_normalized", "date"]
    ).with_columns(pl.col("year_month").cast(pl.Date).alias("holding_month"))
    frequency = detailed.filter(
        pl.col("portfolio_model") == "Combined_Frequency",
        pl.col("holding_month").is_between(history["holding_month"].min(), pending),
    ).select(
        pl.lit(_LEGACY).alias("strategy"),
        pl.col("holding_month").dt.offset_by("-1mo").alias("decision_month"),
        "holding_month",
        "ticker",
        pl.col("weight_normalized").alias("target_weight"),
    )
    _match_weights(
        history.filter(pl.col("strategy") == _LEGACY),
        frequency.filter(pl.col("holding_month") < pending),
    )
    live = frequency.filter(pl.col("holding_month") == pending)
    votes = detailed.filter(
        pl.col("holding_month") == pending,
        pl.col("portfolio_model").str.starts_with("Legacy_Optuna_"),
    )
    if votes["date"].cast(pl.Date).unique().to_list() != [cutoff]:
        raise ValueError("Legacy votes do not match the live decision session.")
    if votes.select("portfolio_model", "ticker").is_duplicated().any():
        raise ValueError("Duplicate Legacy model vote.")
    aggregate = votes.group_by("holding_month", "ticker").agg(
        (pl.len() / votes.height).alias("target_weight")
    )
    _match_weights(live, aggregate)
    return live


def _match_weights(left: pl.DataFrame, right: pl.DataFrame) -> None:
    pair = left.join(right, on=["holding_month", "ticker"], validate="1:1")
    diff = (pl.col("target_weight") - pl.col("target_weight_right")).abs()
    if (
        left.height != right.height
        or pair.height != left.height
        or not pair.select((diff <= _TOLERANCE).fill_null(False).all()).item()
    ):
        raise ValueError("Legacy Frequency names or weights differ from their source.")


def _live_signals(
    files: dict[str, Path], receipt: dict[str, Any], history: pl.DataFrame
) -> pl.DataFrame:
    pending = date.fromisoformat(receipt["live_holding_month"])
    cutoff = date.fromisoformat(receipt["decision_session"])
    previous = pl.Series([pending]).dt.offset_by("-1mo").item()
    if previous != cutoff.replace(day=1):
        raise ValueError("Pending month must immediately follow the last realized month.")
    legacy = _legacy_signals(
        files["legacy_detailed_returns_polars.parquet"], history, pending, cutoff
    )
    boosted = pl.read_parquet(
        files["boosting_live_score_holdings.parquet"], columns=[*_INTENTS, *_RETURNS]
    ).filter(pl.col("strategy") == _BOOSTING)
    if boosted.select(pl.any_horizontal(pl.col(*_RETURNS).is_not_null()).any()).item():
        raise ValueError("Pending Boosting signals must not contain realized observations.")
    signals = pl.concat([legacy, boosted.select(_INTENTS)])
    _require_calendar(
        signals,
        pl.DataFrame({"decision_month": [previous], "holding_month": [pending]}),
        list(_SOURCES),
    )
    return signals


def _outcomes(history: pl.DataFrame) -> pl.DataFrame:
    if history.select(
        pl.any_horizontal(~pl.col(*_RETURNS).is_finite().fill_null(False)).any()
    ).item():
        raise ValueError("A selected realized or benchmark return is missing or nonfinite.")
    spreads = history.group_by(_KEY).agg(
        (pl.col(c).max() - pl.col(c).min()).alias(c) for c in _RETURNS
    )
    if spreads.filter(pl.any_horizontal(pl.col(*_RETURNS) > _TOLERANCE)).height:
        raise ValueError("Overlapping source returns differ.")
    return (
        history.sort("strategy")
        .select(*_KEY, *_RETURNS)
        .unique(subset=_KEY, keep="first")
        .sort(_KEY)
    )


def _check_reference(history: pl.DataFrame, reference: pl.DataFrame, prices: pl.DataFrame) -> None:
    validate_monthly_returns(reference)
    counts = history.group_by("strategy", *_MONTHS).len()
    checked = counts.join(reference, on=["strategy", *_MONTHS], validate="1:1")
    if not checked["len"].equals(checked["n_positions"]):
        raise ValueError("Source position counts differ from the monthly reference.")
    closes = (
        prices.filter(pl.col("ticker") == "SPY.US")
        .group_by(pl.col("date").dt.truncate("1mo").alias("holding_month"))
        .agg(pl.col("adjusted_close").last())
        .sort("holding_month")
        .select("holding_month", pl.col("adjusted_close").pct_change().alias("spy"))
    )
    for frame in (history, reference):
        joined = frame.join(closes, on="holding_month", how="left", validate="m:1")
        if (
            joined["spy"].null_count()
            or ((joined["benchmark_return"] - joined["spy"]).abs() > _TOLERANCE).any()
        ):
            raise ValueError("Source benchmark differs from SPY adjusted-close returns.")
    benchmark = reference.filter(pl.col("strategy") == "SPY")
    if ((benchmark["net_return"] - benchmark["benchmark_return"]).abs() > _TOLERANCE).any():
        raise ValueError("SPY monthly return differs from the benchmark.")


def load_selection_inputs(receipt_path: Path) -> SelectionInputs:
    """Read an explicit classical replay receipt without discovering any mutable run.

    The allocator receives only targets and price histories. Its own rolling
    windows must bound each decision separately on the SPY session calendar.
    The complete source returns are exposed in a separate keyed table for
    valuation after selection. No pending target is assigned a realized return.
    """
    receipt_path = receipt_path.resolve(strict=True)
    receipt = load_manifest(receipt_path)
    files, hashes = _verified_files(receipt_path, receipt)
    common = load_manifest(files["manifest.json"])
    cost_bps = _check_common_manifest(common, receipt, hashes)
    calendar = _calendar(receipt)
    history = pl.read_parquet(
        files["comparison_common_holdings.parquet"], columns=[*_INTENTS, *_RETURNS]
    ).filter(pl.col("strategy").is_in(_SOURCES))
    _require_calendar(history, calendar, list(_SOURCES))
    intents = history.select(_INTENTS)
    signals = pl.concat([intents, _live_signals(files, receipt, intents)]).sort([*_KEY, "strategy"])
    if signals.null_count().sum_horizontal().item() or (signals["target_weight"] <= 0).any():
        raise ValueError("Incomplete selection or nonpositive target weight.")
    validate_holdings(
        signals.with_columns(pl.lit(None, dtype=pl.Float64).alias(c) for c in _RETURNS)
    )
    prices = _snapshot_prices(files, hashes, receipt, signals)
    outcomes = _outcomes(history)
    reference = (
        pl.read_parquet(files["comparison_common_monthly.parquet"])
        .filter(pl.col("strategy").is_in([*_SOURCES, "SPY total return"]))
        .with_columns(pl.col("strategy").replace({"SPY total return": "SPY"}))
        .sort(["strategy", "holding_month"])
    )
    _require_calendar(reference, calendar, [*_SOURCES, "SPY"])
    _check_reference(history, reference, prices)
    return SelectionInputs(
        signals,
        outcomes,
        reference,
        prices,
        hashes,
        receipt["composition_id"],
        cost_bps,
        {**files, "models_receipt.json": receipt_path},
    )
