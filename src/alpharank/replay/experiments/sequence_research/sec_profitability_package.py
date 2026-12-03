"""Bind SEC profitability inputs and coverage to an explicit replay archive."""

from __future__ import annotations

from datetime import time
from pathlib import Path
from platform import python_version
from typing import Any

import polars as pl

from alpharank.data.contracts.feature_availability import load_filing_availability_policy
from alpharank.data.ingestion.storage import utc_now_iso, write_json
from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio.lineage import load_manifest
from alpharank.replay.experiments.sequence_research.sec_profitability import (
    FRESHNESS_DAYS,
    KEY,
    build_gross_profitability,
    unavailable_profitability,
    validate_profitability_policy,
)
from alpharank.replay.sector_allocation import build_market_signal_cutoffs

_ANNUAL_FACTS = "financials_sec_annual_facts.parquet"
_ISSUER_INTERVALS = "sec_issuer_identity_intervals.parquet"
_REQUIRED_CONTEXTS = {
    "financials_sec_companyfacts.parquet": [
        "accepted_at",
        "accession",
        "cik",
        "is_consolidated",
        "period_start",
        "unit",
    ],
    "financials_sec_filing.parquet": [
        "accepted_at",
        "cik",
        "is_consolidated",
        "period_start",
        "unit",
    ],
}


def run_sequence_profitability(
    common_dir: Path,
    filing_policy_path: Path,
    output_dir: Path,
    *,
    decision_universe_path: Path | None = None,
) -> dict[str, Any]:
    """Record research features or a hash-bound fail-closed coverage receipt."""
    common_path = common_dir / "manifest.json"
    common = load_manifest(common_path)
    if not common["comparison_eligible"]:
        raise ValueError("SEC profitability requires a sealed common research archive.")
    legacy = _verified_source(common["sources"]["legacy_run_manifest"])
    legacy_input = load_manifest(legacy)["runtime_provenance"]["data_identifiers"]
    snapshot_dir = legacy.parent / "input_snapshot"
    snapshot_path = snapshot_dir / "snapshot_manifest.json"
    snapshot = load_manifest(snapshot_path)
    if snapshot["composition_id"] != legacy_input["input_snapshot_id"]:
        raise ValueError("SEC profitability snapshot differs from the sealed Legacy input.")
    sec_manifest = _verified_source(
        {
            "path": snapshot_dir / "lineage/sec/manifest.json",
            "sha256": snapshot["source_packages"]["sec"]["manifest_sha256"],
        }
    )
    raw_sources = load_manifest(sec_manifest)["raw_sources"]
    market_prices = _verified_source(
        {
            "path": snapshot_dir / "SP500Price.parquet",
            "sha256": legacy_input["source_input_sha256"]["sp500_price"],
        }
    )
    decisions, references = _decision_keys(common, decision_universe_path)
    cutoffs = build_market_signal_cutoffs(pl.read_parquet(market_prices), local_cutoff=time(16))
    decisions = decisions.join(cutoffs, on="decision_month", how="left", validate="m:1")
    policy = load_filing_availability_policy(filing_policy_path)
    validate_profitability_policy(policy)
    contexts = _audit_normalized_sources(raw_sources)
    evidence, supplemental = _profitability_evidence(decisions, raw_sources, policy)
    inputs = {
        "common_manifest": _reference(common_path),
        "legacy_run_manifest": _reference(legacy),
        "snapshot_manifest": _reference(snapshot_path),
        "sec_manifest": _reference(sec_manifest),
        "market_prices": _reference(market_prices),
        "filing_availability_policy": _reference(filing_policy_path),
        **references,
        **supplemental,
    }
    return _write_evidence(
        evidence,
        output_dir,
        record={
            "composition_id": snapshot["composition_id"],
            "sec_run_id": snapshot["source_packages"]["sec"]["run_id"],
            "inputs": inputs,
            "projected_raw_contexts": contexts,
            "availability_policy_id": policy["policy_id"],
            "freshness_days": FRESHNESS_DAYS,
            "market_cutoff": "16:00 America/New_York on the last observed sealed SPY session",
            "decision_universe": "common_sealed_oos"
            if decision_universe_path is None
            else "explicit_research_grid",
        },
    )


def _decision_keys(
    common: dict[str, Any], decision_universe_path: Path | None
) -> tuple[pl.DataFrame, dict[str, Any]]:
    if decision_universe_path is not None:
        return pl.read_parquet(decision_universe_path, columns=KEY), {
            "decision_universe": _reference(decision_universe_path),
        }
    predictions = _verified_source(common["sources"]["boosting_predictions"])
    monthly = _verified_source(common["artifacts"]["monthly_parquet"])
    journal = _verified_source(common["artifacts"]["terminal_entry_journal"])
    months = (
        pl.read_parquet(monthly).filter(pl.col("strategy") == "Legacy").select("decision_month")
    )
    rejects = pl.read_parquet(journal, columns=KEY)
    decisions = (
        pl.read_parquet(predictions, columns=KEY)
        .join(months, on="decision_month", how="semi")
        .join(rejects, on=KEY, how="anti")
    )
    if decisions.height != common["terminal_entry_gate"]["completed_predictions_after_gate"]:
        raise ValueError("SEC profitability decision keys differ from the sealed common universe.")
    return decisions, {
        "predictions": _reference(predictions),
        "common_monthly": _reference(monthly),
        "terminal_entries": _reference(journal),
    }


def _audit_normalized_sources(raw_sources: dict[str, Any]) -> dict[str, Any]:
    audited = {}
    for name, context_columns in _REQUIRED_CONTEXTS.items():
        path = _verified_source(raw_sources[name])
        schema = pl.read_parquet_schema(path)
        audited[name] = _reference(path) | {
            "missing_context_columns": sorted(set(context_columns) - set(schema)),
            "accession_dtype": str(schema.get("accession_number")),
        }
    return audited


def _profitability_evidence(
    decisions: pl.DataFrame, sources: dict[str, Any], policy: dict[str, Any]
) -> tuple[pl.DataFrame, dict[str, Any]]:
    if _ANNUAL_FACTS not in sources or _ISSUER_INTERVALS not in sources:
        blocked = unavailable_profitability(
            decisions.with_columns(pl.lit(None, dtype=pl.String).alias("cik")),
            status="blocked_unverified_annual_source",
        )
        return blocked, {}
    facts_path = _verified_source(sources[_ANNUAL_FACTS])
    identities_path = _verified_source(sources[_ISSUER_INTERVALS])
    identities = _resolve_issuers(decisions, pl.read_parquet(identities_path))
    selected = build_gross_profitability(
        identities, pl.read_parquet(facts_path), filing_policy=policy
    )
    return selected, {
        "annual_facts": _reference(facts_path),
        "issuer_identity": _reference(identities_path),
    }


def _resolve_issuers(decisions: pl.DataFrame, identities: pl.DataFrame) -> pl.DataFrame:
    timeline = identities.select("ticker", "cik", "known_at", "effective_from", "effective_until")
    if any(timeline.schema[column] != pl.Date for column in ("effective_from", "effective_until")):
        raise ValueError("SEC issuer validity intervals require date bounds.")
    known = timeline.schema["known_at"]
    if not isinstance(known, pl.Datetime) or known.time_zone != "UTC":
        raise ValueError("SEC issuer knowledge requires UTC timestamps.")
    day = pl.col("decision_at").dt.convert_time_zone("America/New_York").dt.date()
    resolved = (
        decisions.join(timeline, on="ticker", how="inner")
        .filter(
            (pl.col("known_at") <= pl.col("decision_at"))
            & (pl.col("effective_from") <= day)
            & (pl.col("effective_until").is_null() | (day < pl.col("effective_until")))
        )
        .select(*KEY, "cik")
        .unique()
    )
    return decisions.join(resolved, on=KEY, how="left", validate="1:1")


def _verified_source(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if sha256_path(path) != record["sha256"]:
        raise ValueError(f"SEC profitability input hash differs from its manifest: {path}.")
    return path


def _reference(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": sha256_path(path)}


def _write_evidence(
    evidence: pl.DataFrame, output_dir: Path, *, record: dict[str, Any]
) -> dict[str, Any]:
    coverage = (
        evidence.group_by("decision_month", "status")
        .len(name="rows")
        .sort("decision_month", "status")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    feature_path = output_dir / "gross_profitability.parquet"
    coverage_path = output_dir / "coverage_by_month.parquet"
    evidence.write_parquet(feature_path)
    coverage.write_parquet(coverage_path)
    available_rows = evidence["gross_profitability"].is_not_null().sum()
    receipt = {
        "schema_version": 1,
        "generated_at_utc": utc_now_iso(),
        "runtime": {"python": python_version(), "polars": pl.__version__},
        "implementation_sha256": {
            name: sha256_path(Path(__file__).with_name(name))
            for name in ("sec_profitability.py", "sec_profitability_package.py")
        },
        "status": "research_available"
        if available_rows
        else "blocked_no_proven_annual_profitability",
        "decision_rows": evidence.height,
        "decision_months": evidence["decision_month"].n_unique(),
        "available_rows": available_rows,
        "status_counts": evidence.group_by("status").len(name="rows").sort("status").to_dicts(),
        "promotion_eligible": False,
        "artifacts": {"features": _reference(feature_path), "coverage": _reference(coverage_path)},
        **record,
    }
    write_json(output_dir / "manifest.json", receipt)
    return receipt
