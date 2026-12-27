"""Reproducible, research-only delivery of the frozen selection comparisons."""

from __future__ import annotations

import json
import os
import platform
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import polars as pl

from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio import (
    SPY_TOTAL_RETURN,
    portfolio_return_attribution,
    write_common_portfolio_artifacts,
)
from alpharank.portfolio.optimizers import DiversificationRule, SelectionPolicy
from alpharank.portfolio.optimizers.diagnostics import diversification_diagnostics
from alpharank.replay.experiments.selection_analysis import SelectionAnalysis, measure_selection
from alpharank.replay.experiments.selection_inputs import SelectionInputs, load_selection_inputs
from alpharank.replay.experiments.selection_replay import (
    ARMS,
    DIVERSIFIED_ARMS,
    SelectionReplay,
    replay_selection,
)
from alpharank.reporting.selection_comparison import write_selection_report

_POLICY = SelectionPolicy(strategy="Sharpe")
DEFAULT_MAX_WEIGHT = _POLICY.optimizer.max_weight
_ARCHIVE = ("allocations_usd.parquet", "taux_bce.parquet")
_REPORT = ("rapport/backtest_performance_report.html", "rapport/versions_catalog.json")


def verify_archive(
    directory: Path, manifest: str, files: tuple[str, ...], composition_id: str
) -> dict[str, str]:
    """Bind the specific files consumed to their archive and common snapshot."""
    path = directory / manifest
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["composition_id"] != composition_id:
        raise ValueError(f"Different snapshot in {manifest}.")
    hashes = {f"{directory.name}/{manifest}": sha256_path(path)}
    for item in files:
        relative = f"{directory.name}/{item}"
        expected = [digest for key, digest in meta["hashes"].items() if Path(key).match(relative)]
        hashes[relative] = sha256_path(directory / item)
        if expected != [hashes[relative]]:
            raise ValueError(f"Ambiguous or invalid SHA-256 for {relative}.")
    return hashes


def _source_records(
    inputs: SelectionInputs, portfolio_dir: Path, index_dir: Path, output_dir: Path
) -> list[dict[str, Any]]:
    """Record relative paths, types, exact content and sizes of all direct inputs."""
    paths, hashes = inputs.source_paths.copy(), inputs.hashes.copy()
    for folder, manifest, files in (
        (portfolio_dir, "manifest.json", _REPORT),
        (index_dir, "diagnostic_manifest.json", _ARCHIVE),
    ):
        verified = verify_archive(folder, manifest, files, inputs.composition_id)
        hashes.update(verified)
        paths.update({key: folder.parent / key for key in verified})
    records = []
    for role, path in sorted(paths.items()):
        schema = None
        if path.suffix == ".parquet":
            schema = {k: str(v) for k, v in pl.read_parquet_schema(path).items()}
        records.append(
            {
                "role": role,
                "path": os.path.relpath(path, output_dir),
                "bytes": path.stat().st_size,
                "sha256": hashes[role],
                "format": path.suffix.lstrip("."),
                "schema": schema,
            }
        )
    return records


def _runtime() -> dict[str, Any]:
    package = Path(__file__).resolve().parents[2]
    files = [
        *package.glob("portfolio/**/*.py"),
        *package.glob("portfolio/daily/*.mjs"),
        *package.glob("replay/experiments/selection_*.py"),
        *package.glob("reporting/strategy_analysis/*.py"),
        package / "reporting/selection_comparison.py",
        package / "reporting/_performance_report_html.py",
        package / "reporting/analysis_ui/client.bundle.js",
        package.parents[1] / "scripts/experiments/portfolio/run_selection_sharpe.py",
    ]
    return {
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "polars", "scipy", "scikit-learn")},
        "code_sha256": {
            str(p.relative_to(package.parents[1])): sha256_path(p) for p in sorted(files)
        },
    }


def _comparison(
    inputs: SelectionInputs,
    replay: SelectionReplay,
    analysis: SelectionAnalysis,
    policy: SelectionPolicy,
) -> dict[str, Any]:
    days = analysis.wealth["valuation_date"].to_list()
    targets = replay.targets.with_columns(pl.col(pl.Date).dt.to_string("%Y-%m-%d"))
    closed = replay.audit.sort("holding_month").head(-1)
    return {
        "composition_id": inputs.composition_id,
        "sources": ["Legacy · Frequency", "Boosting · Top 10"],
        "start": min(days).isoformat(),
        "end": max(days).isoformat(),
        "months": closed.height,
        "cost_bps": inputs.cost_bps,
        "lookback": policy.lookback,
        "minimum": policy.minimum,
        **asdict(policy.optimizer),
        "status_counts": dict(Counter(closed["status"].to_list())),
        "metrics": analysis.metrics,
        "annual": analysis.annual,
        "targets": targets.to_dicts(),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def _write_tables(output_dir: Path, replay: SelectionReplay, analysis: SelectionAnalysis) -> None:
    write_common_portfolio_artifacts(
        output_dir=output_dir,
        holdings=replay.holdings,
        monthly_returns=replay.monthly,
        prefix="selection",
        benchmark_metadata=asdict(SPY_TOTAL_RETURN),
    )
    attribution = portfolio_return_attribution(replay.holdings, replay.monthly)
    replay.targets.write_parquet(output_dir / "selection_targets.parquet")
    replay.targets.write_csv(output_dir / "poids.csv")
    replay.audit.write_csv(output_dir / "decisions.csv")
    attribution.write_csv(output_dir / "attribution_usd.csv")
    replay.daily.monthly_reconciliation.write_csv(output_dir / "rapprochement.csv")
    replay.daily.gaps.write_csv(output_dir / "cours_estimes.csv")
    analysis.wealth.write_parquet(output_dir / "valorisations.parquet")
    pl.from_dicts(analysis.metrics, infer_schema_length=None).write_csv(
        output_dir / "indicateurs.csv"
    )
    pl.from_dicts(analysis.annual, infer_schema_length=None).write_csv(output_dir / "annees.csv")


def diversification_controls(rule: DiversificationRule) -> dict[str, DiversificationRule]:
    """Turn on one term at a time around the same capped anchor."""
    cap = replace(rule, concentration=0.0, raw=0.0, active=0.0)
    return {
        "cap": cap,
        "concentration": replace(cap, concentration=rule.concentration),
        "raw": replace(cap, raw=rule.raw),
        "active": replace(cap, active=rule.active),
        "diversified": rule,
    }


def _risk_table(
    inputs: SelectionInputs,
    replay: SelectionReplay,
    policy: SelectionPolicy,
    rule: DiversificationRule,
    output_dir: Path,
) -> list[dict[str, Any]]:
    monthly = diversification_diagnostics(
        replay.targets, inputs.prices, ARMS | DIVERSIFIED_ARMS, policy, rule
    )
    monthly.write_csv(output_dir / "risques_par_mois.csv")
    closed = monthly.filter(pl.col("holding_month") < monthly["holding_month"].max())
    return (
        closed.group_by("strategy", maintain_order=True)
        .agg(
            pl.col(
                "max_weight", "hhi", "effective_count", "raw_exposure", "active_exposure"
            ).mean(),
            pl.col("raw_exposure").count().alias("pair_months"),
        )
        .to_dicts()
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectionStudy:
    """Sealed study inputs and a fresh destination for a single comparison."""

    models_receipt: Path
    portfolio_dir: Path
    index_dir: Path
    output_dir: Path

    def run(self, *, max_weight: float = DEFAULT_MAX_WEIGHT, diversify: bool = False) -> Path:
        """Apply one per-stock fraction to Sharpe and every requested risk control."""
        optimizer = replace(_POLICY.optimizer, max_weight=max_weight)
        return _run_study(self, replace(_POLICY, optimizer=optimizer), diversify)


def run_selection_study(
    *,
    models_receipt: Path,
    portfolio_dir: Path,
    index_dir: Path,
    output_dir: Path,
    diversify: bool = False,
) -> Path:
    """Preserve the original entry point and its default allocation policy."""
    return SelectionStudy(
        models_receipt=models_receipt,
        portfolio_dir=portfolio_dir,
        index_dir=index_dir,
        output_dir=output_dir,
    ).run(diversify=diversify)


def _run_study(study: SelectionStudy, policy: SelectionPolicy, diversify: bool) -> Path:
    """Verify inputs, run one declared policy, write the completion receipt last."""
    output_dir = study.output_dir
    if output_dir.exists():
        raise FileExistsError(output_dir)
    started = datetime.now(timezone.utc)
    inputs = load_selection_inputs(study.models_receipt)
    records = _source_records(inputs, study.portfolio_dir, study.index_dir, output_dir)
    runtime = _runtime()
    rule = DiversificationRule(max_weight=policy.optimizer.max_weight)
    controls = diversification_controls(rule) if diversify else None
    replay = replay_selection(inputs, policy, alternatives=controls)
    analysis = measure_selection(
        replay.daily.ledger, *(pl.read_parquet(study.index_dir / name) for name in _ARCHIVE)
    )
    comparison = _comparison(inputs, replay, analysis, policy)
    output_dir.mkdir(parents=True)
    _write_tables(output_dir, replay, analysis)
    if diversify:
        comparison.update(study="diversification", **asdict(rule))
        comparison["risk"] = _risk_table(inputs, replay, policy, rule, output_dir)
    _write_json(output_dir / "comparaison.json", comparison)
    report = write_selection_report(
        study.portfolio_dir / "rapport", output_dir / "rapport", comparison, started
    )
    manifest = {
        "task": "REPLAY-023" if diversify else "REPLAY-022",
        "alternatives": {key: asdict(value) for key, value in (controls or {}).items()},
        "publication_eligible": False,
        "model_refit": False,
        "composition_id": inputs.composition_id,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "sources": records,
        "policy": asdict(policy),
        "timing": "legacy_month_only",
        "valuation": "last_observed_mark_v1",
        "cost_bps": inputs.cost_bps,
        "closed_months": comparison["months"],
        "status_counts": comparison["status_counts"],
        "coverage": replay.daily.coverage,
        "max_source_errors": replay.source_errors,
        "max_endpoint_error": replay.daily.monthly_reconciliation["absolute_error"].max(),
        "max_mix_error": analysis.max_baseline_error,
        "hashes": {
            str(p.relative_to(output_dir)): sha256_path(p)
            for p in sorted(output_dir.rglob("*"))
            if p.is_file()
        },
    }
    _write_json(output_dir / "manifest.json", manifest)
    return report
