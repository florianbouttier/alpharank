"""Publish a small research home linked to a complete, account-free historical report."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import zipfile
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

from alpharank.governance_contracts.common import sha256_path
from alpharank.reporting._performance_report_html import render_performance_report_html
from alpharank.reporting.purchase_review import public_review
from alpharank.reporting.strategy_analysis.portfolio_history import load_portfolio_history
from alpharank.reporting.strategy_analysis.public_report import build_public_report


def _selection(root: Path, receipt: dict, name: str, column: str) -> dict:
    path = root / name
    if sha256_path(path) != receipt["hashes"][name]:
        raise ValueError(f"Unverified selection {name}.")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
        values = {
            r["ticker"].removesuffix(".US"): (float(r["weight"]), int(r[column])) for r in rows
        }
    if len(values) != len(rows) or any(x <= 0 or y <= 0 for x, y in values.values()):
        raise ValueError("Invalid or duplicate selection.")
    if column == "selection_rank" and sorted(v[1] for v in values.values()) != list(range(1, 11)):
        raise ValueError("Invalid Boosting ranks.")
    if not math.isclose(math.fsum(v[0] for v in values.values()), 1):
        raise ValueError("Expected a complete sleeve.")
    return values


def _target(rows: list[dict], legacy: dict, boost: dict) -> list[dict]:
    indices = {"CSPX.AS": (0.4, "S&P 500"), "IMEU.AS": (0.2, "Europe")}
    expected = indices.keys() | legacy.keys() | boost.keys()
    proposed = []
    for row in rows:
        key = row["ticker"]
        if row["weight"] == 0:
            continue
        left, votes = legacy.get(key, (0, 0))
        right, rank = boost.get(key, (0, 0))
        sources = [
            label for value, label in ((right, "Boosting Top 10"), (left, "Legacy")) if value
        ]
        weight, source = indices.get(key, (0.2 * (left + right), " + ".join(sources)))
        if not math.isclose(row["weight"], weight) or (votes, rank) != (row["votes"], row["rank"]):
            raise ValueError(f"Inconsistent research selection for {key}.")
        proposed.append({"ticker": key, "source": source, "weight": weight})
    if {r["ticker"] for r in proposed} != expected or len(proposed) != len(expected):
        raise ValueError("Missing or repeated proposed position.")
    return sorted(proposed, key=lambda row: (-row["weight"], row["ticker"]))


def _proposal(signal: Path, review: Path, history: dict, report: dict) -> dict:
    receipt = json.loads((signal / "receipt.json").read_bytes())
    proof = json.loads((review / "livraison/manifest.json").read_bytes())
    market_path = review / "market.json"
    if (
        proof["production"] is not False
        or proof["sha256"]["market"] != sha256_path(market_path)
        or proof["sha256"]["source_html"] != report["source_sha256"]
    ):
        raise ValueError("Market inputs do not match the reviewed replay.")
    previous = history["months"][-1]
    cutoff = date.fromisoformat(proof["cutoff"])
    if (
        receipt["kind"] != "synthetic_month_end_partial_rescore"
        or receipt["production"] is not False
        or receipt["source_candidate"] != history["composition_id"]
        or receipt["control_session"] != previous["signal"]
        or receipt["cutoff"][:10] != proof["cutoff"]
        or previous["month"] != proof["cutoff"][:7]
        or not re.fullmatch(r"REPLAY-[0-9]+", receipt["task"])
    ):
        raise ValueError("Incompatible decision calendar or snapshot.")
    clean = public_review(json.loads(market_path.read_bytes()))
    if clean["date"] != proof["cutoff"]:
        raise ValueError("Unexpected market cutoff.")
    legacy = _selection(signal, receipt, "legacy.csv", "n_models")
    boost = _selection(signal, receipt, "boost.csv", "selection_rank")
    month = (cutoff.replace(day=28) + timedelta(days=4)).isoformat()[:7]
    return {
        "review": clean,
        "signal": {
            "month": month,
            "signal": clean["date"],
            "positions": _target(clean["rows"], legacy, boost),
            "task": receipt["task"],
            "close": None,
            "return": None,
            "spy_return": None,
            "wealth": None,
            "spy": None,
            "estimated": None,
        },
        "proofs": {name: receipt["hashes"][name] for name in ("legacy.csv", "boost.csv")}
        | {"market": proof["sha256"]["market"]},
    }


def _marks_rows(root: Path, hashes: dict, name: str) -> list[dict]:
    matches = [digest for key, digest in hashes.items() if Path(key).name == name]
    path = root / name
    if matches != [sha256_path(path)]:
        raise ValueError(f"Unverified provisional mark {name}.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def _check_pending(rows: list[dict], pending: dict) -> None:
    selected = [r for r in rows if r["mois"] == pending["month"]]
    by_ticker = {r["titre"].removesuffix(".US"): r for r in selected}
    if len(selected) != len(pending["positions"]) or len(by_ticker) != len(selected):
        raise ValueError("Inconsistent marked position count.")
    for row in pending["positions"]:
        mark = by_ticker.get(row["ticker"])
        if not mark or mark["signal"] != pending["signal"]:
            raise ValueError("Marked position or decision date mismatch.")
        weight = float(mark["poids_total"].replace(",", "."))
        if not math.isclose(weight, row["weight"], rel_tol=0, abs_tol=5.1e-10):
            raise ValueError("Marked weights disagree with the replay.")


def _provisional(root: Path, history: dict, cutoff: str) -> dict:
    """Expose the dated in-flight mark separately, never extend the historical series."""
    pending = history["months"][-1]
    manifest = json.loads((root / "manifest.json").read_bytes())
    expected = {
        "publication_eligible": False,
        "kind": "retrospective_research_only",
        "reference_monthly_signal": pending["signal"],
        "composition_id": history["composition_id"],
        "marked_through": cutoff,
        "portfolio": {
            "Legacy · Frequency": 0.2,
            "Boosting · Top 10": 0.2,
            "SPY · Total return": 0.4,
            "Europe · VGK": 0.2,
        },
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected provisional replay.")
    year = cutoff[:4]
    hashes = manifest["hashes"]
    _check_pending(_marks_rows(root, hashes, f"portefeuilles_{year}.csv"), pending)
    marks = _marks_rows(root, hashes, "performance_mensuelle.csv")
    matches = [r for r in marks if r["mois"] == pending["month"] and r["devise"] == "EUR"]
    if len(matches) != 1:
        raise ValueError("Expected one provisional mark.")
    row = matches[0]
    if (row["statut"], row["signal"], row["cloture"]) != ("provisoire", pending["signal"], cutoff):
        raise ValueError("Inconsistent provisional dates or status.")
    return {
        "month": pending["month"],
        "as_of": cutoff,
        "portfolio": float(row["portefeuille"].replace(",", ".")),
        "spy": float(row["SPY"].replace(",", ".")),
        "sha256": sha256_path(root / "performance_mensuelle.csv"),
    }


_PUBLIC_COLUMNS = {
    "01-cible/legacy.csv": ("ticker,weight,n_models,sources"),
    "01-cible/boost.csv": ("ticker,weight,selection_rank,score"),
    "02-decisions/decisions.csv": (
        "strategy,decision_month,holding_month,signal_date,first_return_date,"
        "last_return_date,observations,status,candidate_count,selected_count,"
        "sharpe_status,sharpe_expected_sharpe,sharpe_selected_count"
    ),
    "02-decisions/poids.csv": (
        "decision_month,holding_month,ticker,signal_date,sources,original,equal,sharpe,"
        "cap,concentration,raw,active,diversified,status,observations"
    ),
    "02-decisions/risques_par_mois.csv": (
        "holding_month,strategy,observations,max_weight,hhi,effective_count,raw_exposure,"
        "active_exposure"
    ),
    "03-resultats/indicateurs.csv": (
        "scope,currency,strategy,period,total_return,cagr,annualized_volatility,sharpe,"
        "max_drawdown,sortino,calmar,annualized_excess_return,tracking_error,"
        "information_ratio,beta,alpha,correlation,benchmark_hit_rate,var_95,cvar_95,omega,"
        "up_capture,down_capture,skewness,excess_kurtosis,positive_day_rate,"
        "total_turnover,annualized_turnover,total_transaction_cost,"
        "annualized_transaction_cost,average_monthly_turnover,average_positions,"
        "minimum_positions,maximum_positions,average_maximum_position_weight,"
        "maximum_single_name_weight,average_maximum_sector_weight,maximum_sector_weight,"
        "complete_years,unavailable_years,years_beating_benchmark,worst_year_return,"
        "worst_year_excess,observations,missing_closes,estimated_closes"
    ),
    "03-resultats/annees.csv": ("scope,currency,strategy,year,total_return"),
    "03-resultats/selection_annual.csv": (
        "strategy,year,months,is_full_calendar_year,annual_return"
    ),
    "03-resultats/selection_monthly.csv": (
        "strategy,decision_month,holding_month,gross_return,turnover,transaction_cost,"
        "cost_scenario_id,spread_cost,slippage_cost,impact_cost,commission_cost,fx_cost,"
        "net_return,benchmark_return,active_return,relative_return,n_positions,"
        "maximum_position_weight,maximum_sector_weight,sector_count"
    ),
    "03-resultats/selection_performance.csv": (
        "strategy,start_holding_month,end_holding_month,months,total_return,cagr,"
        "annualized_volatility,sharpe,max_drawdown,positive_month_rate,risk_free_rate,"
        "worst_full_calendar_year,worst_full_calendar_year_return,full_calendar_years"
    ),
    "03-resultats/attribution_usd.csv": (
        "strategy,decision_month,holding_month,component,component_type,target_weight,"
        "effective_weight,realized_return,simple_return_contribution,"
        "log_return_contribution,monthly_net_return"
    ),
    "04-controles/cours_estimes.csv": ("ticker,valuation_date,holding_month,mark_date,mark_value"),
    "04-controles/rapprochement.csv": (
        "strategy,holding_month,sealed_return,observed_return,valuation_return,"
        "return_drift,absolute_error,status"
    ),
}


def _public_csv(path: Path, expected: str, columns: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unverified data file {path.name}.")
    if raw.splitlines()[0] != columns.encode():
        raise ValueError(f"Unexpected public schema for {path.name}.")
    if re.search(rb"/(?:home|Users)/|positions_privees|IBKR|mon_portefeuille", raw):
        raise ValueError("Unexpected private data in research export.")
    return raw


def _data_archive(replay: Path, signal: Path, output: Path, proposal: dict) -> dict:
    """Export a deterministic, schema-checked subset of two signed-off research packages."""
    manifest = json.loads((replay / "manifest.json").read_bytes())
    buf = BytesIO()
    checksums = {}
    with zipfile.ZipFile(buf, "w") as archive:
        for name, columns in _PUBLIC_COLUMNS.items():
            root, hashes = (
                (signal, proposal["proofs"])
                if name.startswith("01-")
                else (replay, manifest["hashes"])
            )
            path = root / Path(name).name
            checksums[name] = hashes[path.name]
            raw = _public_csv(path, checksums[name], columns)
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
        summary = {
            "composition_id": manifest["composition_id"],
            "cutoff": proposal["signal"]["signal"],
            "production": False,
            "sha256": checksums,
        }
        archive.writestr(zipfile.ZipInfo("manifest.json"), json.dumps(summary, indent=2))
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    destination = output / f"donnees-{digest[:16]}.zip"
    if not destination.exists():
        with destination.open("xb") as stream:
            stream.write(buf.getvalue())
    if sha256_path(destination) != digest:
        raise ValueError("Corrupt research archive.")
    return {"file": destination.name, "sha256": digest, "entries": list(checksums)}


def _publish(output: Path, portal: dict) -> dict:
    cutoff = portal["signal"]["signal"]
    pointer = output / "current.json"
    if pointer.exists() and json.loads(pointer.read_bytes())["cutoff"] > cutoff:
        raise ValueError("Refusing to replace a newer portfolio.")
    page = render_performance_report_html(
        {"title": "AlphaRank · Portefeuilles", "portfolioPortal": portal}
    )
    digest = hashlib.sha256(page.encode()).hexdigest()
    index = output / f"accueil-{digest[:16]}.html"
    if not index.exists():
        with index.open("x", encoding="utf-8") as stream:
            stream.write(page)
    if sha256_path(index) != digest:
        raise ValueError("Corrupt immutable homepage.")
    manifest = {
        "schema_version": 1,
        "cutoff": cutoff,
        "composition_id": portal["history"]["composition_id"],
        "index": {"file": index.name, "sha256": digest},
        "data": {key: portal["data"][key] for key in ("file", "sha256")},
        "report": {key: portal["report"][key] for key in ("file", "sha256")},
    }
    record = index.with_suffix(".json")
    serialized = json.dumps(manifest, indent=2) + "\n"
    if not record.exists():
        with record.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
    if record.read_text(encoding="utf-8") != serialized:
        raise ValueError("Inconsistent publication receipt.")
    staging = output / ".current.json.tmp"
    staging.write_text(serialized, encoding="utf-8")
    staging.replace(pointer)
    return manifest


def build_portfolio_portal(
    replay: Path, signal: Path, review: Path, output: Path, marks: Path | None = None
) -> dict[str, Any]:
    """Verify the three upstream receipts before atomically moving the home pointer."""
    output.mkdir(parents=True, exist_ok=True)
    history = load_portfolio_history(replay)
    report = build_public_report(replay, output)
    proposal = _proposal(signal, review, history, report)
    if marks is not None:
        proposal["provisional"] = _provisional(marks, history, proposal["signal"]["signal"])
    data = _data_archive(replay, signal, output, proposal)
    return _publish(output, {"history": history, "report": report, "data": data, **proposal})
