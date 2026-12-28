"""Publish a public simulation and a separate, local copy of the complete report."""

from __future__ import annotations

import hashlib
import json
from html import escape
from pathlib import Path
from typing import Any

from alpharank.reporting._performance_report_html import render_performance_report_html

# The site receives only market information. Never pass through allocation.json,
# which can contain amounts, quantities or private execution assumptions.
_FIELDS = (
    "ticker",
    "title",
    "sector",
    "activity",
    "isin",
    "ccy",
    "close",
    "weight",
    "rank",
    "votes",
    "prices",
    "note",
    "noteUrl",
)
_FUND_FIELDS = ("label", "url", "sectors", "overlap", "pe", "top", "euronext_url")
_STOCK_FIELDS = (
    "periodEnd",
    "filed",
    "url",
    "annualUrl",
    "comparisonUrl",
    "revenueTtm",
    "revenueGrowth",
    "revenueQuarter",
    "revenueQuarterGrowth",
    "netMargin",
    "epsTtm",
    "pe",
)


def _public_row(row: dict[str, Any], cutoff: str) -> dict[str, Any]:
    clean = {key: row[key] for key in _FIELDS if key in row}
    if max(row["prices"]) != cutoff:
        raise ValueError("Each market series must end at the decision close.")
    if "fund" in row:
        fund = row["fund"]
        if fund["as_of"] != cutoff:
            raise ValueError("Fund weights and closing dates differ.")
        clean["fund"] = {key: fund[key] for key in _FUND_FIELDS}
    else:
        facts = row["facts"]
        if not facts["periodEnd"] <= facts["filed"] < cutoff or facts["close"] != row["close"]:
            raise ValueError("Check filing availability and the reference price.")
        clean["facts"] = {key: facts[key] for key in _STOCK_FIELDS if key in facts}
    return clean


def public_review(market: dict[str, Any]) -> dict[str, Any]:
    """Project market inputs onto the account-free purchase review contract."""
    review = {key: market[key] for key in ("date", "windows", "spy", "fx", "fxUrl", "policy")}
    review["rows"] = [_public_row(row, market["date"]) for row in market["rows"]]
    return review


def _render_review(market: dict[str, Any], scenario: dict[str, Any] | None) -> str:
    review = public_review(market)
    if scenario is not None:
        review["scenario"] = scenario
    return render_performance_report_html(
        {"title": "AlphaRank · Avant achat", "purchase_review": review}
    )


def _attach_review(source: str, review: str) -> str:
    """Isolate styles and identifiers while preserving all historical panels and archives."""
    if source.count("<body>") != 1 or "const PAYLOAD_GZIP_BASE64=" not in source:
        raise ValueError("Expected a complete sealed AlphaRank HTML report.")
    section = (
        '<iframe id="purchase" title="Avant achat" style="border:0;width:100%;height:900px;'
        f'display:block" srcdoc="{escape(review, quote=True)}"></iframe>'
        '<script>(()=>{const frame=document.getElementById("purchase");'
        'frame.addEventListener("load",()=>{const body=frame.contentDocument.body;'
        'new ResizeObserver(()=>{frame.style.height=body.offsetHeight+"px"}).observe(body);'
        "});})();</script>"
        '<div style="padding:20px;text-align:center;background:#162844;color:white;'
        'font:600 16px system-ui">Recherche historique · Périmètre distinct de la simulation</div>'
    )
    return source.replace("<body>", "<body>" + section, 1)


def write_purchase_review(
    source_report: Path,
    market_json: Path,
    destination: Path,
    *,
    local_scenario: Path,
) -> None:
    """Write once. Only avant_achat.html can be copied to the site, never the private views.

    Require a complete source report, explicit dated market data and a local scenario
    (available EUR, retained shares, EUR reserve and USD per EUR). No broker access.
    """
    market = json.loads(market_json.read_text(encoding="utf-8"))
    scenario = json.loads(local_scenario.read_text(encoding="utf-8"))
    source = source_report.read_text(encoding="utf-8")
    public = _render_review(market, None)
    private = _render_review(market, scenario)
    complete = _attach_review(source, private)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    hashes = {
        "source_html": hashlib.sha256(source.encode()).hexdigest(),
        "market": hashlib.sha256(market_json.read_bytes()).hexdigest(),
    }
    for name, html in (
        ("avant_achat.html", public),
        ("mon_portefeuille.html", private),
        ("backtest_performance_report.html", complete),
    ):
        (destination / name).write_text(html, encoding="utf-8")
        hashes[name] = hashlib.sha256(html.encode()).hexdigest()
    manifest = {"cutoff": market["date"], "production": False, "sha256": hashes}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
