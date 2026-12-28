"""Re-render all economic versions without worksheets, local paths or account data."""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path
from typing import Any

from alpharank.governance_contracts.common import sha256_path
from alpharank.reporting._performance_report_html import render_performance_report_html
from alpharank.reporting.strategy_analysis.dataset import read_performance_payload


def _published_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Only share canonical research bodies, never prepend a personal sizing sheet."""
    if {"purchase_review", "scenario", "account", "budget", "locked"} & payload.keys():
        raise ValueError("Private fields found in historical report.")
    lineage = json.dumps(payload["lineage"], ensure_ascii=False)
    lineage = re.sub(r'/(?:Users|home)/[^/"]+/alpharank/', "", lineage)
    cleaned = payload | {"lineage": json.loads(lineage)}
    serialized = json.dumps(cleaned, ensure_ascii=False)
    if re.search(r'"(?:scenario|budget|locked|quantity|account|purchase_review)"\s*:', serialized):
        raise ValueError("Private fields found in historical report.")
    if re.search(r"/(?:Users|home)/|positions_privees|mon_portefeuille\.html", serialized):
        raise ValueError("Unresolved local path in public backtest.")
    return cleaned


def _archives(source: Path, payload: dict[str, Any]) -> dict[str, str]:
    versions = payload["analysis"]["versions"]
    ids = {row["id"] for row in versions["entries"]} - {versions["current_version_id"]}
    if ids != set(payload["analysis"]["offline_versions"]):
        raise ValueError("Incomplete offline versions.")
    raw = source.read_bytes()
    result = {}
    for entry in re.finditer(rb'id="archive-(bt-[a-f0-9]+)">([^<]+)</script>', raw):
        key = entry[1].decode("ascii")
        item = json.loads(gzip.decompress(base64.b64decode(entry[2], validate=True)))
        if item["analysis"]["versions"]["current_version_id"] != key or key in result:
            raise ValueError("Inconsistent archive identity.")
        clean = json.dumps(
            _published_payload(item), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        result[key] = base64.b64encode(
            gzip.compress(clean.encode(), compresslevel=5, mtime=0)
        ).decode()
    if set(result) != ids:
        raise ValueError("The published report must preserve all economic versions.")
    return result


def build_public_report(root: Path, output: Path) -> dict[str, Any]:
    """Export a new immutable complete HTML from the hashed, pre-account replay only."""
    name = "rapport/backtest_performance_report.html"
    source = root / name
    manifest = json.loads((root / "manifest.json").read_bytes())
    expected = manifest["hashes"][name]
    if sha256_path(source) != expected:
        raise ValueError("Unexpected report SHA-256.")
    payload = _published_payload(read_performance_payload(source))
    if payload["lineage"]["composition_id"] != manifest["composition_id"]:
        raise ValueError("Historical composition mismatch.")
    versions = payload["analysis"]["versions"]
    destination = output / f"backtest-{expected[:16]}.html"
    receipt = destination.with_suffix(".json")
    stored = None
    if not destination.exists() and not receipt.exists():
        html = render_performance_report_html(payload, offline_versions=_archives(source, payload))
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(html)
        digest = sha256_path(destination)
    else:
        stored = json.loads(receipt.read_bytes())
        digest = sha256_path(destination)
    metadata = {
        "file": destination.name,
        "sha256": digest,
        "source_sha256": expected,
        "versions": versions["entries"],
        "default": versions["current_version_id"],
    }
    if receipt.exists():
        if metadata != stored:
            raise ValueError("Invalid cached public report or metadata.")
    else:
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream)
    return metadata
