"""Contract checks for the public home and its immutable attachments."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from alpharank.reporting.strategy_analysis import portal, public_report


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def test_selection_reconciles_votes_ranks_and_excludes_zero_weight_rows() -> None:
    def row(ticker: str, weight: float, votes: int = 0, rank: int = 0) -> dict:
        return dict(ticker=ticker, weight=weight, votes=votes, rank=rank)

    rows = [row("CSPX.AS", 0.4), row("IMEU.AS", 0.2), row("X", 0.4, 2, 1), row("NVDA", 0)]
    legacy, boost = {"X": (1, 2)}, {"X": (1, 1)}
    target = portal._target(rows, legacy, boost)
    assert len(target) == 3
    assert target[1] == dict(ticker="X", weight=0.4, source="Boosting Top 10 + Legacy")
    with pytest.raises(ValueError, match="Inconsistent"):
        portal._target(rows, legacy, {"X": (1, 2)})
    with pytest.raises(ValueError, match="Missing"):
        portal._target(rows[1:], legacy, boost)


def test_divergent_replay_cannot_be_joined_to_newer_market(tmp_path: Path) -> None:
    (tmp_path / "livraison").mkdir()
    proof = {
        "production": False,
        "cutoff": "2026-03-16",
        "sha256": {"market": _write(tmp_path / "market.json", "{}"), "source_html": "a"},
    }
    _write(tmp_path / "livraison/manifest.json", json.dumps(proof))
    receipt = dict(
        kind="synthetic_month_end_partial_rescore", production=False, source_candidate="other"
    )
    _write(tmp_path / "receipt.json", json.dumps(receipt))
    with pytest.raises(ValueError, match="Incompatible"):
        portal._proposal(
            tmp_path,
            tmp_path,
            {"months": [{}], "composition_id": "snapshot"},
            {"source_sha256": "a"},
        )


def test_selection_respects_variable_legacy_size_and_sealed_weights(tmp_path: Path) -> None:
    file = tmp_path / "legacy.csv"
    digest = _write(file, "ticker,weight,n_models\nA.US,0.5,2\nB.US,0.5,2\n")
    receipt = {"hashes": {file.name: digest}}
    assert portal._selection(tmp_path, receipt, file.name, "n_models") == {
        "A": (0.5, 2),
        "B": (0.5, 2),
    }
    _write(file, "ticker,weight,n_models\nA.US,1,1")
    with pytest.raises(ValueError, match="Unverified"):
        portal._selection(tmp_path, receipt, file.name, "n_models")


def test_archive_is_deterministic_and_rejects_unexpected_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(portal, "_PUBLIC_COLUMNS", {"01-cible/legacy.csv": "ticker,weight"})
    file = tmp_path / "legacy.csv"
    digest = _write(file, "ticker,weight\nX,1")
    _write(tmp_path / "manifest.json", '{"composition_id":"x"}')
    proposal = {"proofs": {"legacy.csv": digest}, "signal": {"signal": "2026-03-15"}}
    info = portal._data_archive(tmp_path, tmp_path, tmp_path, proposal)
    assert info == portal._data_archive(tmp_path, tmp_path, tmp_path, proposal)
    with zipfile.ZipFile(tmp_path / info["file"]) as z:
        assert z.namelist() == ["01-cible/legacy.csv", "manifest.json"]
        assert z.read("01-cible/legacy.csv") == file.read_bytes()
    proposal["proofs"]["legacy.csv"] = _write(file, "ticker,weight,account\nX,1,secret")
    with pytest.raises(ValueError, match="schema"):
        portal._data_archive(tmp_path, tmp_path, tmp_path, proposal)


def test_pointer_refuses_rollback_and_corrupt_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(portal, "render_performance_report_html", lambda _: "test page")
    item = {"file": "example", "sha256": "d"}
    data = {
        "signal": {"signal": "2026-03-20"},
        "history": {"composition_id": "abc"},
        "report": item,
        "data": item,
    }
    result = portal._publish(tmp_path, data)
    pointer = tmp_path / "current.json"
    assert result == json.loads(pointer.read_bytes())
    _write(tmp_path / result["index"]["file"], "wrong")
    with pytest.raises(ValueError, match="Corrupt"):
        portal._publish(tmp_path, data)
    data["signal"]["signal"] = "2026-03-19"
    with pytest.raises(ValueError, match="newer"):
        portal._publish(tmp_path, data)
    assert result == json.loads(pointer.read_bytes())


def test_complete_report_sanitizes_archives_and_rejects_missing_versions(tmp_path: Path) -> None:
    path = tmp_path / "report.html"
    entry = {
        "lineage": {"file": "/home/joe/alpharank/outputs/run"},
        "analysis": {"versions": {"current_version_id": "bt-abc"}},
    }
    encoded = base64.b64encode(gzip.compress(json.dumps(entry).encode())).decode()
    _write(path, f'<script id="archive-bt-abc">{encoded}</script>')
    version = {"current_version_id": "bt-123", "entries": [{"id": "bt-123"}, {"id": "bt-abc"}]}
    data = {"analysis": {"versions": version, "offline_versions": ["bt-abc"]}}
    archives = public_report._archives(path, data)
    decoded = json.loads(gzip.decompress(base64.b64decode(archives["bt-abc"])))
    assert decoded["lineage"]["file"] == "outputs/run"
    _write(path, "")
    with pytest.raises(ValueError, match="preserve"):
        public_report._archives(path, data)
    with pytest.raises(ValueError, match="Private"):
        public_report._published_payload({"scenario": {}})


def test_report_reuse_revalidates_both_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "rapport").mkdir()
    name = "rapport/backtest_performance_report.html"
    source = tmp_path / name
    digest = _write(source, "source")
    _write(
        tmp_path / "manifest.json", json.dumps({"composition_id": "snap", "hashes": {name: digest}})
    )
    version = {"current_version_id": "bt-abc", "entries": [{"id": "bt-abc"}]}
    data = {
        "lineage": {"composition_id": "snap"},
        "analysis": {"versions": version, "offline_versions": []},
    }
    monkeypatch.setattr(public_report, "read_performance_payload", lambda _: data)
    monkeypatch.setattr(public_report, "render_performance_report_html", lambda *a, **kw: "clean")
    info = public_report.build_public_report(tmp_path, tmp_path)
    assert public_report.build_public_report(tmp_path, tmp_path) == info
    _write(tmp_path / info["file"], "tampered")
    with pytest.raises(ValueError, match="cached"):
        public_report.build_public_report(tmp_path, tmp_path)
    _write(source, "new")
    with pytest.raises(ValueError, match="SHA-256"):
        public_report.build_public_report(tmp_path, tmp_path)


def test_provisional_mark_requires_the_exact_open_basket() -> None:
    pending = {
        "signal": "2026-03-31",
        "month": "2026-04",
        "positions": [{"ticker": "X", "weight": 1.0}],
    }
    row = {"mois": "2026-04", "signal": "2026-03-31", "titre": "X.US", "poids_total": "1,000000000"}
    portal._check_pending([row], pending)
    for wrong in ({"titre": "Y.US"}, {"poids_total": "0,990000000"}, {"signal": "2026-04-01"}):
        with pytest.raises(ValueError, match="Marked"):
            portal._check_pending([row | wrong], pending)
    with pytest.raises(ValueError, match="count"):
        portal._check_pending([row, row], pending)
    assert "return" not in pending


def test_nested_personal_inputs_must_not_appear_in_archive() -> None:
    with pytest.raises(ValueError, match="Private"):
        public_report._published_payload({"lineage": {}, "analysis": {"scenario": {"quantity": 1}}})
