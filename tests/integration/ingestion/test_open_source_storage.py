from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from alpharank.data.ingestion import transaction
from alpharank.data.ingestion.orchestration import run_open_source_ingestion
from alpharank.data.ingestion.storage import (
    acquire_process_json_lock,
    release_json_lock,
    try_acquire_json_lock,
    upsert_parquet,
)


def test_capacity_accounts_for_physical_backup_replacement_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    official = tmp_path / "official"
    volumes = [(official / "raw", 20), (official / "target", 40), (tmp_path / "output", 8)]
    for folder, size in volumes:
        folder.mkdir(parents=True)
        with (folder / "file").open("wb") as stream:
            stream.truncate(size * 1024**2)
    history = tmp_path / "history"
    history.mkdir()
    (history / "proof").write_text("unchanged")
    report = transaction.ingestion_capacity(official)
    assert report["backup_bytes"] == 68 * 1024**2
    assert report["history_bytes"] == 256 * 1024**2
    required = report["required_bytes"]
    monkeypatch.setattr(transaction, "disk_usage", lambda _: SimpleNamespace(free=required))
    transaction.require_ingestion_capacity(official)
    monkeypatch.setattr(transaction, "disk_usage", lambda _: SimpleNamespace(free=required - 1))
    with pytest.raises(RuntimeError, match="shortfall_bytes=1"):
        transaction.require_ingestion_capacity(official)
    second = transaction.ingestion_capacity(official, before_write=True)
    assert second["backup_bytes"] == second["acquisition_bytes"] == 0
    assert second["required_bytes"] < required
    with (tmp_path / "output" / "file").open("wb") as stream:
        stream.truncate(300 * 1024**2)
    assert transaction.ingestion_capacity(official)["history_bytes"] == 300 * 1024**2
    monkeypatch.setattr(transaction, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="before_write"):
        transaction.require_ingestion_capacity(official, before_write=True)
    assert (history / "proof").read_text() == "unchanged"


def test_low_space_blocks_ingestion_before_transaction_or_transport_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    cache = root / "_cache"
    cache.mkdir(parents=True)
    (cache / "sentinel").write_text("preserved")
    monkeypatch.setattr(transaction, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="Insufficient disk space.*before_acquisition"):
        run_open_source_ingestion(live_dir=root / "official", tickers=("AAPL",))
    assert list(root.iterdir()) == [cache]
    assert (cache / "sentinel").read_text() == "preserved"


def test_capacity_cli_is_read_only_for_a_new_store(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[3] / "scripts/open_source/ingestion/run_ingestion.py"
    result = subprocess.run(
        [sys.executable, str(script), "--check-capacity", "--live-dir", str(tmp_path / "new")],
        capture_output=True,
        text=True,
        check=False,
    )
    budget = json.loads(result.stdout)
    assert result.returncode == int(budget["shortfall_bytes"] > 0)
    assert budget["required_bytes"] > 0
    assert not list(tmp_path.iterdir())


def test_upsert_parquet_replaces_overlapping_keys_with_latest_row(tmp_path: Path) -> None:
    path = tmp_path / "prices.parquet"
    first = pl.DataFrame(
        {
            "ticker": ["AAPL.US", "MSFT.US"],
            "date": ["2025-01-01", "2025-01-01"],
            "adjusted_close": [1.0, 2.0],
            "source": ["yfinance", "yfinance"],
            "ingested_at": ["2026-03-22T10:00:00+00:00", "2026-03-22T10:00:00+00:00"],
        }
    )
    second = pl.DataFrame(
        {
            "ticker": ["AAPL.US"],
            "date": ["2025-01-01"],
            "adjusted_close": [3.0],
            "source": ["yfinance"],
            "ingested_at": ["2026-03-22T11:00:00+00:00"],
        }
    )

    upsert_parquet(path, first, key_cols=["ticker", "date", "source"], order_cols=["ingested_at"])
    merged = upsert_parquet(path, second, key_cols=["ticker", "date", "source"], order_cols=["ingested_at"])

    assert merged.height == 2
    assert merged.filter(pl.col("ticker") == "AAPL.US")["adjusted_close"].to_list() == [3.0]


def test_json_lock_blocks_live_pid_and_can_be_released(tmp_path: Path) -> None:
    lock_path = tmp_path / "nightly.lock.json"
    acquired, existing = try_acquire_json_lock(lock_path, {"pid": os.getpid(), "started_at": "2026-03-23T23:00:00"})
    assert acquired is True
    assert existing is None

    acquired_again, existing_again = try_acquire_json_lock(lock_path, {"pid": os.getpid(), "started_at": "2026-03-23T23:05:00"})
    assert acquired_again is False
    assert existing_again is not None
    assert existing_again["pid"] == os.getpid()

    release_json_lock(lock_path)
    acquired_after_release, existing_after_release = try_acquire_json_lock(
        lock_path,
        {"pid": os.getpid(), "started_at": "2026-03-23T23:10:00"},
    )
    assert acquired_after_release is True
    assert existing_after_release is None


def test_json_lock_reclaims_stale_pid(tmp_path: Path) -> None:
    lock_path = tmp_path / "nightly.lock.json"
    lock_path.write_text('{"pid": 999999, "started_at": "2026-03-23T22:00:00"}', encoding="utf-8")

    acquired, existing = try_acquire_json_lock(lock_path, {"pid": os.getpid(), "started_at": "2026-03-23T23:00:00"})

    assert acquired is True
    assert existing is None


def test_process_lock_fails_closed_when_publication_is_running(tmp_path: Path) -> None:
    lock_path = tmp_path / "nightly.lock.json"
    acquired, _ = try_acquire_json_lock(
        lock_path,
        {"pid": os.getpid(), "operation": "nightly_ingestion"},
    )
    assert acquired is True

    try:
        with pytest.raises(RuntimeError, match="already locked"):
            acquire_process_json_lock(lock_path, operation="price_refresh")
    finally:
        release_json_lock(lock_path)
