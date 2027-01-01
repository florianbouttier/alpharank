from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from shutil import disk_usage

from alpharank.data.publishing.snapshot_storage import copy_snapshot_file

_MIB = 1024**2


def _protected_paths(official: Path) -> tuple[Path, ...]:
    return (
        official / "raw",
        official / "target",
        official / "manifests" / "latest_run.json",
        official / "manifests" / "raw_store_quarantine.json",
        official.parent / "output",
    )


def _logical_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def ingestion_capacity(official_dir: Path, *, before_write: bool = False) -> dict[str, int]:
    """Estimate free bytes needed on the store volume without creating any files."""
    official = official_dir.resolve()
    volume = official
    while not volume.exists():
        volume = volume.parent
    sizes = {path: _logical_bytes(path) for path in _protected_paths(official)}
    backup = 0 if before_write else sum(sizes.values())
    output = sizes[official.parent / "output"]
    # Budget physical copies even on volumes that usually support copy-on-write.
    replacement = sizes[official / "target"] + output
    if not before_write:
        replacement += sizes[official / "raw"]
    replacement = max(replacement, 512 * _MIB)
    history = max(output, 256 * _MIB)
    acquisition = 0 if before_write else 256 * _MIB
    reserve = 512 * _MIB
    required = backup + replacement + history + acquisition + reserve
    free = disk_usage(volume).free
    return {
        "backup_bytes": backup,
        "replacement_bytes": replacement,
        "history_bytes": history,
        "acquisition_bytes": acquisition,
        "reserve_bytes": reserve,
        "required_bytes": required,
        "free_bytes": free,
        "shortfall_bytes": max(0, required - free),
    }


def require_ingestion_capacity(official_dir: Path, *, before_write: bool = False) -> None:
    """Block acquisition or publication when the store lacks free space."""
    budget = ingestion_capacity(official_dir, before_write=before_write)
    if budget["shortfall_bytes"]:
        phase = "before_write" if before_write else "before_acquisition"
        details = " ".join(f"{key}={value}" for key, value in budget.items())
        raise RuntimeError(f"Insufficient disk space {phase} at {official_dir}: {details}")


@dataclass(frozen=True)
class _ProtectedPath:
    live: Path
    backup: Path
    existed: bool


class OpenSourceStoreTransaction:
    """Rollback official mutable layers when an ingestion does not complete."""

    def __init__(self, *, official_dir: Path) -> None:
        self.official_dir = official_dir.resolve()
        self.root_dir = self.official_dir.parent
        transaction_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.transaction_dir = self.root_dir / "_transactions" / transaction_id
        self._protected: list[_ProtectedPath] = []
        self._history_children: set[str] = set()

    def __enter__(self) -> OpenSourceStoreTransaction:
        recover_interrupted_transactions(self.root_dir)
        self.transaction_dir.mkdir(parents=True, exist_ok=False)
        candidates = _protected_paths(self.official_dir)
        for index, live in enumerate(candidates):
            backup = self.transaction_dir / "backup" / str(index)
            existed = live.exists()
            if existed:
                _copy_path(live, backup)
            self._protected.append(_ProtectedPath(live=live, backup=backup, existed=existed))

        history_root = self.root_dir / "history" / "output"
        self._history_children = {path.name for path in history_root.iterdir()} if history_root.exists() else set()
        self._write_manifest("running")
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is None:
            self._write_manifest("committed")
            shutil.rmtree(self.transaction_dir)
            return False
        self.rollback()
        return False

    def rollback(self) -> None:
        for item in self._protected:
            _remove_path(item.live)
            if item.existed:
                _copy_path(item.backup, item.live)
        history_root = self.root_dir / "history" / "output"
        if history_root.exists():
            for path in history_root.iterdir():
                if path.name not in self._history_children:
                    _remove_path(path)
        self._write_manifest("rolled_back")
        shutil.rmtree(self.transaction_dir)

    def _write_manifest(self, status: str) -> None:
        payload = {
            "status": status,
            "official_dir": str(self.official_dir),
            "history_children_before": sorted(self._history_children),
            "protected_paths": [
                {
                    "live": str(item.live),
                    "backup": str(item.backup),
                    "existed": item.existed,
                }
                for item in self._protected
            ],
        }
        (self.transaction_dir / "transaction_manifest.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )


def recover_interrupted_transactions(root_dir: Path) -> None:
    transactions_root = root_dir / "_transactions"
    if not transactions_root.exists():
        return
    for transaction_dir in sorted(path for path in transactions_root.iterdir() if path.is_dir()):
        manifest_path = transaction_dir / "transaction_manifest.json"
        if not manifest_path.exists():
            shutil.rmtree(transaction_dir)
            continue
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("status") != "running":
            shutil.rmtree(transaction_dir)
            continue
        for item in payload.get("protected_paths", []):
            live = Path(item["live"])
            backup = Path(item["backup"])
            _remove_path(live)
            if item.get("existed"):
                _copy_path(backup, live)
        history_root = root_dir / "history" / "output"
        history_before = set(payload.get("history_children_before", []))
        if history_root.exists():
            for path in history_root.iterdir():
                if path.name not in history_before:
                    _remove_path(path)
        shutil.rmtree(transaction_dir)


def _copy_path(source: Path, destination: Path) -> None:
    if source.is_dir():
        def copy_file(src: str, dst: str) -> str:
            copy_snapshot_file(src, dst)
            return dst

        shutil.copytree(source, destination, copy_function=copy_file)
    else:
        copy_snapshot_file(source, destination)


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
