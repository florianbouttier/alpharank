#!/usr/bin/env python3
"""Verify or regenerate dependency views from pyproject.toml."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from alpharank.quality.dependencies import (
    compile_production_lock,
    dependency_sync_report,
    load_dependency_source,
    write_dependency_views,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--compile-legacy-lock", metavar="TARGET")
    parser.add_argument("--constraints", type=Path, help="Optional pins for uv pip compile")
    args = parser.parse_args()

    root = args.root.resolve()
    if args.compile_legacy_lock:
        target = args.compile_legacy_lock
        path = root / f"requirements-legacy-{target}.lock"
        lock = compile_production_lock(root, target, constraints=args.constraints)
        if args.write:
            path.write_text(lock, encoding="utf-8")
        print(json.dumps({"file": path.name, "sha256": hashlib.sha256(lock.encode()).hexdigest()}))
        if path.read_text(encoding="utf-8") != lock:
            raise SystemExit("Generated dependency lock differs")
        return
    if args.constraints:
        parser.error("--constraints requires --compile-legacy-lock")
    source = load_dependency_source(root / "pyproject.toml")
    requirements = root / "requirements.txt"
    environment = root / "environment.yml"
    if args.write:
        write_dependency_views(
            source,
            requirements_path=requirements,
            environment_path=environment,
        )
    report = dependency_sync_report(
        source,
        requirements_path=requirements,
        environment_path=environment,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
