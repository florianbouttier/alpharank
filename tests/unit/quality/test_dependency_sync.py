from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from alpharank.quality.dependencies import (
    DependencySource,
    dependency_sync_report,
    load_dependency_source,
    render_conda_environment,
    render_requirements,
)
from alpharank.strategy.search_protocol import LOCKED_OPTUNA_VERSION, require_legacy_runtime

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("target", "system", "machine"),
    [
        ("aarch64-apple-darwin", "Darwin", "arm64"),
        ("x86_64-unknown-linux-gnu", "Linux", "x86_64"),
    ],
)
def test_production_locks_match_source_and_seal_wheel_hashes(
    target: str, system: str, machine: str
) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    policy = project["tool"]["alpharank"]["dependencies"]
    python = policy["legacy-python"]
    payload = (ROOT / f"requirements-legacy-{target}.lock").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == policy["legacy-lock-sha256"][target]
    header, *requirements = payload.decode().splitlines()
    assert header == f"# Legacy CPython {python} {target}"
    pins = {}
    for requirement in requirements:
        assert re.fullmatch(r"[\w.-]+==\S+(?: --hash=sha256:[0-9a-f]{64})+", requirement)
        name, version = requirement.split()[0].split("==")
        assert name not in pins
        pins[name] = version
    environment = {
        "platform_system": system,
        "platform_machine": machine,
        "sys_platform": system.lower(),
        "python_full_version": python,
        "python_version": policy["conda-python"],
    }
    for spec in project["project"]["dependencies"]:
        dependency = Requirement(spec)
        if not dependency.marker or dependency.marker.evaluate(environment):
            assert pins[canonicalize_name(dependency.name)] in dependency.specifier
    assert pins["optuna"] == LOCKED_OPTUNA_VERSION
    assert not ({"torch", "pytest", "ruff", "mypy"} & pins.keys())


def test_reference_runtime_has_complete_transitive_lock() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    python = project["tool"]["alpharank"]["dependencies"]["legacy-python"]
    if platform.python_version() != python or (platform.system(), platform.machine()) not in {
        ("Darwin", "arm64"),
        ("Linux", "x86_64"),
    }:
        pytest.skip("Only production targets carry the full runtime lock")
    lock = require_legacy_runtime(ROOT)
    lines = (ROOT / lock["file"]).read_text(encoding="utf-8").splitlines()[1:]
    pinned = {line.split("==")[0] for line in lines}
    pending = list(project["project"]["dependencies"])
    seen = set()
    while pending:
        dependency = Requirement(pending.pop())
        if dependency.marker and not dependency.marker.evaluate():
            continue
        name = canonicalize_name(dependency.name)
        package = importlib.metadata.distribution(name)
        assert package.version in dependency.specifier
        if name not in seen:
            seen.add(name)
            pending.extend(package.requires or ())
    assert seen == pinned


def test_dependency_views_are_generated_from_pyproject() -> None:
    source = load_dependency_source(ROOT / "pyproject.toml")

    report = dependency_sync_report(
        source,
        requirements_path=ROOT / "requirements.txt",
        environment_path=ROOT / "environment.yml",
    )

    assert report["passed"] is True
    assert report["runtime_dependency_count"] == len(source.runtime_dependencies)


def test_dependency_rendering_keeps_runtime_and_dev_roles_separate() -> None:
    source = DependencySource(
        project_name="sample",
        runtime_dependencies=("numpy>=1", "conditional; python_version < '3.11'"),
        conda_environment_name="sample-dev",
        conda_python="3.11",
    )

    assert render_requirements(source) == ("numpy>=1\nconditional; python_version < '3.11'\n")
    assert render_conda_environment(source) == (
        "name: sample-dev\n"
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        "  - python=3.11\n"
        "  - pip\n"
        "  - pip:\n"
        "      - -e .[dev]\n"
    )
