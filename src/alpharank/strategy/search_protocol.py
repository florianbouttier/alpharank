"""Locked Legacy Optuna protocol and complete experiment audit."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import optuna

if sys.version_info >= (3, 11):
    import tomllib

LEGACY_SEARCH_PROTOCOL_ID = "legacy-optuna-search-v1"
LEGACY_SEARCH_SPACE = {
    "n_long": {"kind": "int", "low": 50, "high": 400},
    "n_short": {"kind": "int", "low": 1, "high": 100},
    "n_asset": {"kind": "int", "low": 5, "high": 30},
    "n_max_per_sector": {"kind": "int", "low": 1, "high": 2},
}
LOCKED_LEGACY_ANCHORS = (
    {"n_long": 260, "n_short": 71, "n_asset": 5, "n_max_per_sector": 2},
    {"n_long": 201, "n_short": 87, "n_asset": 5, "n_max_per_sector": 2},
    {"n_long": 224, "n_short": 83, "n_asset": 7, "n_max_per_sector": 2},
    {"n_long": 181, "n_short": 96, "n_asset": 24, "n_max_per_sector": 2},
    {"n_long": 138, "n_short": 5, "n_asset": 22, "n_max_per_sector": 1},
)
LOCKED_LEGACY_SEEDS = (42, 41)
LOCKED_LEGACY_N_TRIALS = 30
LOCKED_CALIBRATION_START = "2010-01"
LOCKED_OPTUNA_VERSION = "5.0.0"
LOCKED_TRACK_SEEDS = {"11": 42, "12": 41, "21": 42, "22": 41}
_RUNTIME_TARGETS = {
    ("Darwin", "arm64"): "aarch64-apple-darwin",
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
}


@dataclass(frozen=True, slots=True)
class _TpeSettings:
    """Single-objective TPE settings observed with Optuna 5.0.0."""

    n_startup_trials: int = 10
    n_ei_candidates: int = 24
    multivariate: bool = True
    group: bool = False
    constant_liar: bool = True
    constraints_func: None = None


def legacy_sampler_profile() -> dict[str, Any]:
    """Describe the required sampler independently of the installed archive reader."""
    return {
        "profile_id": "legacy-tpe-single-objective-v1",
        "optuna_version": LOCKED_OPTUNA_VERSION,
        "sampler": "optuna.samplers.TPESampler",
        "direction": "maximize",
        "settings": asdict(_TpeSettings()),
        "parameter_order": list(LEGACY_SEARCH_SPACE),
    }


def _require_locked_optuna() -> None:
    if optuna.__version__ != LOCKED_OPTUNA_VERSION:
        raise RuntimeError(
            f"Legacy calibration requires Optuna {LOCKED_OPTUNA_VERSION}, "
            f"found {optuna.__version__}. Install the production lock."
        )


def create_legacy_study(*, seed: int) -> optuna.Study:
    """Start a fresh seeded study for one annual split and record its actual profile."""
    _require_locked_optuna()
    profile = legacy_sampler_profile()
    sampler = optuna.samplers.TPESampler(seed=seed, **profile["settings"])
    study = optuna.create_study(direction=profile["direction"], sampler=sampler)
    study.set_user_attr("legacy_sampler", {**profile, "seed": seed})
    return study


def require_legacy_runtime(project_root: Path) -> dict[str, str]:
    """Check all production distributions before acquiring a run directory or snapshot."""
    _require_locked_optuna()
    host = (platform.system(), platform.machine())
    target = _RUNTIME_TARGETS.get(host)
    if target is None or sys.version_info < (3, 11):
        raise RuntimeError(f"No Legacy production dependency lock for {host}.")
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    policy = project["tool"]["alpharank"]["dependencies"]
    interpreter = f"{platform.python_implementation()} {platform.python_version()}"
    if interpreter != f"CPython {policy['legacy-python']}":
        raise RuntimeError(f"Legacy requires CPython {policy['legacy-python']}, found {interpreter}")
    path = project_root / f"requirements-legacy-{target}.lock"
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != policy["legacy-lock-sha256"][target]:
        raise RuntimeError(f"Legacy dependency lock SHA-256 mismatch: {path.name}")
    header, *requirements = payload.decode("utf-8").splitlines()
    if header != f"# Legacy {interpreter} {target}" or not requirements:
        raise RuntimeError(f"Invalid Legacy lock for {interpreter} {target}: {path.name}")
    for requirement in requirements:
        match = re.fullmatch(r"([\w.-]+)==(\S+)(?: --hash=sha256:[0-9a-f]{64})+", requirement)
        if match is None:
            raise RuntimeError(f"Invalid Legacy dependency pin in {path.name}")
        name, expected = match.groups()
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Missing Legacy package {name} from {path.name}") from error
        if installed != expected:
            raise RuntimeError(
                f"Legacy requires {name}=={expected} from {path.name}, found {installed}"
            )
    return {"file": path.name, "sha256": digest}


def legacy_search_protocol_manifest() -> dict[str, Any]:
    return {
        "protocol_id": LEGACY_SEARCH_PROTOCOL_ID,
        "search_space": LEGACY_SEARCH_SPACE,
        "seeds": list(LOCKED_LEGACY_SEEDS),
        "n_trials_per_split": LOCKED_LEGACY_N_TRIALS,
        "calibration_start": LOCKED_CALIBRATION_START,
        "split_rule": "each January expanding-window calibration",
        "sampler": "Optuna TPESampler with declared seed",
        "sampler_profile": legacy_sampler_profile(),
        "track_seeds": dict(LOCKED_TRACK_SEEDS),
        "top_optuna_candidates_retained": 10,
        "stable_anchor_candidates": list(LOCKED_LEGACY_ANCHORS),
        "selection_rule": (
            "maximum calibration score, then n_asset, n_max_per_sector, "
            "n_long, n_short ascending"
        ),
        "uses_final_confirmation_for_selection": False,
    }


def write_legacy_search_audit(
    *,
    output_path: Path,
    experiments: Mapping[str, Mapping[str, Any]],
    n_trials: int,
    first_date: str,
    n_jobs: int,
) -> dict[str, Any]:
    """Persist every Optuna trial and refined candidate with rejection reasons."""

    audit_experiments: list[dict[str, Any]] = []
    for experiment_id, output in sorted(experiments.items()):
        for split, study in sorted(
            (output.get("studies") or {}).items(), key=lambda item: str(item[0])
        ):
            winner = {
                key: int(value)
                for key, value in sorted(
                    (study.user_attrs.get("refined_best_params") or {}).items()
                )
            }
            refined = []
            for candidate in study.user_attrs.get("refined_candidates") or []:
                params = {
                    key: int(candidate[key]) for key in LEGACY_SEARCH_SPACE
                }
                selected = params == winner
                refined.append(
                    {
                        **params,
                        "score": float(candidate["score"]),
                        "selected": selected,
                        "rejection_reason": (
                            None if selected else "lower_score_or_locked_tiebreak"
                        ),
                    }
                )
            audit_experiments.append(
                {
                    "experiment_id": str(experiment_id),
                    "split": str(split),
                    "sampler": study.user_attrs.get("legacy_sampler"),
                    "raw_trials": _raw_trials(study),
                    "refined_candidates": refined,
                    "winner": winner,
                }
            )
    protocol = legacy_search_protocol_manifest()
    promotion_eligible = (
        int(n_trials) == LOCKED_LEGACY_N_TRIALS
        and str(first_date) == LOCKED_CALIBRATION_START
        and int(n_jobs) == 1
        and bool(audit_experiments)
        and all(_matches_sampler(row) for row in audit_experiments)
    )
    payload = {
        "protocol": protocol,
        "runtime": {
            "n_trials_per_split": int(n_trials),
            "calibration_start": str(first_date),
            "n_jobs": int(n_jobs),
        },
        "promotion_eligible": promotion_eligible,
        "promotion_blockers": (
            []
            if promotion_eligible
            else ["runtime_does_not_match_locked_search_protocol"]
        ),
        "experiments": audit_experiments,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def _raw_trials(study: optuna.Study) -> list[dict[str, Any]]:
    return [
        {
            "number": int(trial.number),
            "params": {key: int(value) for key, value in sorted(trial.params.items())},
            "value": float(trial.value) if trial.value is not None else None,
            "state": str(trial.state.name),
        }
        for trial in sorted(study.trials, key=lambda trial: int(trial.number))
    ]


def _matches_sampler(row: Mapping[str, Any]) -> bool:
    seed = LOCKED_TRACK_SEEDS.get(row["experiment_id"])
    return seed is not None and row["sampler"] == {**legacy_sampler_profile(), "seed": seed}
