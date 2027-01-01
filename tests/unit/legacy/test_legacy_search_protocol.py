from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest

from alpharank.strategy.legacy import StrategyLearner
from alpharank.strategy.search_protocol import (
    LEGACY_SEARCH_SPACE,
    LOCKED_CALIBRATION_START,
    LOCKED_LEGACY_N_TRIALS,
    create_legacy_study,
    legacy_sampler_profile,
    require_legacy_runtime,
    write_legacy_search_audit,
)


class _RecordingTrial:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def suggest_int(self, name: str, low: int, high: int) -> int:
        self.calls.append((name, low, high))
        return low


def _study() -> SimpleNamespace:
    state = SimpleNamespace(name="COMPLETE")
    trials = [
        SimpleNamespace(
            number=1,
            params={
                "n_long": 200,
                "n_short": 20,
                "n_asset": 10,
                "n_max_per_sector": 2,
            },
            value=1.1,
            state=state,
        ),
        SimpleNamespace(
            number=0,
            params={
                "n_long": 100,
                "n_short": 10,
                "n_asset": 5,
                "n_max_per_sector": 1,
            },
            value=1.0,
            state=state,
        ),
    ]
    candidates = [
        {**trials[0].params, "score": 1.1},
        {**trials[1].params, "score": 1.0},
    ]
    return SimpleNamespace(
        trials=trials,
        user_attrs={
            "legacy_sampler": {**legacy_sampler_profile(), "seed": 42},
            "refined_best_params": trials[0].params,
            "refined_candidates": candidates,
        },
    )


def test_legacy_search_protocol_is_locked(tmp_path: Path) -> None:
    trial = _RecordingTrial()
    sampled = StrategyLearner.sample_space(trial)
    assert trial.calls == [
        (name, int(spec["low"]), int(spec["high"]))
        for name, spec in LEGACY_SEARCH_SPACE.items()
    ]
    assert sampled == {name: int(spec["low"]) for name, spec in LEGACY_SEARCH_SPACE.items()}

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first = write_legacy_search_audit(
        output_path=first_path,
        experiments={"11": {"studies": {"2020-01": _study()}}},
        n_trials=LOCKED_LEGACY_N_TRIALS,
        first_date=LOCKED_CALIBRATION_START,
        n_jobs=1,
    )
    second = write_legacy_search_audit(
        output_path=second_path,
        experiments={"11": {"studies": {"2020-01": _study()}}},
        n_trials=LOCKED_LEGACY_N_TRIALS,
        first_date=LOCKED_CALIBRATION_START,
        n_jobs=1,
    )

    assert first_path.read_bytes() == second_path.read_bytes()
    assert first == second
    assert first["promotion_eligible"] is True
    assert first["protocol"]["sampler_profile"]["optuna_version"] == "5.0.0"
    assert first["experiments"][0]["sampler"]["seed"] == 42
    assert first["protocol"]["uses_final_confirmation_for_selection"] is False
    experiment = first["experiments"][0]
    assert experiment["winner"]["n_long"] == 200
    assert [trial["number"] for trial in experiment["raw_trials"]] == [0, 1]
    rejected = [
        candidate
        for candidate in experiment["refined_candidates"]
        if not candidate["selected"]
    ]
    assert rejected[0]["rejection_reason"] == "lower_score_or_locked_tiebreak"

    smoke = write_legacy_search_audit(
        output_path=tmp_path / "smoke.json",
        experiments={},
        n_trials=1,
        first_date=LOCKED_CALIBRATION_START,
        n_jobs=1,
    )
    assert smoke["promotion_eligible"] is False
    assert smoke["promotion_blockers"] == [
        "runtime_does_not_match_locked_search_protocol"
    ]


# Recorded with Optuna 5.0.0, TPESampler(seed=seed), single objective, sequential ask/tell.
REFERENCE_TRIALS = {
    41: """
        138 5 22 1    90 61 9 2    372 42 13 1   115 32 17 1   297 32 24 1
        263 73 15 1   131 45 14 2  85 75 7 1     163 65 30 1   254 88 25 1
        214 28 26 2   219 69 5 1   52 91 17 1    239 93 28 1   315 78 24 1
        330 96 15 1   213 82 20 1  162 97 6 1    120 84 27 1   78 60 22 1
        100 86 28 1   82 84 30 1   124 49 30 1   149 91 27 1   57 98 26 1
        357 68 26 1   237 67 23 1  186 98 18 1   90 96 21 1    98 76 25 1
    """,
    42: """
        181 96 24 2   104 16 6 2   260 71 5 2    342 22 9 1    156 53 16 1
        264 14 12 1   210 79 10 2  257 5 20 1    72 95 30 2    156 10 22 1
        65 37 30 1    185 1 25 1   77 2 21 1     293 1 25 1    163 4 11 1
        288 33 24 1   193 28 27 1  129 9 23 2    384 9 19 1    328 35 17 1
        122 2 29 1    109 21 21 1  132 19 28 1   82 4 12 1     53 28 17 1
        364 20 23 1   213 20 20 1  221 7 30 1    104 15 27 2   371 16 28 1
    """,
}


@pytest.mark.skipif(optuna.__version__ != "5.0.0", reason="Optuna 5.0.0 reference sequence")
@pytest.mark.parametrize("seed", [41, 42])
def test_frozen_scores_reproduce_all_legacy_proposals(seed: int) -> None:
    study = create_legacy_study(seed=seed)
    expected = [int(value) for value in REFERENCE_TRIALS[seed].split()]
    assert len(expected) == LOCKED_LEGACY_N_TRIALS * 4
    assert study.user_attrs["legacy_sampler"] == {**legacy_sampler_profile(), "seed": seed}
    for number in range(LOCKED_LEGACY_N_TRIALS):
        trial = study.ask()
        params = StrategyLearner.sample_space(trial)
        assert list(params) == ["n_long", "n_short", "n_asset", "n_max_per_sector"]
        assert list(params.values()) == expected[number * 4 : number * 4 + 4], number
        study.tell(trial, float((17 * number) % 31))


def test_historical_study_remains_readable_without_claiming_current_profile(tmp_path: Path) -> None:
    historical = _study()
    historical.user_attrs.pop("legacy_sampler")
    audit = write_legacy_search_audit(
        output_path=tmp_path / "historical.json",
        experiments={"11": {"studies": {"2020-01": historical}}},
        n_trials=LOCKED_LEGACY_N_TRIALS,
        first_date=LOCKED_CALIBRATION_START,
        n_jobs=1,
    )
    assert audit["experiments"][0]["sampler"] is None
    assert audit["experiments"][0]["winner"]["n_long"] == 200
    assert not audit["promotion_eligible"]


def test_unlocked_optuna_cannot_start_a_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optuna, "__version__", "4.9.0")
    with pytest.raises(RuntimeError, match="4.9.0"):
        create_legacy_study(seed=41)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Production requires Python 3.11")
def test_preflight_rejects_an_unlocked_transitive_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(platform, "python_version", lambda: "3.11.15")
    monkeypatch.setattr(optuna, "__version__", "5.0.0")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0")
    with pytest.raises(RuntimeError, match="alembic"):
        require_legacy_runtime(Path(__file__).resolve().parents[3])
