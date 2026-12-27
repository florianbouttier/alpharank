"""Replay a synthetic two-stock union through both common valuation engines."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from alpharank.portfolio import simulate_weighted_portfolio
from alpharank.portfolio.optimizers import SelectionPolicy, SharpeConfig
from alpharank.portfolio.optimizers.policy import AllocationSample, WeightDecision
from alpharank.replay.experiments.selection_inputs import SelectionInputs
from alpharank.replay.experiments.selection_replay import (
    ARMS,
    DIVERSIFIED_ARMS,
    SOURCES,
    replay_selection,
)

_JAN = date(2024, 1, 1)
_FEB = date(2024, 2, 1)
_MAR = date(2024, 3, 1)
_END = date(2024, 2, 29)
_POLICY = SelectionPolicy(
    lookback=4, minimum=4, optimizer=SharpeConfig(max_weight=0.65, mean_shrinkage=0.0)
)


def _prices() -> pl.DataFrame:
    dates = [date(2024, 1, day) for day in (24, 25, 26, 29, 30, 31)] + [_FEB, _END, _MAR]
    return pl.DataFrame(
        {
            "date": dates,
            "A.US": [94.0, 95.0, 97.0, 96.0, 99.0, 100.0, 105.0, 110.0, 150.0],
            "B.US": [103.0, 102.0, 102.5, 101.0, 100.5, 100.0, 99.0, 96.0, 45.0],
            "SPY.US": [95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 99.0, 101.0, 98.0],
        }
    ).unpivot(index="date", variable_name="ticker", value_name="adjusted_close")


@pytest.fixture
def inputs() -> SelectionInputs:
    history = pl.DataFrame(
        {
            "strategy": ["Legacy", "Boosting Top 10", "Boosting Top 10"],
            "decision_month": _JAN,
            "holding_month": _FEB,
            "ticker": ["A.US", "A.US", "B.US"],
            "target_weight": [1.0, 0.5, 0.5],
        }
    )
    pending = history.with_columns(decision_month=_FEB, holding_month=_MAR)
    outcomes = pl.DataFrame(
        {
            "decision_month": _JAN,
            "holding_month": _FEB,
            "ticker": ["A.US", "B.US"],
            "realized_return": [0.10, -0.04],
            "benchmark_return": 0.01,
        }
    )
    sources = simulate_weighted_portfolio(
        history.join(outcomes, on=["decision_month", "holding_month", "ticker"]),
        transaction_cost_bps=10.0,
        causal_timing_policy="legacy_month_only",
    )
    spy = sources.head(1).with_columns(
        strategy=pl.lit("SPY"),
        gross_return=0.01,
        net_return=0.01,
        transaction_cost=0.0,
        turnover=0.0,
        active_return=0.0,
        relative_return=0.0,
    )
    return SelectionInputs(
        signals=pl.concat([history, pending]),
        outcomes=outcomes,
        reference=pl.concat([sources, spy]),
        prices=_prices(),
        hashes={},
        source_paths={},
        composition_id="synthetic",
        cost_bps=10.0,
    )


def test_union_weights_controls_and_daily_net_returns(inputs: SelectionInputs) -> None:
    result = replay_selection(inputs, _POLICY)
    closed = result.targets.filter(pl.col("holding_month") == _FEB).sort("ticker")
    assert closed["ticker"].to_list() == ["A.US", "B.US"]
    assert closed["sources"].to_list() == ["Boosting Top 10 + Legacy", "Boosting Top 10"]
    assert closed["original"].to_list() == [0.75, 0.25]
    assert closed["equal"].to_list() == [0.5, 0.5]
    assert closed["sharpe"].to_list() == pytest.approx([0.65, 0.35])
    assert closed["status"].unique().to_list() == ["max_sharpe"]
    assert result.audit["last_return_date"][0] == date(2024, 1, 30)
    assert max(result.source_errors.values()) <= 1e-12

    expected = {
        "Legacy": 0.099,
        "Boosting Top 10": 0.029,
        ARMS["original"]: 0.064,
        ARMS["equal"]: 0.029,
        ARMS["sharpe"]: 0.050,
    }
    assert dict(result.monthly.select("strategy", "net_return").rows()) == pytest.approx(expected)
    ledger = result.daily.ledger.filter(pl.col("valuation_date") == _END)
    expected["SPY"] = 0.01
    observed = dict(ledger.select("strategy", pl.col("wealth") - 1).rows())
    assert observed == pytest.approx(expected)
    assert result.daily.gaps.is_empty()


def test_study_uses_one_cap_for_sharpe_controls_and_receipt(
    inputs: SelectionInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpharank.replay.experiments import selection_package as package
    from alpharank.replay.experiments.selection_analysis import SelectionAnalysis

    output = tmp_path / "study"
    study = package.SelectionStudy(
        models_receipt=tmp_path, portfolio_dir=tmp_path, index_dir=tmp_path, output_dir=output
    )
    with pytest.raises(ValueError, match="max_weight"):
        study.run(max_weight=0)
    assert not output.exists()
    monkeypatch.setattr(package, "_POLICY", _POLICY)
    monkeypatch.setattr(package, "load_selection_inputs", lambda path: inputs)
    monkeypatch.setattr(package, "_source_records", lambda *args: [])
    monkeypatch.setattr(package, "_runtime", lambda: {})
    monkeypatch.setattr(package, "write_selection_report", lambda *args: output)
    for filename in package._ARCHIVE:
        pl.DataFrame({"value": [1]}).write_parquet(tmp_path / filename)
    monkeypatch.setattr(
        package,
        "measure_selection",
        lambda ledger, *_: SelectionAnalysis(ledger, [{"n": 1}], [{"n": 1}], 0.0),
    )
    with pytest.raises(ValueError, match="Infeasible"):
        study.run(max_weight=0.49, diversify=True)
    assert not output.exists()
    study.run(max_weight=0.60, diversify=True)
    targets = pl.read_parquet(output / "selection_targets.parquet")
    assert targets["original"].max() == 0.75
    assert targets["sharpe"].max() == pytest.approx(0.60)
    assert targets["cap"].max() == pytest.approx(0.60)
    assert targets.select(*DIVERSIFIED_ARMS).to_numpy().max() <= 0.60 + 1e-12
    receipt = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert receipt["policy"]["optimizer"]["max_weight"] == 0.60
    assert {v["max_weight"] for v in receipt["alternatives"].values()} == {0.60}
    comparison = json.loads((output / "comparaison.json").read_text(encoding="utf-8"))
    assert comparison["max_weight"] == 0.60
    with pytest.raises(ValueError, match="Infeasible"):
        replace(study, output_dir=tmp_path / "default").run()


def test_pending_month_keeps_targets_only_and_ignores_later_prices(inputs: SelectionInputs) -> None:
    result = replay_selection(inputs, _POLICY)
    assert result.audit["holding_month"].to_list() == [_FEB, _MAR]
    assert result.targets.filter(pl.col("holding_month") == _MAR).height == 2
    assert set(result.holdings["holding_month"]) == {_FEB}
    assert set(result.monthly["holding_month"]) == {_FEB}
    assert result.daily.ledger["valuation_date"].max() == _END
    amended = inputs.prices.with_columns(
        pl.when(pl.col("date") == _MAR)
        .then(999.0)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    other = replay_selection(replace(inputs, prices=amended), _POLICY)
    assert other.targets.equals(result.targets)
    assert other.daily.ledger.equals(result.daily.ledger)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    "metric", ["gross_return", "turnover", "transaction_cost", "net_return", "benchmark_return"]
)
def test_source_reproduction_checks_every_term(
    inputs: SelectionInputs, source: str, metric: str
) -> None:
    reference = inputs.reference.with_columns(
        (pl.col(metric) + (pl.col("strategy") == source).cast(pl.Float64) * 0.001).alias(metric)
    )
    with pytest.raises(ValueError, match=f"Source reproduction failed for {metric}"):
        replay_selection(replace(inputs, reference=reference), _POLICY)


def test_missing_source_reference_fails(inputs: SelectionInputs) -> None:
    partial = inputs.reference.filter(pl.col("strategy") != "Legacy")
    with pytest.raises(ValueError, match="Incomplete source reproduction"):
        replay_selection(replace(inputs, reference=partial), _POLICY)


def test_closed_month_never_redistributes_a_missing_outcome(inputs: SelectionInputs) -> None:
    with pytest.raises(ValueError, match="Missing selected outcome"):
        replay_selection(replace(inputs, outcomes=inputs.outcomes.head(1)), _POLICY)


@pytest.fixture
def missing_endpoint(inputs: SelectionInputs) -> SelectionInputs:
    incomplete = inputs.prices.filter(~((pl.col("date") == _END) & (pl.col("ticker") == "A.US")))
    # The pending decision still needs a valid anchor. Change its nominations to B only.
    history = inputs.signals.filter(pl.col("holding_month") == _FEB)
    pending = (
        inputs.signals.filter(pl.col("holding_month") == _MAR)
        .unique("strategy")
        .with_columns(ticker=pl.lit("B.US"), target_weight=1.0)
    )
    return replace(inputs, signals=pl.concat([history, pending]), prices=incomplete)


def test_last_observed_mark_must_reproduce_sealed_return(missing_endpoint: SelectionInputs) -> None:
    policy = replace(_POLICY, optimizer=SharpeConfig(max_weight=1.0))
    with pytest.raises(ValueError, match="Daily endpoints differ"):
        replay_selection(missing_endpoint, policy)


def test_matching_last_mark_is_explicitly_audited(missing_endpoint: SelectionInputs) -> None:
    policy = replace(_POLICY, optimizer=SharpeConfig(max_weight=1.0))
    prices = missing_endpoint.prices.with_columns(
        pl.when((pl.col("date") == _FEB) & (pl.col("ticker") == "A.US"))
        .then(110.0)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    result = replay_selection(replace(missing_endpoint, prices=prices), policy)
    assert result.daily.gaps.select("ticker", "valuation_date", "mark_date").rows() == [
        ("A.US", _END, _FEB)
    ]
    sources = result.daily.monthly_reconciliation.filter(pl.col("strategy").is_in(SOURCES))
    assert set(sources["status"]) == {"estimated_endpoint"}
    assert sources["observed_return"].null_count() == 2


def test_replay_can_use_three_declared_sources_at_different_weights(
    inputs: SelectionInputs,
) -> None:
    def duplicate_legacy(frame: pl.DataFrame) -> pl.DataFrame:
        third = frame.filter(pl.col("strategy") == "Legacy").with_columns(strategy=pl.lit("third"))
        return pl.concat([frame, third])

    expanded = replace(
        inputs,
        signals=duplicate_legacy(inputs.signals),
        reference=duplicate_legacy(inputs.reference),
    )
    mix = {"third": 0.1, "Boosting Top 10": 0.8, "Legacy": 0.1}
    result = replay_selection(expanded, _POLICY, source_weights=mix)
    assert result.targets["original"].to_list() == pytest.approx([0.6, 0.4] * 2)
    assert set(result.holdings["strategy"]) == {*mix, *ARMS.values()}
    assert max(result.source_errors.values()) <= 1e-12
    with pytest.raises(ValueError, match="source"):
        replay_selection(expanded, _POLICY)


def test_user_mix_changes_only_the_original_weight_control(inputs: SelectionInputs) -> None:
    default = replay_selection(inputs, _POLICY)
    alt = replay_selection(
        inputs, _POLICY, source_weights={"Legacy": 0.25, "Boosting Top 10": 0.75}
    )
    assert alt.targets["original"].to_list() == pytest.approx([0.625, 0.375] * 2)
    assert alt.targets.drop("original").equals(default.targets.drop("original"))
    assert alt.audit.equals(default.audit)


@dataclass(frozen=True)
class _TestRule:
    tilt: float
    max_weight: float = 0.8
    benchmark_ticker: str = "SPY.US"

    def solve(self, sample: AllocationSample) -> WeightDecision:
        assert sample.anchor is not None
        assert sample.anchor.tolist() == pytest.approx([0.625, 0.375])
        assert sample.benchmark is not None and len(sample.benchmark) == len(sample.returns)
        weights = sample.anchor + np.array([-self.tilt, self.tilt])
        return WeightDecision(weights, "diversified")


def test_alternatives_use_the_source_anchor_and_the_same_simulator(inputs: SelectionInputs) -> None:
    mix = {"Legacy": 0.25, "Boosting Top 10": 0.75}
    baseline = replay_selection(inputs, _POLICY, source_weights=mix)
    rules = {key: _TestRule(index * 0.05) for index, key in enumerate(DIVERSIFIED_ARMS)}
    expanded = replay_selection(inputs, _POLICY, source_weights=mix, alternatives=rules)
    assert expanded.targets.select(*ARMS).equals(baseline.targets.select(*ARMS))
    assert expanded.audit["strategy"].to_list() == ["Diversifié"] * 2
    assert expanded.audit["sharpe_status"].equals(baseline.audit["status"])
    assert expanded.audit["sharpe_expected_sharpe"].equals(baseline.audit["expected_sharpe"])
    assert expanded.audit["status"].to_list() == ["diversified"] * 2
    assert expanded.targets["status"].to_list() == ["diversified"] * 4
    assert expanded.audit["observations"].equals(baseline.audit["observations"])
    assert set(expanded.monthly["holding_month"]) == {_FEB}
    assert set(expanded.holdings["strategy"]) == {*mix, *ARMS.values(), *DIVERSIFIED_ARMS.values()}
    for key, label in DIVERSIFIED_ARMS.items():
        first = 0.625 - rules[key].tilt
        expected = first * 0.10 - (1 - first) * 0.04 - 0.001
        assert expanded.targets[key].to_list() == pytest.approx([first, 1 - first] * 2)
        assert expanded.monthly.filter(pl.col("strategy") == label)[
            "net_return"
        ].item() == pytest.approx(expected)


def test_alternatives_share_short_history_and_refuse_incomplete_comparisons(
    inputs: SelectionInputs,
) -> None:
    rules = dict.fromkeys(DIVERSIFIED_ARMS, _TestRule(0.1))
    short = replace(_POLICY, lookback=10, minimum=10)
    expanded = replay_selection(inputs, short, alternatives=rules)
    for name in DIVERSIFIED_ARMS:
        assert expanded.targets[name].to_list() == [0.5] * 4
    assert expanded.audit["status"].to_list() == ["equal_short_history"] * 2
    assert expanded.audit["sharpe_status"].equals(expanded.audit["status"])
    with pytest.raises(ValueError, match="alternative"):
        replay_selection(inputs, short, alternatives={"cap": rules["cap"]})


def test_penalty_controls_use_the_same_universe_and_report_observations(
    inputs: SelectionInputs,
) -> None:
    from alpharank.portfolio.optimizers import DiversificationRule
    from alpharank.portfolio.optimizers.diagnostics import diversification_diagnostics
    from alpharank.replay.experiments.selection_package import diversification_controls

    rule = DiversificationRule(max_weight=0.65)
    controls = diversification_controls(rule)
    assert (controls["cap"].concentration, controls["cap"].raw, controls["cap"].active) == (0, 0, 0)
    assert controls["raw"].active == controls["active"].raw == 0
    assert controls["concentration"].raw == controls["concentration"].active == 0
    result = replay_selection(inputs, _POLICY, alternatives=controls)
    stats = diversification_diagnostics(
        result.targets, inputs.prices, ARMS | DIVERSIFIED_ARMS, _POLICY, rule
    )
    assert stats.height == 16
    assert stats.filter(pl.col("strategy") == "Équipondéré")["effective_count"].to_list() == [2, 2]
    assert stats["raw_exposure"].min() is not None
    with pytest.raises(ValueError, match="windows"):
        diversification_diagnostics(
            result.targets.with_columns(observations=0), inputs.prices, ARMS, _POLICY, rule
        )
    short_policy = replace(_POLICY, minimum=10, lookback=10)
    short = replay_selection(inputs, short_policy, alternatives=controls)
    unavailable = diversification_diagnostics(
        short.targets, inputs.prices, DIVERSIFIED_ARMS, short_policy, rule
    )
    assert unavailable["active_exposure"].null_count() == unavailable.height
