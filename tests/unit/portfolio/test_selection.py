"""Contract tests for composable, chronological portfolio selection."""

from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alpharank.portfolio.optimizers import (
    SelectionPolicy,
    SharpeConfig,
    allocate_union,
    nomination_union,
    realize_targets,
)
from alpharank.portfolio.optimizers.policy import AllocationSample, SharpeRule, WeightDecision
from alpharank.portfolio.optimizers.selection import source_anchor
from alpharank.portfolio.simulation import simulate_weighted_portfolio

DAYS = [date(2024, 1, i) for i in [23, 24, 25, 26, 29, 30, 31]] + [date(2024, 2, 1)]
SESSIONS = pl.Series(DAYS)
POLICY = SelectionPolicy(lookback=5, minimum=4, optimizer=SharpeConfig(max_weight=0.6))


def _nominations(*names: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "decision_month": date(2024, 1, 1),
            "holding_month": date(2024, 2, 1),
            "ticker": list(names),
        }
    )


def _prices() -> pl.DataFrame:
    paths = {
        "A": [90, 92, 91, 94, 98, 96, 95, 98],
        "B": [10, 11, 12, 11, 9, 10, 15, 50],
        "C": [10, 9, 10, 11, 14, 14, 14, 15],
    }
    return pl.concat(
        pl.DataFrame({"ticker": name, "date": DAYS, "adjusted_close": values})
        for name, values in paths.items()
    )


def test_any_number_of_sources_can_nominate_the_same_security() -> None:
    sources = {"x": _nominations("C", "A"), "y": _nominations("B"), "z": _nominations("A")}
    allocation = allocate_union(sources, _prices(), SESSIONS, POLICY)
    assert allocation.candidates["ticker"].to_list() == ["A", "B", "C"]
    assert allocation.candidates["sources"].to_list() == [["x", "z"], ["y"], ["x"]]
    assert allocation.targets["target_weight"].sum() == pytest.approx(1.0)
    assert (allocation.targets["target_weight"] <= 0.6 + 1e-12).all()
    assert allocation.audit["last_return_date"][0] == DAYS[-3]
    assert allocation.audit["signal_date"][0] == DAYS[-2]
    assert allocation.audit["observations"][0] == 5
    singleton = allocate_union({"u": _nominations("B", "C", "A")}, _prices(), SESSIONS, POLICY)
    assert_frame_equal(allocation.targets, singleton.targets)


def test_allocations_ignore_source_weights_outcomes_and_later_prices() -> None:
    selected = _nominations("A", "B", "C")
    base = allocate_union({"s": selected}, _prices(), SESSIONS, POLICY)
    polluted = selected.with_columns(
        pl.lit(None).alias("realized_return"), pl.lit(1.0).alias("target_weight")
    )
    altered = _prices().with_columns(
        pl.when(pl.col("date") >= DAYS[-2])
        .then(9999.0)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    again = allocate_union({"s": polluted.reverse()}, altered.reverse(), SESSIONS, POLICY)
    assert_frame_equal(base.targets, again.targets)
    assert_frame_equal(base.audit, again.audit)


def test_gap_removes_both_adjacent_returns_and_keeps_all_candidates() -> None:
    prices = _prices().filter(~((pl.col("ticker") == "A") & (pl.col("date") == DAYS[2])))
    result = allocate_union({"s": _nominations("A", "B", "C")}, prices, SESSIONS, POLICY)
    assert result.audit["observations"][0] == 3
    assert result.audit["status"][0] == "equal_short_history"
    assert result.targets["target_weight"].to_list() == pytest.approx([1 / 3] * 3)


def test_bad_keys_or_incomplete_panels_fail_closed() -> None:
    source = {"s": _nominations("A", "B")}
    with pytest.raises(ValueError, match="cap"):
        allocate_union(source, _prices(), SESSIONS)
    with pytest.raises(ValueError, match="completed"):
        allocate_union(source, _prices(), SESSIONS[:-1], POLICY)
    with pytest.raises(ValueError, match="decision close"):
        allocate_union(source, _prices().filter(pl.col("date") != DAYS[-2]), SESSIONS, POLICY)
    with pytest.raises(ValueError, match="Duplicate security"):
        allocate_union(source, pl.concat([_prices(), _prices()]), SESSIONS, POLICY)
    with pytest.raises(ValueError, match="duplicate"):
        nomination_union({"s": _nominations("A", "A")})
    february = source["s"].with_columns(
        pl.col("decision_month", "holding_month").dt.offset_by("1mo")
    )
    with pytest.raises(ValueError, match="calendars"):
        nomination_union({**source, "broken": february})


def test_normalized_targets_are_consumable_by_the_common_engine() -> None:
    nominations = _nominations("A", "B")
    targets = allocate_union({"x": nominations}, _prices(), SESSIONS, POLICY).targets
    returns = nominations.with_columns(
        pl.lit(0.01).alias("benchmark_return"), pl.lit(0.05).alias("realized_return")
    )
    with pytest.raises(ValueError, match="Missing selected"):
        realize_targets(targets, returns.head(1))
    with pytest.raises(ValueError, match="Duplicate security"):
        realize_targets(targets, pl.concat([returns, returns]))
    realized = realize_targets(targets, returns)
    monthly = simulate_weighted_portfolio(
        realized, transaction_cost_bps=10, causal_timing_policy="legacy_month_only"
    )
    assert monthly["net_return"][0] == pytest.approx(0.049)


def test_reusing_targets_and_extending_the_calendar_preserves_the_past() -> None:
    base = _nominations("A", "B", "C")
    single = allocate_union({"x": base}, _prices(), SESSIONS, POLICY)
    feb = _nominations("B", "C").with_columns(
        pl.col("decision_month", "holding_month").dt.offset_by("1mo")
    )
    later = pl.DataFrame(
        {"date": date(2024, 2, 29), "ticker": ["B", "C"], "adjusted_close": [5, 95]}
    )
    extended = allocate_union(
        {"x": pl.concat([base, feb])},
        pl.concat([_prices(), later.select(_prices().columns)]),
        pl.Series([*DAYS, date(2024, 2, 29), date(2024, 3, 1)]),
        POLICY,
    )
    assert_frame_equal(
        single.targets, extended.targets.filter(pl.col("decision_month") == DAYS[0].replace(day=1))
    )
    composed = allocate_union({"x": single.targets, "all": base}, _prices(), SESSIONS, POLICY)
    assert_frame_equal(composed.targets, single.targets)


@dataclass(frozen=True)
class _SampleRule:
    max_weight: float = 0.8
    benchmark_ticker: str | None = "C"
    weights: tuple[float, ...] = (0.25, 0.75)

    def solve(self, sample: AllocationSample) -> WeightDecision:
        assert sample.anchor is None
        assert sample.returns.shape == (5, 2)
        assert not sample.returns.flags.writeable
        assert sample.returns[0] == pytest.approx([92 / 90 - 1, 0.1])
        assert sample.benchmark is not None
        assert not sample.benchmark.flags.writeable
        assert sample.benchmark == pytest.approx([-0.1, 10 / 9 - 1, 0.1, 14 / 11 - 1, 0])
        return WeightDecision(np.array(self.weights), "custom")


def test_rules_share_the_calendar_and_never_see_the_signal_close() -> None:
    sources = {"s": _nominations("B", "A")}
    altered = _prices().with_columns(
        pl.when(pl.col("date") >= DAYS[-2])
        .then(200)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    allocation = allocate_union(sources, altered.reverse(), SESSIONS, POLICY, rule=_SampleRule())
    assert allocation.targets["target_weight"].to_list() == [0.25, 0.75]
    assert allocation.audit["expected_sharpe"][0] is None
    assert allocation.audit["status"][0] == "custom"
    missing = altered.filter(~((pl.col("ticker") == "C") & (pl.col("date") == DAYS[2])))
    with pytest.raises(ValueError, match="benchmark"):
        allocate_union(sources, missing, SESSIONS, POLICY, rule=_SampleRule())


@pytest.mark.parametrize(
    "weights",
    [(0.8,), (0.15, 0.85), (0.1, 0.2), (-0.1, 1.1), (float("nan"), 0.5)],
)
def test_invalid_decisions_never_reach_the_simulator(weights: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="weights"):
        allocate_union(
            {"s": _nominations("A", "B")},
            _prices(),
            SESSIONS,
            POLICY,
            rule=_SampleRule(weights=weights),
        )


def test_sharpe_policy_is_interchangeable_and_reproduces_the_default_exactly() -> None:
    signals = {"s": _nominations("A", "B", "C")}
    baseline = allocate_union(signals, _prices(), SESSIONS, POLICY)
    explicit = allocate_union(
        signals, _prices(), SESSIONS, POLICY, rule=SharpeRule(POLICY.optimizer)
    )
    assert_frame_equal(explicit.targets, baseline.targets, check_exact=True)
    assert_frame_equal(explicit.audit, baseline.audit, check_exact=True)


def _anchored_signals() -> dict[str, pl.DataFrame]:
    return {
        "first": _nominations("C", "A").with_columns(target_weight=pl.Series([0.6, 0.4])),
        "second": _nominations("B").with_columns(target_weight=1.0),
        "third": _nominations("A", "B").with_columns(target_weight=pl.Series([0.25, 0.75])),
    }


@dataclass(frozen=True)
class _AnchorRule:
    max_weight: float = 0.6
    benchmark_ticker: str | None = None

    def solve(self, sample: AllocationSample) -> WeightDecision:
        assert sample.benchmark is None
        assert sample.anchor is not None
        assert not sample.anchor.flags.writeable
        return WeightDecision(sample.anchor, "anchor")


def test_three_weighted_sources_consolidate_before_the_rule_reads_the_anchor() -> None:
    sources = _anchored_signals()
    mix = {"second": 0.3, "third": 0.2, "first": 0.5}
    anchor = source_anchor(sources, mix)
    assert anchor["ticker"].to_list() == ["A", "B", "C"]
    assert anchor["target_weight"].to_list() == pytest.approx([0.25, 0.45, 0.30])
    changed = {
        key: frame.reverse().with_columns(realized_return=pl.lit(float("nan")))
        for key, frame in reversed(sources.items())
    }
    decision = allocate_union(
        changed, _prices(), SESSIONS, replace(POLICY, source_weights=mix), rule=_AnchorRule()
    )
    assert_frame_equal(decision.targets.select(anchor.columns), anchor)
    assert decision.candidates["sources"].to_list() == [
        ["first", "third"],
        ["second", "third"],
        ["first"],
    ]


@pytest.mark.parametrize(
    "mix",
    [
        {},
        {"first": 1.0},
        {"first": 0.5, "second": 0.5, "third": 0.0},
        {"first": 0.3, "second": 0.3, "third": 0.3},
        {"first": 0.2, "second": 0.3, "third": float("nan")},
        {"first": -0.5, "second": 1.0, "third": 0.5},
    ],
)
def test_source_mix_must_fund_every_source_and_sum_to_one(mix: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="source weights"):
        source_anchor(_anchored_signals(), mix)


@pytest.mark.parametrize("weight", [None, -1.0, 0.0, 0.5, float("inf"), float("nan")])
def test_each_source_must_supply_valid_fully_invested_targets(weight: float | None) -> None:
    sources = _anchored_signals()
    sources["second"] = sources["second"].with_columns(target_weight=pl.lit(weight))
    with pytest.raises(ValueError, match="target_weight"):
        source_anchor(sources, {"first": 0.2, "second": 0.3, "third": 0.5})


def test_each_month_must_have_every_source_in_the_anchor() -> None:
    sources = _anchored_signals()
    sources["second"] = sources["second"].with_columns(
        pl.col("decision_month", "holding_month").dt.offset_by("1mo")
    )
    with pytest.raises(ValueError, match="calendars"):
        source_anchor(sources, {"first": 0.2, "second": 0.3, "third": 0.5})
