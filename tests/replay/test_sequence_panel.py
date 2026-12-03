from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alpharank.multihorizon.splits import HorizonWindow
from alpharank.replay.experiments.sequence_research.panel import (
    CHANNELS,
    PRICE_FEATURES,
    _identify_top_decile,
    build_identified_targets,
    build_market_sequences,
)
from alpharank.replay.experiments.sequence_research.walk_forward import (
    FIRST_OOS_MONTH,
    FIRST_TRAIN_MONTH,
    _fit_fold,
    _identified_until,
    _scaled_fold,
    sequence_windows,
)


def _market(days: list[date]) -> tuple[pl.DataFrame, pl.DataFrame]:
    time = np.arange(len(days))
    stock = pl.DataFrame(
        {
            "ticker": ["TEST.US"] * len(days),
            "date": days,
            "adjusted_close": 30 + time / 2,
            "open": 30 + time / 2,
            "close": 31 + time / 2,
            "high": 32 + time / 2,
            "low": 29 + time / 2,
            "volume": 100 + time,
        },
    )
    spy = pl.DataFrame({"date": days, "adjusted_close": 40 + time / 4})
    return stock, spy


def test_mutating_prices_after_decision_does_not_change_market_sequences() -> None:
    days = [date(2020, 1, 1) + timedelta(days=index) for index in range(120)]
    stock, spy = _market(days)
    key = pl.DataFrame({"ticker": ["TEST.US"], "decision_month": [date(2020, 3, 1)]})
    first = build_market_sequences(key, stock, spy, lookback=30)
    cutoff = first.metadata["feature_max_session"][0]
    changed = (
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("adjusted_close") * 7)
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    )
    second = build_market_sequences(
        key, stock.with_columns(changed), spy.with_columns(changed), lookback=30
    )
    assert first.metadata.equals(second.metadata)
    np.testing.assert_array_equal(first.inputs, second.inputs)


def test_price_sequences_are_identical_without_a_volume_column() -> None:
    days = [date(2020, 3, 25) + timedelta(days=index) for index in range(7)]
    stock, spy = _market(days)
    key = pl.DataFrame({"ticker": ["TEST.US"], "decision_month": [date(2020, 3, 1)]})
    with_volume = build_market_sequences(key, stock, spy, lookback=3)
    without_volume = build_market_sequences(key, stock.drop("volume"), spy, lookback=3)
    assert with_volume.metadata.equals(without_volume.metadata)
    assert without_volume.inputs.shape == (1, 3, 6)
    np.testing.assert_array_equal(with_volume.inputs, without_volume.inputs)


def test_a_missing_session_is_masked_instead_of_joining_two_day_returns() -> None:
    days = [date(2020, 1, 1) + timedelta(days=index) for index in range(100)]
    stock, spy = _market(days)
    key = pl.DataFrame({"ticker": ["TEST.US"], "decision_month": [date(2020, 3, 1)]})
    missing = stock.filter(pl.col("date") != date(2020, 3, 30))
    panel = build_market_sequences(key, missing, spy, lookback=3)
    returned = panel.inputs[0, :, CHANNELS.index("relative_log_return_available")]
    intraday = panel.inputs[0, :, CHANNELS.index("intraday_log_return_available")]
    np.testing.assert_array_equal(returned, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(intraday, [1.0, 0.0, 1.0])


def test_missing_h6_outcomes_do_not_create_artificial_winners() -> None:
    outcomes = [float(index) / 100 for index in range(18)] + [None, None]
    panel = pl.DataFrame(
        {
            "ticker": [str(index) for index in range(20)],
            "decision_month": [date(2020, 1, 1)] * 20,
            "target_month": [date(2020, 7, 1)] * 20,
            "target_end_session": [date(2020, 7, 31)] * 20,
            "exact_relative_return_h6": outcomes,
        },
    )
    targets = _identify_top_decile(panel)
    labels = dict(zip(targets["ticker"], targets["label_h6"], strict=True))
    assert labels["17"] == 1
    assert labels["16"] is None
    assert labels["15"] is None
    assert labels["14"] == 0
    assert labels["18"] is None


def test_target_is_pending_during_a_partial_final_month() -> None:
    days = [date(2020, 1, 1), date(2020, 1, 31), date(2020, 7, 10)]
    stock, spy = _market(days)
    key = pl.DataFrame(
        {
            "ticker": ["TEST.US"],
            "decision_month": [date(2020, 1, 1)],
            "feature_max_session": [date(2020, 1, 31)],
        }
    )
    target = build_identified_targets(key, stock, spy)
    assert target["target_status_h6"].to_list() == ["horizon_pending"]
    assert target["label_h6"].to_list() == [None]


def test_fold_horizon_and_scaler_reject_future_leaks() -> None:
    months = pl.date_range(FIRST_TRAIN_MONTH, date(2013, 6, 1), "1mo", eager=True).to_list()
    folds = sequence_windows(months)
    assert folds[0].test_months[0] == FIRST_OOS_MONTH
    broken = pl.DataFrame({"label_h6": [0, 1], "target_end_session": [FIRST_OOS_MONTH] * 2})
    with pytest.raises(ValueError, match="unavailable"):
        _identified_until(broken, date(2011, 6, 30))
    values = np.ones((3, 2, len(CHANNELS)), dtype=np.float32)
    width = len(PRICE_FEATURES)
    values[0, 0, :width] = 2
    parts = [np.array([index]) for index in range(3)]
    original = _scaled_fold(values, parts)
    values[2, :, :width] *= 30
    changed = _scaled_fold(values, parts)
    np.testing.assert_array_equal(original[0], changed[0])
    np.testing.assert_array_equal(original[1], changed[1])


def test_realized_test_labels_do_not_change_fitted_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "alpharank.replay.experiments.sequence_research.walk_forward.MODELS", ("ridge",)
    )
    train, validate, test = date(2020, 1, 1), date(2020, 7, 1), date(2021, 1, 1)
    dates = [train, train, validate, validate, test, test]
    metadata = pl.DataFrame(
        {
            "row_id": range(6),
            "decision_month": dates,
            "feature_max_session": dates,
            "decision_at": dates,
            "ticker": ["ONE.US", "TWO.US"] * 3,
            "label_h6": [0, 1] * 3,
            "target_end_session": [validate, validate, test, test, None, None],
        }
    )
    inputs = np.ones((6, 3, len(CHANNELS)), dtype=np.float32)
    inputs[1::2, :, 0] = 2.0
    window = HorizonWindow(1, (train,), (validate,), (test,), 6)
    before, audit_before = _fit_fold(inputs, metadata, window)
    mutated = metadata.with_columns(
        pl.when(pl.col("decision_month") == test)
        .then(1 - pl.col("label_h6"))
        .otherwise(pl.col("label_h6"))
        .alias("label_h6"),
    )
    after, audit_after = _fit_fold(inputs, mutated, window)
    assert before[0].equals(after[0])
    assert audit_before == audit_after
