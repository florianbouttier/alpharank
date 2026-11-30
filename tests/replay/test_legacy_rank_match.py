from __future__ import annotations

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alpharank.replay.experiments.rank_match import match_legacy_rank

DECISION_MONTH = date(2026, 1, 1)
HOLDING_MONTH = date(2026, 2, 1)


@pytest.fixture
def rank_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    legacy = pl.DataFrame(
        {
            "ticker": ["LIGHT", "RETAIN", "HEAVY", "UNCLASSIFIED", "HEALTH"],
            "target_weight": [0.10, 0.20, 0.30, 0.15, 0.25],
            "realized_return": [0.03, -0.02, 0.02, 0.01, 0.12],
        },
    ).with_columns(
        pl.lit("Legacy").alias("strategy"),
        pl.lit(DECISION_MONTH).alias("decision_month"),
        pl.lit(HOLDING_MONTH).alias("holding_month"),
        pl.lit(0.01).alias("benchmark_return"),
    )
    candidates = pl.DataFrame(
        [
            ("LIGHT", "Technology", 2.0, 0.03),
            ("RETAIN", "Technology", 9.5, -0.02),
            ("HEAVY", "Technology", 1.0, 0.02),
            ("UNCLASSIFIED", None, -5.0, 0.01),
            ("HEALTH", "Health Care", 20.0, 0.12),
            ("UNCLASSIFIED_CANDIDATE", None, 100.0, 0.45),
            ("OTHER_HEALTH", "Health Care", 18.0, 0.18),
            ("ZETA", "Technology", 9.0, 0.30),
            ("ALPHA", "Technology", 10.0, 0.15),
            ("BETA", "Technology", 9.0, -0.05),
        ],
        schema=["ticker", "Sector", "score", "future_return_1m"],
        orient="row",
    ).with_columns(
        pl.lit(DECISION_MONTH).alias("decision_month"),
        pl.lit(0.01).alias("benchmark_future_return_1m"),
        pl.lit("evaluable").alias("target_status_1m"),
    )
    return legacy, candidates


def test_matches_sector_slots_preserves_weights_and_breaks_score_ties(
    rank_inputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    legacy, candidates = rank_inputs

    holdings, swaps = match_legacy_rank(legacy, candidates)
    shuffled_holdings, shuffled_swaps = match_legacy_rank(legacy.reverse(), candidates.reverse())

    assert dict(holdings.select("ticker", "target_weight").iter_rows()) == {
        "ALPHA": 0.30,
        "BETA": 0.10,
        "HEALTH": 0.25,
        "RETAIN": 0.20,
        "UNCLASSIFIED": 0.15,
    }
    assert_frame_equal(holdings.sort("ticker"), shuffled_holdings.sort("ticker"))
    assert_frame_equal(swaps.sort("legacy_ticker"), shuffled_swaps.sort("legacy_ticker"))
    assert swaps.sort("legacy_ticker").select(
        "decision_month", "holding_month", "sector", "legacy_ticker", "boosting_ticker"
    ).rows() == [
        (DECISION_MONTH, HOLDING_MONTH, "Technology", "HEAVY", "ALPHA"),
        (DECISION_MONTH, HOLDING_MONTH, "Technology", "LIGHT", "BETA"),
    ]
    assert swaps.sort("legacy_ticker")["gross_contribution_delta"].to_list() == pytest.approx(
        [0.30 * (0.15 - 0.02), 0.10 * (-0.05 - 0.03)]
    )
    gross_delta = (holdings["target_weight"] * holdings["realized_return"]).sum() - (
        legacy["target_weight"] * legacy["realized_return"]
    ).sum()
    assert swaps["gross_contribution_delta"].sum() == pytest.approx(gross_delta)


def test_changes_to_realized_returns_leave_selection_unchanged(
    rank_inputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    legacy, candidates = rank_inputs
    holdings, swaps = match_legacy_rank(legacy, candidates)
    revised = candidates.with_columns(
        pl.when(pl.col("ticker") == "ALPHA")
        .then(-0.88)
        .when(pl.col("ticker") == "ZETA")
        .then(0.99)
        .otherwise(pl.col("future_return_1m"))
        .alias("future_return_1m")
    )

    revised_holdings, revised_swaps = match_legacy_rank(legacy, revised)

    intent_columns = ["ticker", "target_weight"]
    assert_frame_equal(
        holdings.select(intent_columns).sort("ticker"),
        revised_holdings.select(intent_columns).sort("ticker"),
    )
    assert (
        swaps["gross_contribution_delta"].sum() != revised_swaps["gross_contribution_delta"].sum()
    )


def test_selected_mature_missing_return_fails_instead_of_substituting_a_lower_score(
    rank_inputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    legacy, candidates = rank_inputs

    with pytest.raises(ValueError, match="Selected position without evaluable return.*ALPHA"):
        match_legacy_rank(legacy, _without_realized_return(candidates, "ALPHA"))


def test_unselected_missing_return_does_not_block_replay(
    rank_inputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    legacy, candidates = rank_inputs
    holdings, swaps = match_legacy_rank(legacy, candidates)

    censored_holdings, censored_swaps = match_legacy_rank(
        legacy, _without_realized_return(candidates, "ZETA")
    )

    assert_frame_equal(holdings, censored_holdings)
    assert_frame_equal(swaps, censored_swaps)


def _without_realized_return(candidates: pl.DataFrame, ticker: str) -> pl.DataFrame:
    is_ticker = pl.col("ticker") == ticker
    return candidates.with_columns(
        pl.when(is_ticker)
        .then(None)
        .otherwise(pl.col("future_return_1m"))
        .alias("future_return_1m"),
        pl.when(is_ticker)
        .then(pl.lit("ticker_target_unavailable"))
        .otherwise(pl.col("target_status_1m"))
        .alias("target_status_1m"),
    )


def test_rejects_missing_legacy_candidate_or_disagreeing_realized_return(
    rank_inputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    legacy, candidates = rank_inputs

    with pytest.raises(ValueError, match="Legacy position outside common universe"):
        match_legacy_rank(legacy, candidates.filter(pl.col("ticker") != "HEAVY"))

    inconsistent = legacy.with_columns(
        pl.when(pl.col("ticker") == "HEAVY")
        .then(0.40)
        .otherwise(pl.col("realized_return"))
        .alias("realized_return")
    )
    with pytest.raises(ValueError, match="Legacy and Boosting returns disagree"):
        match_legacy_rank(inconsistent, candidates)
