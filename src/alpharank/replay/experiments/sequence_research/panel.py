"""Market sequences and partially identified six-month top-decile labels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from alpharank.backtest.datasets import prepare_constituents_monthly
from alpharank.data.price_eligibility import (
    STANDARD_MONTHLY_PRICE_ELIGIBILITY_POLICY,
    build_monthly_price_eligibility,
)
from alpharank.portfolio.benchmark import completed_through_month
from alpharank.replay.sector_allocation import build_market_signal_cutoffs

KEY = ["decision_month", "ticker"]
LOOKBACK = 63
HORIZON = 6
POSITIVE_QUANTILE = 0.9
CHANNELS = (
    "relative_log_return",
    "intraday_log_return",
    "log_high_low",
    "change_log_volume",
    "relative_log_return_available",
    "intraday_log_return_available",
    "log_high_low_available",
    "change_log_volume_available",
)


@dataclass(frozen=True, slots=True)
class SequencePanel:
    """Unscaled Float32 market channels, indexed by the sorted metadata keys."""

    metadata: pl.DataFrame
    inputs: NDArray[np.float32]


def canonical_candidate_keys(
    prices: pl.DataFrame,
    constituents: pl.DataFrame,
    *,
    excluded_tickers: list[str],
    from_month: date,
    through_month: date,
) -> pl.DataFrame:
    """Rebuild the archived evaluation membership and liquidity screen at decision t."""
    eligible = build_monthly_price_eligibility(
        prices.filter(~pl.col("ticker").is_in(excluded_tickers)).with_columns(_date("date")),
        policy=STANDARD_MONTHLY_PRICE_ELIGIBILITY_POLICY,
    )
    date_column = "date" if "date" in constituents.columns else "Date"
    membership = prepare_constituents_monthly(constituents.with_columns(_date(date_column))).rename(
        {"year_month": "decision_month"}
    )
    return (
        eligible.filter(
            pl.col("price_eligible")
            & pl.col("decision_month").is_between(from_month, through_month)
        )
        .join(membership, on=KEY, how="semi")
        .select(KEY)
        .sort(KEY)
    )


def _session_map(benchmark: pl.DataFrame) -> pl.DataFrame:
    sessions = benchmark.select(_date("date"), pl.col("adjusted_close").cast(pl.Float64)).sort(
        "date"
    )
    invalid = sessions.filter(~_positive("adjusted_close") | pl.col("date").is_null())
    if sessions.is_empty() or invalid.height or sessions["date"].n_unique() != sessions.height:
        raise ValueError("SPY must have unique, dated, finite positive adjusted closes.")
    return sessions.with_row_index("session_index")


def _date(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).str.to_date("%Y-%m-%d")


def _positive(name: str) -> pl.Expr:
    value = pl.col(name)
    return (value.is_finite() & (value > 0)).fill_null(False)


def build_market_sequences(
    candidates: pl.DataFrame,
    prices: pl.DataFrame,
    benchmark: pl.DataFrame,
    *,
    lookback: int = LOOKBACK,
) -> SequencePanel:
    """Build consecutive SPY-session sequences with explicit per-field masks.

    No quote is carried forward across a missing day. The input sequence uses
    one extra prior SPY session to establish the first daily change.
    """
    if lookback < 2:
        raise ValueError("At least two lookback sessions are required.")
    sessions = _session_map(benchmark)
    cutoffs = build_market_signal_cutoffs(benchmark).with_columns(
        pl.col("decision_at").dt.convert_time_zone("America/New_York").dt.date().alias("date")
    )
    metadata = (
        candidates.select(KEY)
        .sort(KEY)
        .join(cutoffs, on="decision_month", how="left", validate="m:1")
        .join(sessions.select("date", "session_index"), on="date", how="left", validate="m:1")
        .rename({"date": "feature_max_session"})
        .with_row_index("row_id")
    )
    if metadata.is_empty() or metadata.select(KEY).is_duplicated().any():
        raise ValueError("Sequence decision keys must be nonempty and unique.")
    if metadata.filter(
        pl.col("session_index").is_null() | (pl.col("session_index") < lookback)
    ).height:
        raise ValueError("Candidate decisions require an exact SPY window and prior session.")
    daily = _daily_features(prices, sessions, metadata["ticker"].unique())
    inputs = _gather_windows(metadata, daily, sessions.height, lookback)
    return SequencePanel(metadata.drop("session_index"), inputs)


def _daily_features(
    prices: pl.DataFrame, sessions: pl.DataFrame, tickers: pl.Series
) -> pl.DataFrame:
    market = sessions.with_columns(
        pl.col("adjusted_close").log().diff().alias("market_log_return")
    ).select("date", "session_index", "market_log_return")
    joined = (
        prices.filter(pl.col("ticker").is_in(tickers.implode()))
        .select("ticker", _date("date"), "adjusted_close", "open", "close", "low", "high", "volume")
        .join(market, on="date", how="inner", validate="m:1")
        .sort(["ticker", "session_index"])
    )
    if joined.select("ticker", "session_index").is_duplicated().any():
        raise ValueError("Market prices have duplicate ticker-session observations.")
    lag_one = pl.col("session_index").cast(pl.Int64).diff().over("ticker") == 1
    data = joined.with_columns(
        pl.when(_positive("adjusted_close"))
        .then(pl.col("adjusted_close").log())
        .alias("log_close"),
        pl.when(_positive("volume")).then(pl.col("volume").log()).alias("log_volume"),
    ).select(
        "ticker",
        "session_index",
        pl.when(lag_one)
        .then(pl.col("log_close").diff().over("ticker") - pl.col("market_log_return"))
        .alias(CHANNELS[0]),
        pl.when(_positive("close") & _positive("open"))
        .then((pl.col("close") / pl.col("open")).log())
        .alias(CHANNELS[1]),
        pl.when(_positive("low") & _positive("high") & (pl.col("high") >= pl.col("low")))
        .then((pl.col("high") / pl.col("low")).log())
        .alias(CHANNELS[2]),
        pl.when(lag_one).then(pl.col("log_volume").diff().over("ticker")).alias(CHANNELS[3]),
    )
    return data.with_columns(
        pl.col(source).is_finite().fill_null(False).cast(pl.Float32).alias(mask)
        for source, mask in zip(CHANNELS[:4], CHANNELS[4:], strict=True)
    ).with_columns(
        pl.when(pl.col(mask) == 1).then(pl.col(source)).otherwise(0).cast(pl.Float32).alias(source)
        for source, mask in zip(CHANNELS[:4], CHANNELS[4:], strict=True)
    )


def _gather_windows(
    metadata: pl.DataFrame, daily: pl.DataFrame, session_count: int, lookback: int
) -> NDArray[np.float32]:
    windows = np.zeros((metadata.height, lookback, len(CHANNELS)), dtype=np.float32)
    by_ticker = daily.partition_by("ticker", as_dict=True)
    offsets = np.arange(lookback - 1, -1, -1)
    for symbol, rows in metadata.partition_by("ticker", as_dict=True).items():
        available = by_ticker.get(symbol)
        if available is None:
            raise ValueError(f"No market observations for eligible ticker {symbol[0]}.")
        series = np.zeros((session_count, len(CHANNELS)), dtype=np.float32)
        series[available["session_index"].to_numpy()] = available.select(CHANNELS).to_numpy()
        indexes = rows["session_index"].to_numpy()[:, None].astype(np.int64) - offsets
        windows[rows["row_id"].to_numpy()] = series[indexes]
    return windows


def build_identified_targets(
    metadata: pl.DataFrame,
    prices: pl.DataFrame,
    benchmark: pl.DataFrame,
) -> pl.DataFrame:
    """Label exact H6 outcomes only when top-decile membership is identified.

    Missing endpoints are never valued at a stale close. Class membership is
    assigned only when putting all unresolved names above or below the stock
    produces the same result. Ambiguous labels stay null, but are still scored.
    """
    benchmark_sessions = _session_map(benchmark)
    complete_month = completed_through_month(benchmark)
    ends = (
        benchmark_sessions.with_columns(pl.col("date").dt.truncate("1mo").alias("target_month"))
        .filter(pl.col("target_month") <= complete_month)
        .group_by("target_month")
        .agg(
            pl.col("date").max().alias("target_end_session"),
            pl.col("adjusted_close").sort_by("date").last().alias("benchmark_end"),
        )
    )
    marks = prices.select("ticker", _date("date"), pl.col("adjusted_close").cast(pl.Float64))
    target_panel = (
        metadata.select(*KEY, "feature_max_session")
        .with_columns(pl.col("decision_month").dt.offset_by(f"{HORIZON}mo").alias("target_month"))
        .join(ends, on="target_month", how="left", validate="m:1")
        .join(
            benchmark_sessions.select(
                pl.col("date").alias("feature_max_session"),
                pl.col("adjusted_close").alias("benchmark_start"),
            ),
            on="feature_max_session",
            validate="m:1",
        )
        .join(
            marks.rename({"adjusted_close": "stock_start"}),
            left_on=["ticker", "feature_max_session"],
            right_on=["ticker", "date"],
            how="left",
            validate="m:1",
        )
        .join(
            marks.rename({"adjusted_close": "stock_end"}),
            left_on=["ticker", "target_end_session"],
            right_on=["ticker", "date"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.when(_positive("stock_start") & _positive("stock_end"))
            .then(
                (pl.col("stock_end") / pl.col("stock_start"))
                / (pl.col("benchmark_end") / pl.col("benchmark_start"))
                - 1
            )
            .alias("exact_relative_return_h6")
        )
    )
    return _identify_top_decile(target_panel)


def _identify_top_decile(panel: pl.DataFrame) -> pl.DataFrame:
    value = pl.col("exact_relative_return_h6")
    population = pl.len().over("decision_month")
    unresolved = population - value.count().over("decision_month")
    rank = value.rank(method="average").over("decision_month")
    pending = pl.col("target_end_session").is_null()
    return (
        panel.with_columns(
            pl.when(rank / population >= POSITIVE_QUANTILE)
            .then(1)
            .when((rank + unresolved) / population < POSITIVE_QUANTILE)
            .then(0)
            .otherwise(None)
            .cast(pl.Int8)
            .alias("label_h6"),
            pl.when(pending)
            .then(pl.lit("horizon_pending"))
            .when(value.is_null())
            .then(pl.lit("unresolved_exact_endpoint"))
            .when(
                (rank / population < POSITIVE_QUANTILE)
                & ((rank + unresolved) / population >= POSITIVE_QUANTILE)
            )
            .then(pl.lit("top_decile_ambiguous"))
            .otherwise(pl.lit("identified_exact_outcome"))
            .alias("target_status_h6"),
        )
        .select(
            *KEY,
            "target_month",
            "target_end_session",
            "exact_relative_return_h6",
            "label_h6",
            "target_status_h6",
        )
        .sort(KEY)
    )
