from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from alpharank.governance_contracts.common import sha256_path
from alpharank.replay.experiments.rank_match import match_legacy_rank_intents
from alpharank.replay.experiments.sequence_research.cash_replay import value_cash_scenario
from alpharank.replay.experiments.sequence_research.execution import (
    evaluate_rank_sequence_experiment,
    freeze_sequence_intents,
    simulate_sequence_holdings,
)
from alpharank.replay.experiments.sequence_research.terminal_settlements import (
    resolve_terminal_exits,
)

COMPOSITION_ID = "test-sealed-composition"
MONTHS = (date(2022, 10, 1), date(2022, 11, 1))


@pytest.fixture
def intents() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ("Legacy", date(2022, 9, 1), MONTHS[0], "NLSN.US"),
            ("Legacy", MONTHS[0], MONTHS[1], "AAA.US"),
            ("LSTM", date(2022, 9, 1), MONTHS[0], "BBB.US"),
            ("LSTM", MONTHS[0], MONTHS[1], "BBB.US"),
        ],
        schema=["strategy", "decision_month", "holding_month", "ticker"],
        orient="row",
    ).with_columns(
        pl.lit(1.0).alias("target_weight"),
        pl.lit("Industrials").alias("sector"),
    )


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "snapshot"
    root.mkdir()
    _prices(
        [
            ("SPY.US", date(2022, 9, 30), 100.0),
            ("SPY.US", date(2022, 10, 3), 100.0),
            ("SPY.US", date(2022, 10, 31), 170.0),
            ("SPY.US", date(2022, 11, 1), 110.0),
            ("SPY.US", date(2022, 12, 1), 100.0),
        ]
    ).write_parquet(root / "SP500Price.parquet")
    _prices(
        [
            ("NLSN.US", date(2022, 10, 3), 20.0),
            ("AAA.US", date(2022, 11, 1), 10.0),
            ("AAA.US", date(2022, 12, 1), 11.0),
            ("BBB.US", date(2022, 10, 3), 10.0),
            ("BBB.US", date(2022, 11, 1), 12.0),
            ("BBB.US", date(2022, 12, 1), 12.0),
        ]
    ).write_parquet(root / "US_Finalprice.parquet")
    _seal_prices(root)
    return root


def _prices(rows: list[tuple[str, date, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["ticker", "date", "open"], orient="row").with_columns(
        pl.col("open").alias("close"),
        pl.col("open").alias("adjusted_close"),
        pl.lit(100).alias("volume"),
    )


def _seal_prices(root: Path) -> None:
    manifest = {
        "scope": "alpharank_composed_model_input",
        "composition_id": COMPOSITION_ID,
        "output_sha256": {p.name: sha256_path(p) for p in root.glob("*.parquet")},
        "validation": {"passed": True},
    }
    (root / "snapshot_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_slot_selection_never_needs_return_columns(intents: pl.DataFrame) -> None:
    legacy = intents.filter(
        (pl.col("strategy") == "Legacy") & (pl.col("holding_month") == MONTHS[0])
    )
    scores = pl.DataFrame(
        [("NLSN.US", "Industrials", 1.0), ("BBB.US", "Industrials", 2.0)],
        schema=["ticker", "Sector", "score"],
        orient="row",
    ).with_columns(pl.lit(date(2022, 9, 1)).alias("decision_month"))
    matched = match_legacy_rank_intents(legacy, scores, strategy="LSTM")
    assert matched.select("strategy", "ticker", "legacy_ticker", "target_weight").row(0) == (
        "LSTM",
        "BBB.US",
        "NLSN.US",
        1.0,
    )


def test_strict_execution_uses_peer_exit_open_and_terminal_cash(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    result = evaluate_rank_sequence_experiment(
        intents, snapshot, tmp_path / "strict", composition_id=COMPOSITION_ID, holding_months=MONTHS
    )
    assert result.status == "complete"
    assert result.holdings is not None
    assert result.monthly is not None
    assert result.attribution is not None
    terminal = result.holdings.filter(pl.col("ticker") == "NLSN.US").row(0, named=True)
    assert terminal["return_resolution"] == "resolved_terminal_event"
    assert terminal["terminal_event_id"] == "NLSN-2022-10-11-PRIVATE"
    assert terminal["ending_ticker"] == "__CASH__"
    assert terminal["realized_return"] == pytest.approx(0.40)
    legacy = result.monthly.filter(pl.col("strategy") == "Legacy").sort("holding_month")
    assert legacy["benchmark_return"].to_list() == pytest.approx([0.10, 1 / 1.1 - 1])
    assert legacy["transaction_cost"].to_list() == pytest.approx([0.001, 0.001])
    assert legacy["net_return"].to_list() == pytest.approx([0.999 * 1.4 - 1, 0.999 * 1.1 - 1])
    assert result.monthly.filter(pl.col("strategy") == "SPY")[
        "net_return"
    ].to_list() == pytest.approx(legacy["benchmark_return"].to_list())


def test_missing_open_on_any_arm_keeps_both_journals_and_blocks_all_economics(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    price_path = snapshot / "US_Finalprice.parquet"
    pl.read_parquet(price_path).filter(
        ~((pl.col("ticker") == "AAA.US") & (pl.col("date") == date(2022, 11, 1)))
    ).write_parquet(price_path)
    _seal_prices(snapshot)
    output = tmp_path / "strict"
    signal = datetime(2022, 10, 31, 17, tzinfo=timezone.utc)
    feature = datetime(2022, 10, 31, 16, 59, tzinfo=timezone.utc)
    intents = intents.with_columns(
        pl.when(pl.col("ticker") == "AAA.US").then(pl.lit(timestamp)).alias(column)
        for column, timestamp in (("signal_cutoff_at", signal), ("feature_max_asof_at", feature))
    )

    result = evaluate_rank_sequence_experiment(
        intents, snapshot, output, composition_id=COMPOSITION_ID, holding_months=MONTHS
    )

    assert result.holdings is None
    assert result.monthly is None
    assert result.status == "blocked_opening"
    opens = pl.read_parquet(output / "opening_execution_journal.parquet")
    exits = pl.read_parquet(output / "rebalance_valuation_journal.parquet")
    assert opens.height == exits.height == intents.height
    assert opens.filter(pl.col("ticker") == "AAA.US")["execution_status"].item() == (
        "opening_quote_unavailable"
    )
    assert exits.filter(pl.col("ticker") == "AAA.US")["valuation_status"].item() == (
        "opening_execution_blocked"
    )
    assert exits.filter(pl.col("ticker") == "AAA.US").select(
        "signal_cutoff_at", "feature_max_asof_at_supplied", "signal_cutoff_basis"
    ).row(0) == (signal, feature, "supplied_decision_clock")
    receipt = json.loads((output / "sequence_execution_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "blocked_opening"
    assert receipt["files"]["rebalance_valuation_journal.parquet"] == sha256_path(
        output / "rebalance_valuation_journal.parquet"
    )
    empty_settlements = pl.DataFrame(
        schema={"ticker": pl.String, "exit_date": pl.Date, "scenario_basis": pl.String}
    )
    holdings, refused = value_cash_scenario(
        freeze_sequence_intents(intents, MONTHS), opens, exits, empty_settlements
    )
    cash = holdings.filter(pl.col("ticker") == "__CASH__").row(0, named=True)
    assert cash["execution_at"] is None
    assert cash["target_weight"] == 1.0
    assert refused.select("ticker", "executed_weight", "observed_return").row(0) == (
        "AAA.US",
        0.0,
        None,
    )
    assert holdings.filter(pl.col("ticker") == "AAA.US").is_empty()
    monthly, _ = simulate_sequence_holdings(holdings)
    row = monthly.filter(
        (pl.col("strategy") == "Legacy") & (pl.col("holding_month") == MONTHS[-1])
    ).row(0, named=True)
    assert row["net_return"] == row["transaction_cost"] == 0.0


def test_terminal_overlay_is_scoped_and_keeps_unobserved_return_null(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    price_path = snapshot / "US_Finalprice.parquet"
    prices = pl.read_parquet(price_path).filter(
        ~((pl.col("ticker") == "BBB.US") & (pl.col("date") == date(2022, 12, 1)))
    )
    prices.write_parquet(price_path)
    _seal_prices(snapshot)
    strict = evaluate_rank_sequence_experiment(
        intents, snapshot, tmp_path / "strict", composition_id=COMPOSITION_ID, holding_months=MONTHS
    )
    event = {
        "ticker": "BBB.US",
        "exit_date": "2022-12-01",
        "effective_date": "2022-11-15",
        "known_at": "2022-11-15T17:00:00+00:00",
        "source_url": "https://example.com/filing",
        "event_id": "BBB-CASH-FLOOR",
        "cash_per_share": 6.0,
        "successor_ticker": None,
        "exchange_ratio": None,
        "basis": "cash_floor_unpriced_cvr",
        "notes": "Fixture cash floor.",
    }
    config = tmp_path / "research_overlay.json"
    payload = {"schema_version": 1, "composition_id": COMPOSITION_ID, "events": [event]}
    config.write_text(json.dumps(payload), encoding="utf-8")
    resolved, settlement = resolve_terminal_exits(
        strict.valuation_journal, prices, config, composition_id=COMPOSITION_ID
    )
    holdings, refused = value_cash_scenario(
        freeze_sequence_intents(intents, MONTHS), strict.opening_journal, resolved, settlement
    )
    assert refused.is_empty()
    row = holdings.filter(
        (pl.col("ticker") == "BBB.US") & (pl.col("holding_month") == MONTHS[-1])
    ).row(0, named=True)
    assert row["observed_return"] is None
    assert row["realized_return"] == -0.5
    assert row["scenario_basis"] == "cash_floor_unpriced_cvr"
    assert strict.status == "blocked_valuation"
    event["known_at"] = "2022-12-01T22:00:00+00:00"
    config.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="known before exit"):
        resolve_terminal_exits(
            strict.valuation_journal, prices, config, composition_id=COMPOSITION_ID
        )


def test_missing_exit_even_on_last_fixed_month_blocks_all_economics(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    benchmark_path = snapshot / "SP500Price.parquet"
    pl.read_parquet(benchmark_path).filter(pl.col("date") != date(2022, 12, 1)).write_parquet(
        benchmark_path
    )
    _seal_prices(snapshot)

    result = evaluate_rank_sequence_experiment(
        intents, snapshot, tmp_path / "strict", composition_id=COMPOSITION_ID, holding_months=MONTHS
    )

    assert result.status == "blocked_valuation"
    assert result.monthly is None
    assert result.valuation_journal.filter(pl.col("holding_month") == MONTHS[-1])[
        "valuation_status"
    ].unique().to_list() == ["pending_next_market_open"]


def test_rejects_an_incomplete_arm_calendar(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="calendar"):
        evaluate_rank_sequence_experiment(
            intents.filter(pl.col("ticker") != "AAA.US"),
            snapshot,
            tmp_path / "strict",
            composition_id=COMPOSITION_ID,
            holding_months=MONTHS,
        )


def test_rejects_price_changes_against_the_frozen_snapshot(
    intents: pl.DataFrame, snapshot: Path, tmp_path: Path
) -> None:
    price_path = snapshot / "US_Finalprice.parquet"
    pl.read_parquet(price_path).with_columns(pl.col("open") * 2).write_parquet(price_path)
    with pytest.raises(ValueError, match="Sealed price bytes do not match"):
        evaluate_rank_sequence_experiment(
            intents,
            snapshot,
            tmp_path / "strict",
            composition_id=COMPOSITION_ID,
            holding_months=MONTHS,
        )
