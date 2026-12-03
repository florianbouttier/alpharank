from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alpharank.governance_contracts.common import sha256_path
from alpharank.replay.experiments.sequence_research.sec_profitability import (
    build_gross_profitability,
    unavailable_profitability,
)
from alpharank.replay.experiments.sequence_research.sec_profitability_package import (
    _resolve_issuers,
    run_sequence_profitability,
)

CIK = "0000000001"
OTHER = "0000000002"
POLICY = {
    "policy_id": "sec-filing-availability-v1",
    "timezone": "America/New_York",
    "date_only_assumption": "23:59:59",
    "operational_delay_hours": 24,
    "require_filing_version_id": True,
}


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def _decisions(*cutoffs: str) -> pl.DataFrame:
    times = [_utc(cutoff) for cutoff in cutoffs]
    return pl.DataFrame(
        {
            "decision_month": [t.date().replace(day=1) for t in times],
            "ticker": ["ABC.US"] * len(times),
            "cik": [CIK] * len(times),
            "decision_at": times,
        }
    )


def _fact(
    tag: str, value: float, accession_date: str, number: int, **overrides: object
) -> dict[str, object]:
    filed = _utc(accession_date)
    return {
        "cik": CIK,
        "tag": tag,
        "taxonomy": "us-gaap",
        "unit": "USD",
        "value": value,
        "period_start": date(2019, 1, 1) if tag == "GrossProfit" else None,
        "period_end": date(2019, 12, 31),
        "accession": f"0000000001-20-{number:06d}",
        "form": "10-K",
        "filing_date": filed.date(),
        "accepted_at": filed,
        "is_consolidated": True,
    } | overrides


def _facts(*rows: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema_overrides={"period_start": pl.Date, "accepted_at": pl.Datetime(time_zone="UTC")},
    )


def test_annual_profitability_uses_latest_available_versions_for_the_same_issuer() -> None:
    d = _decisions("2020-01-31T21:00:00", "2020-02-28T21:00:00", "2020-03-31T20:00:00")
    facts = _facts(
        _fact("GrossProfit", 100.0, "2020-01-29T17:00:00", 1),
        _fact("Assets", 1000.0, "2020-01-30T20:00:00", 2),
        _fact("GrossProfit", 120.0, "2020-02-28T15:00:00", 3, form="10-K/A"),
        _fact("GrossProfit", 1000.0, "2020-02-05T16:00:00", 4, cik=OTHER),
        _fact("Assets", 1.0, "2020-02-06T16:00:00", 5, unit="CAD"),
        _fact("GrossProfit", 999.0, "2020-02-07T16:00:00", 6, period_start=date(2019, 10, 1)),
        _fact("Assets", 200.0, "2020-02-10T16:00:00", 7, is_consolidated=False),
        _fact("Assets", 200.0, "2020-02-12T16:00:00", 8, taxonomy="company-extension"),
    )
    before = build_gross_profitability(d, facts, filing_policy=POLICY)
    assert before["gross_profitability"].to_list() == [0.1, 0.1, 0.12]
    assert before["available_at"].to_list() == [
        _utc("2020-01-31T20:00:00"),
        _utc("2020-01-31T20:00:00"),
        _utc("2020-02-29T15:00:00"),
    ]
    assert before["gross_profit_accession"].to_list() == [
        "0000000001-20-000001",
        "0000000001-20-000001",
        "0000000001-20-000003",
    ]
    changed = facts.with_columns(
        pl.when(pl.col("accession") == "0000000001-20-000003")
        .then(90.0)
        .otherwise(pl.col("value"))
        .alias("value")
    )
    after = build_gross_profitability(d, changed.reverse(), filing_policy=POLICY)
    assert_frame_equal(before.head(2), after.head(2))
    assert after["gross_profitability"].last() == 0.09


def test_requires_matching_period_and_conservative_filing_date_availability() -> None:
    dates = _decisions("2020-01-30T21:00:00", "2020-02-28T21:00:00")
    gp = _fact("GrossProfit", 100.0, "2020-01-24T16:00:00", 1)
    asset = _fact("Assets", 200.0, "2020-01-29T20:00:00", 2, accepted_at=None)
    incompatible = dict(asset, period_end=date(2019, 12, 30))
    missing = build_gross_profitability(dates, _facts(gp, incompatible), filing_policy=POLICY)
    assert missing["status"].to_list() == ["no_known_annual_pair"] * 2
    result = build_gross_profitability(dates, _facts(gp, asset), filing_policy=POLICY)
    assert result["gross_profitability"].to_list() == [None, 0.5]
    assert result["assets_availability_basis"].last() == "filing_date_end_of_day_fallback"
    assert result["assets_known_at"].last() == _utc("2020-01-30T04:59:59")


def test_zero_profit_is_preserved_and_stale_or_nonpositive_denominators_are_null() -> None:
    d = _decisions("2020-02-28T21:00:00", "2021-08-31T20:00:00")
    zero = _fact("GrossProfit", 0.0, "2020-01-29T17:00:00", 1)
    assets = _fact("Assets", 1000.0, "2020-01-30T20:00:00", 2)
    result = build_gross_profitability(d, _facts(zero, assets), filing_policy=POLICY)
    assert result["gross_profitability"].to_list() == [0.0, None]
    assert result["status"].to_list() == ["available", "stale_annual_period"]
    invalid = build_gross_profitability(
        d.head(1), _facts(zero, dict(assets, value=0.0)), filing_policy=POLICY
    )
    assert invalid.select("gross_profitability", "status").row(0) == (None, "nonpositive_assets")


def test_ambiguity_fails_closed_and_late_issuer_mapping_does_not_change_old_decisions() -> None:
    decisions = _decisions("2020-01-31T21:00:00", "2020-02-28T21:00:00").drop("cik")
    identities = pl.DataFrame(
        {
            "ticker": ["ABC.US", "ABC.US"],
            "cik": [CIK, OTHER],
            "known_at": [_utc("2019-01-01T18:00:00"), _utc("2020-02-05T18:00:00")],
            "effective_from": [date(2019, 1, 1), date(2020, 2, 1)],
            "effective_until": [date(2020, 2, 1), None],
        }
    )
    assert _resolve_issuers(decisions, identities)["cik"].to_list() == [CIK, OTHER]
    with pytest.raises(pl.exceptions.ComputeError, match="join keys"):
        _resolve_issuers(
            decisions, identities.with_columns(pl.lit(None, dtype=pl.Date).alias("effective_until"))
        )
    d = _resolve_issuers(decisions, identities)
    fact = _fact("GrossProfit", 100.0, "2020-01-29T17:00:00", 1)
    with pytest.raises(ValueError, match="Ambiguous SEC annual fact"):
        build_gross_profitability(d, _facts(fact, dict(fact, value=2000.0)), filing_policy=POLICY)


def test_blocked_universe_is_typed_nullable_and_preserves_every_key() -> None:
    d = _decisions("2020-01-31T21:00:00", "2020-02-28T21:00:00")
    result = unavailable_profitability(d, status="blocked_unverified_annual_source")
    assert result["gross_profitability"].dtype == pl.Float64
    assert result["gross_profitability"].null_count() == d.height
    assert_frame_equal(result.select(d.columns), d)


def _write_source(path: Path, payload: dict[str, object] | pl.DataFrame) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, pl.DataFrame):
        payload.write_parquet(path)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return {"path": str(path), "sha256": sha256_path(path)}


def _identity_source() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": ["ABC.US"],
            "cik": [CIK],
            "known_at": [_utc("2019-01-01T18:00:00")],
            "effective_from": [date(2019, 1, 1)],
            "effective_until": pl.Series([None], dtype=pl.Date),
        }
    )


def test_package_requires_linked_contexts_and_checks_exact_annual_fact_bytes(
    tmp_path: Path,
) -> None:
    common_dir = tmp_path / "common"
    snapshot_dir = tmp_path / "input_snapshot"
    seal = snapshot_dir / "lineage/sec/manifest.json"
    snapshot = snapshot_dir / "snapshot_manifest.json"

    market = _write_source(
        snapshot_dir / "SP500Price.parquet", pl.DataFrame({"date": [date(2020, 1, 31)]})
    )
    legacy = _write_source(
        tmp_path / "data_input_manifest.json",
        {
            "runtime_provenance": {
                "data_identifiers": {
                    "input_snapshot_id": "recorded_october_snapshot",
                    "source_input_sha256": {"sp500_price": market["sha256"]},
                }
            }
        },
    )
    grid = _decisions("2020-01-31T21:00:00").select("decision_month", "ticker")
    grid_path = tmp_path / "keys.parquet"
    _write_source(grid_path, grid)
    _write_source(
        common_dir / "manifest.json",
        {"comparison_eligible": True, "sources": {"legacy_run_manifest": legacy}},
    )
    policy_path = tmp_path / "filing_policy.json"
    _write_source(policy_path, POLICY)
    source_paths = {
        name: _write_source(tmp_path / name, pl.DataFrame({"value": [1.0]}))
        for name in ("financials_sec_companyfacts.parquet", "financials_sec_filing.parquet")
    }

    def seal_sources() -> None:
        sec = _write_source(seal, {"raw_sources": source_paths})
        _write_source(
            snapshot,
            {
                "composition_id": "recorded_october_snapshot",
                "source_packages": {
                    "sec": {"manifest_sha256": sec["sha256"], "run_id": "synthetic"}
                },
            },
        )

    seal_sources()
    blocked = run_sequence_profitability(
        common_dir, policy_path, tmp_path / "blocked", decision_universe_path=grid_path
    )
    assert blocked["available_rows"] == 0
    annual = tmp_path / "financials_sec_annual_facts.parquet"
    source_paths[annual.name] = _write_source(
        annual,
        _facts(
            _fact("GrossProfit", 100.0, "2020-01-29T17:00:00", 1),
            _fact("Assets", 1000.0, "2020-01-30T20:00:00", 2),
        ),
    )
    identity = tmp_path / "sec_issuer_identity_intervals.parquet"
    source_paths[identity.name] = _write_source(identity, _identity_source())
    seal_sources()
    ready = run_sequence_profitability(
        common_dir, policy_path, tmp_path / "qualified", decision_universe_path=grid_path
    )
    assert ready["available_rows"] == 1
    assert pl.read_parquet(tmp_path / "qualified/gross_profitability.parquet")[
        "gross_profitability"
    ].to_list() == [0.1]
    annual.write_bytes(b"not the sealed evidence")
    with pytest.raises(ValueError, match="hash differs"):
        run_sequence_profitability(
            common_dir, policy_path, tmp_path / "rejected", decision_universe_path=grid_path
        )
