from __future__ import annotations

import base64
import gzip
import json
import re
import shutil
import subprocess
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import polars as pl
import pytest

from alpharank.governance_contracts.common import sha256_path
from alpharank.portfolio.daily.monthly_reference import build_monthly_reference_ledger
from alpharank.reporting.strategy_analysis import (
    AnalysisQuery,
    prepare_analysis_dataset,
    query_analysis,
)
from alpharank.reporting.strategy_analysis.coverage import monthly_fallback_window
from alpharank.reporting.strategy_analysis.dataset import (
    AnalysisDataset,
    read_packed_performance_payload,
    read_performance_payload,
)
from alpharank.reporting.strategy_analysis.offline import attach_offline_inputs, offline_inputs
from alpharank.reporting.strategy_analysis.report import (
    load_analysis_report,
    write_daily_analysis_report,
    write_monthly_reference_report,
)
from alpharank.reporting.strategy_analysis.server import create_analysis_server
from alpharank.reporting.strategy_analysis.version_catalog import (
    load_analysis_collection,
    write_analysis_collection,
)
from alpharank.reporting.strategy_analysis.versions import backtest_version

BENCHMARK = "SPY · Total return"


def _browser_queries(
    node: str, dataset: AnalysisDataset, queries: list[AnalysisQuery]
) -> list[dict[str, Any]]:
    module = (
        Path(__file__).resolve().parents[3] / "src/alpharank/portfolio/daily/browser_analysis.mjs"
    )
    script = f"""
        import {{ readFileSync }} from "node:fs";
        import {{ analyzeOffline }} from "{module.as_uri()}";
        const {{payload, queries}} = JSON.parse(readFileSync(0, "utf8"));
        process.stdout.write(JSON.stringify(queries.map(query => analyzeOffline(payload, query))));
    """
    payload = attach_offline_inputs(dataset, analysis={"sources": dataset.sources})
    requests = [
        {
            "start": query.start.isoformat(),
            "end": query.end.isoformat(),
            "source": query.source,
            "sleeves": query.sleeves,
            "frontier": query.frontier,
        }
        for query in queries
    ]
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps({"payload": payload, "queries": requests}, allow_nan=False),
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _assert_same_analysis(browser: Any, canonical: Any, path: str = "analysis") -> None:
    if isinstance(canonical, dict):
        assert browser.keys() == canonical.keys(), path
        for key in canonical:
            _assert_same_analysis(browser[key], canonical[key], f"{path}.{key}")
    elif isinstance(canonical, list):
        assert len(browser) == len(canonical), path
        for index, (actual, expected) in enumerate(zip(browser, canonical, strict=True)):
            _assert_same_analysis(actual, expected, f"{path}[{index}]")
    elif isinstance(canonical, float):
        assert browser == pytest.approx(canonical, rel=1e-10, abs=1e-10), path
    else:
        assert type(browser) is type(canonical) and browser == canonical, path


def _snapshot(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "snapshot"
    root.mkdir()
    days = ["2026-01-30", "2026-02-02", "2026-02-03", "2026-02-27"]
    for filename, ticker, values in [
        ("US_Finalprice.parquet", "A", [100.0, 90.0, 105.0, 110.0]),
        ("SP500Price.parquet", "SPY.US", [100.0, 99.0, 103.0, 105.0]),
    ]:
        pl.DataFrame(
            {"ticker": [ticker] * 4, "date": days, "adjusted_close": values}
        ).write_parquet(root / filename)
    manifest = root / "snapshot_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "composition_id": "fixture",
                "output_sha256": {
                    name: sha256_path(root / name)
                    for name in ["US_Finalprice.parquet", "SP500Price.parquet"]
                },
            }
        )
    )
    return root, manifest


def _payload(tmp_path: Path) -> dict:
    root, manifest = _snapshot(tmp_path)
    names = ["Alpha", "Beta", "Gamma", BENCHMARK]
    return {
        "schema_version": 5,
        "generated_at_utc": "2026-03-01T00:00:00+00:00",
        "title": "Fixture",
        "strategy_order": names,
        "strategies": [
            {
                "label": name,
                "family": "Benchmark" if name == BENCHMARK else "Boosting",
                "color": "#2563eb",
                "status": "rd",
            }
            for name in names
        ],
        "monthly": [
            {
                "strategy": name,
                "holding_month": "2026-02-01",
                "decision_month": "2026-01-01",
                "net_return": 0.05 if name == BENCHMARK else 0.099,
                "benchmark_return": 0.05,
                "transaction_cost": 0.0 if name == BENCHMARK else 0.001,
                "turnover": 0.0 if name == BENCHMARK else 1.0,
                "n_positions": 1,
            }
            for name in names
        ],
        "holdings": [
            {
                "strategy": name,
                "ticker": "A",
                "holding_month": "2026-02-01",
                "decision_month": "2026-01-01",
                "target_weight": 1.0,
                "realized_return": 0.1,
            }
            for name in names[:-1]
        ],
        "calendar": {"start": "2026-02-01", "end": "2026-02-01", "months": 1},
        "metric_fields": ["cagr", "max_drawdown"],
        "metric_windows": {"2026-02-01|2026-02-01": [[0.1, -0.1]] * 4},
        "portfolio_composer": {"strategy_order": names[:-1]},
        "strategy_frontiers": {"strategy_order": names[:-1]},
        "current_portfolio": {"holding_month": "2026-03-01", "holdings": []},
        "methodologies": [{"title": "Fixture method", "pseudo_code": ["Do not drop this"]}],
        "lineage": {
            "composition_id": "fixture",
            "snapshot_dir": str(root),
            "source_files": [
                {
                    "role": "snapshot_manifest",
                    "path": str(manifest),
                    "sha256": sha256_path(manifest),
                }
            ],
        },
    }


def test_service_uses_requested_daily_dates_and_preserves_all_source_fields(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    before = deepcopy(payload)
    dataset = prepare_analysis_dataset(payload)
    view = query_analysis(dataset, AnalysisQuery(date(2026, 2, 3), date(2026, 2, 28)))
    assert payload == before
    assert view["anchor_date"] == "2026-02-02"
    assert view["end_date"] == "2026-02-27"
    assert view["series"]["Alpha"]["metrics"]["total_return"] == pytest.approx(1.099 / 0.899 - 1)


def test_offline_browser_matches_canonical_windows_frontier_and_gaps(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser/Python parity.")
    base = prepare_analysis_dataset(_payload(tmp_path))
    changed = (pl.col("strategy") == "Beta") & (pl.col("valuation_date") == date(2026, 2, 2))
    gap = (pl.col("strategy") == "Gamma") & (pl.col("valuation_date") == date(2026, 2, 3))
    complete = base.ledgers["history"].with_columns(
        pl.when(changed).then(pl.col(name) * 1.07).otherwise(pl.col(name)).alias(name)
        for name in ("wealth", "month_factor")
    )
    historical = complete.with_columns(
        pl.when(gap).then(None).otherwise(pl.col("wealth")).alias("wealth")
    )
    names = ("Alpha", "Beta")
    dataset = replace(
        base,
        ledgers=base.ledgers | {"history": historical, "recent": complete},
        sources=base.sources | {"recent": base.sources["history"]},
    )
    queries = [
        AnalysisQuery(date(2026, 2, 2), date(2026, 2, 28), sleeves=names, frontier=True),
        AnalysisQuery(date(2026, 2, 3), date(2026, 2, 28), sleeves=("Gamma",)),
        AnalysisQuery(date(2026, 2, 27), date(2026, 2, 28)),
        AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28), "monthly_reference", names),
        AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28), "recent", names),
    ]
    results = _browser_queries(node, dataset, queries)
    for query, browser in zip(queries, results, strict=True):
        _assert_same_analysis(browser, query_analysis(dataset, query))


def test_browser_matches_compound_losses_on_sealed_years_weekends_and_gaps(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser/Python parity.")
    base = prepare_analysis_dataset(_payload(tmp_path))
    months = pl.date_range(date(2021, 12, 1), date(2023, 12, 1), "1mo", eager=True)
    days = [
        day - timedelta(days=max(0, day.weekday() - 4)) for day in months.dt.month_end().to_list()
    ]
    calendar = pl.DataFrame({"strategy": [BENCHMARK] * len(days), "valuation_date": days})
    monthly = pl.DataFrame(
        [
            {"strategy": name, "holding_month": month, "net_return": value, "transaction_cost": 0.0}
            for name, returns in [
                ("Alpha", [-0.1, 0.02] + [0.001] * 10 + [0.004, 0.006] * 6),
                ("Beta", [-0.01, 0.07] + [0.003] * 10 + [0.002, 0.006] * 6),
                ("Gamma", [-0.12, 0.01] + [0.008] * 10 + [0.001, 0.003] * 6),
                (BENCHMARK, [-0.2, 0.09] + [0.001] * 10 + [0.009, 0.015] * 6),
            ]
            for month, value in zip(months.to_list()[1:], returns, strict=True)
        ]
    )
    ledger = build_monthly_reference_ledger(monthly, calendar, benchmark_strategy=BENCHMARK)
    gap = (pl.col("strategy") == "Gamma") & (pl.col("valuation_date") == date(2022, 12, 30))
    strict = ledger.with_columns(
        pl.when(gap).then(None).otherwise(pl.col("wealth")).alias("wealth")
    )
    bounds = {"min_date": "2022-01-01", "max_date": "2023-12-31"}
    dataset = replace(
        base,
        ledgers={"history": strict, "monthly_reference": ledger},
        sources={"history": bounds, "monthly_reference": bounds},
    )
    queries = [
        AnalysisQuery(date(2022, 1, 1), date(2023, 12, 31), source, ("Alpha", "Beta"))
        for source in ("history", "monthly_reference")
    ]
    queries.append(AnalysisQuery(date(2022, 1, 15), date(2023, 12, 15)))
    results = _browser_queries(node, dataset, queries)
    for query, browser in zip(queries, results, strict=True):
        canonical = query_analysis(dataset, query)
        for name, row in canonical["series"].items():
            observed = browser["series"][name]
            _assert_same_analysis(observed["loss_risk"], row["loss_risk"])
            _assert_same_analysis(observed["points"], row["points"])
    for result in results[:2]:
        assert result["end_date"] == "2023-12-29"
        mix = result["series"]["Portefeuille composé"]["loss_risk"]
        assert (mix["complete_months"], mix["complete_12m"]) == (24, 13)
        assert mix["worst_month"]["start_date"] == "2022-01-01"
        assert mix["worst_month_excess"]["start_date"] == "2022-02-01"
        assert mix["worst_year"]["start_date"] == "2022-01-01"
        assert mix["worst_year_excess"]["end_date"] == "2023-12-31"
    missing = results[0]["series"]["Gamma"]["loss_risk"]
    assert missing["unavailable_months"] == missing["unavailable_12m"] == 2
    assert missing["worst_12m"] is missing["worst_year_excess"] is None
    assert results[1]["series"]["Gamma"]["loss_risk"]["unavailable_months"] == 0
    partial = results[2]["series"]["Alpha"]["loss_risk"]
    assert partial["complete_months"] == 22
    assert partial["worst_year"] is None


@pytest.mark.parametrize(
    ("last_close", "include_calendar", "expected"),
    [(15, True, 0), (28, False, 0), (28, True, 1)],
)
def test_daily_holiday_needs_a_matching_sealed_calendar_in_both_engines(
    tmp_path: Path, last_close: int, include_calendar: bool, expected: int
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser/Python parity.")
    base = prepare_analysis_dataset(_payload(tmp_path))
    ledgers = {}
    for source, frame in base.ledgers.items():
        if source == "monthly_reference" and not include_calendar:
            continue
        terminal_day = 28 if source == "monthly_reference" else last_close
        dates = {
            date(2026, 1, 30): date(2024, 2, 29),
            date(2026, 2, 2): date(2024, 3, 1),
            date(2026, 2, 3): date(2024, 3, 14),
            date(2026, 2, 27): date(2024, 3, terminal_day),
        }
        ledgers[source] = frame.with_columns(
            pl.col("valuation_date").replace_strict(dates),
            pl.lit(date(2024, 3, 1)).alias("holding_month"),
        )
    bounds = {"min_date": "2024-03-01", "max_date": "2024-03-31"}
    dataset = replace(base, ledgers=ledgers, sources=dict.fromkeys(ledgers, bounds))
    queries = [AnalysisQuery(date(2024, 3, 1), date(2024, 3, day)) for day in (28, 31)]
    for query, browser in zip(queries, _browser_queries(node, dataset, queries), strict=True):
        canonical = query_analysis(dataset, query)
        _assert_same_analysis(browser, canonical)
        expected_months = expected if query.end.day == 31 else 0
        assert canonical["series"]["Alpha"]["loss_risk"]["complete_months"] == expected_months
        assert canonical["end_date"] == date(2024, 3, last_close).isoformat()


def test_preparation_rejects_price_hash_drift_instead_of_using_revised_quotes(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    path = tmp_path / "snapshot" / "US_Finalprice.parquet"
    frame = pl.read_parquet(path).with_columns(
        (pl.col("adjusted_close") * 2).alias("adjusted_close")
    )
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_analysis_dataset(payload)


def test_monthly_reference_is_explicit_and_does_not_fabricate_daily_prices(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    source = tmp_path / "snapshot" / "US_Finalprice.parquet"
    pl.read_parquet(source).filter(pl.col("date") != "2026-02-03").write_parquet(source)
    manifest_path = tmp_path / "snapshot" / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_sha256"][source.name] = sha256_path(source)
    manifest_path.write_text(json.dumps(manifest))
    payload["lineage"]["source_files"][0]["sha256"] = sha256_path(manifest_path)
    dataset = prepare_analysis_dataset(payload)
    strict = query_analysis(dataset, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28)))
    fallback = query_analysis(
        dataset, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28), "monthly_reference")
    )
    assert strict["series"]["Alpha"]["metrics"]["max_drawdown"] is None
    assert strict["price_gaps"][0]["ticker"] == "A"
    assert strict["price_gaps"][0]["dates"] == ["2026-02-03"]
    assert fallback["frequency"] == "monthly"
    assert fallback["series"]["Alpha"]["metrics"]["total_return"] == pytest.approx(0.099)
    assert len(fallback["series"]["Alpha"]["points"]) == 2
    assert (
        dataset.ledgers["history"].filter(pl.col("strategy") == "Alpha")["wealth"].null_count() == 1
    )
    assert fallback["price_gaps"] == strict["price_gaps"]
    history = dataset.ledgers["history"]
    day = date(2026, 2, 3)
    sparse = history.filter((pl.col("strategy") != "Beta") | (pl.col("valuation_date") != day))
    compact = offline_inputs(replace(dataset, ledgers={"history": sparse}))["ledgers"]["history"]
    assert compact["series"]["Alpha"]["wealth"][2] is None
    assert "date_indices" not in compact["series"]["Alpha"]
    assert compact["series"]["Beta"]["date_indices"] == [0, 1, 3]


def test_monthly_reference_never_rounds_partial_month_dates_silently(tmp_path: Path) -> None:
    dataset = prepare_analysis_dataset(_payload(tmp_path))
    strict = query_analysis(dataset, AnalysisQuery(date(2026, 2, 3), date(2026, 2, 28)))
    assert strict["monthly_fallback"]["available"] is False
    with pytest.raises(ValueError, match="mois complets"):
        query_analysis(
            dataset, AnalysisQuery(date(2026, 2, 3), date(2026, 2, 28), "monthly_reference")
        )


def test_monthly_fallback_proposes_only_contained_complete_months() -> None:
    view = monthly_fallback_window(date(2020, 1, 10), date(2026, 8, 17), enabled=True)
    assert view["start"] == "2020-02-01" and view["end"] == "2026-07-31"
    assert view["available"] is True and view["period_changed"] is True
    exact = monthly_fallback_window(date(2024, 2, 1), date(2024, 2, 29), enabled=True)
    assert exact["period_changed"] is False
    assert (
        monthly_fallback_window(date(2026, 2, 3), date(2026, 2, 28), enabled=True)["available"]
        is False
    )


def test_daily_writer_keeps_complete_payload_and_refuses_to_overwrite(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    paths = write_daily_analysis_report(
        payload,
        output_dir=tmp_path / "reports" / "first",
        generated_at_utc=datetime.now(timezone.utc),
    )
    combined = read_performance_payload(paths["report"])
    assert combined["analysis"]["initial_view"]["series"]["Alpha"]["points"][0]["wealth"] == 1.0
    offline = combined["analysis"]["offline"]
    assert offline["schema_version"] == 1
    assert offline["benchmark_strategy"] == BENCHMARK
    assert offline["ledgers"]["monthly_reference"]["dates"] == ["2026-01-30", "2026-02-27"]
    history = offline["ledgers"]["history"]
    assert history["dates"] == ["2026-01-30", "2026-02-02", "2026-02-03", "2026-02-27"]
    assert history["series"]["Alpha"]["wealth"] == pytest.approx([1.0, 0.899, 1.049, 1.099])
    assert history["series"]["Alpha"]["holding_month"] == ["2026-02-01"] * 4
    assert history["series"]["Alpha"]["sealed_monthly_return"] == [0.099] * 4
    assert "date_indices" not in history["series"]["Alpha"]
    for key in payload:
        if key != "generated_at_utc":
            assert combined[key] == payload[key]
    assert (
        load_analysis_report(paths["report"].parent).sources["history"]["max_date"] == "2026-02-28"
    )
    with pytest.raises(ValueError, match="overwrite"):
        write_daily_analysis_report(
            payload, output_dir=paths["report"].parent, generated_at_utc=datetime.now(timezone.utc)
        )


def test_report_defaults_to_all_history_including_prior_years(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    path = tmp_path / "snapshot" / "snapshot_manifest.json"
    manifest = json.loads(path.read_text())
    dates = ["2025-11-28", "2025-12-01", "2025-12-31", "2026-01-02", "2026-01-30"]
    for filename, ticker, prices in [
        ("US_Finalprice.parquet", "A", [100, 90, 110, 108, 132]),
        ("SP500Price.parquet", "SPY.US", [100, 99, 105, 104, 108.15]),
    ]:
        quote_path = path.with_name(filename)
        pl.DataFrame(
            {"date": dates, "ticker": ticker, "adjusted_close": prices},
            schema_overrides={"adjusted_close": pl.Float64},
        ).write_parquet(quote_path)
        manifest["output_sha256"][filename] = sha256_path(quote_path)
    path.write_text(json.dumps(manifest))
    payload["lineage"]["source_files"][0]["sha256"] = sha256_path(path)
    december = {"decision_month": "2025-11-01", "holding_month": "2025-12-01"}
    january = {"decision_month": "2025-12-01", "holding_month": "2026-01-01"}
    payload["holdings"] = [row | december for row in payload["holdings"]] + [
        row | january | {"realized_return": 0.2} for row in payload["holdings"]
    ]
    january_returns = [
        row | january | {"net_return": 0.03 if row["strategy"] == BENCHMARK else 0.199,
                         "benchmark_return": 0.03}
        for row in payload["monthly"]
    ]
    payload["monthly"] = [row | december for row in payload["monthly"]] + january_returns
    payload["calendar"] = {"start": "2025-12-01", "end": "2026-01-01", "months": 2}
    now = datetime.now(timezone.utc)
    daily = write_daily_analysis_report(payload, output_dir=tmp_path / "daily", generated_at_utc=now)
    monthly = write_monthly_reference_report(
        payload,
        output_dir=tmp_path / "monthly",
        generated_at_utc=now,
        snapshot_manifest=path,
        benchmark_strategy=BENCHMARK,
        selected_strategies=["Alpha"],
        label="Référence mensuelle",
        warning="Rendements scellés.",
    )
    for result, source in [(daily, "history"), (monthly, "monthly_reference")]:
        analysis = read_performance_payload(result["report"])["analysis"]
        assert analysis["default_start"] == "2025-12-01"
        assert analysis["default_end"] == "2026-01-31"
        assert analysis["initial_view"]["anchor_date"] == "2025-11-28"
        assert analysis["offline"]["ledgers"][source]["dates"][-1] == "2026-01-30"


def test_http_viewer_returns_exact_queries_and_rejects_unsafe_or_invalid_requests(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    paths = write_daily_analysis_report(
        payload,
        output_dir=tmp_path / "reports" / "first",
        generated_at_utc=datetime.now(timezone.utc),
    )
    server = create_analysis_server(paths["report"].parent, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/analysis?start=2026-02-03&end=2026-02-28") as response:
            view = json.load(response)
        assert view["anchor_date"] == "2026-02-02"
        for route in [
            "/api/analysis?start=2026-02-28&end=2026-02-03",
            "/api/analysis?start=2026-02-03&start=2026-02-04&end=2026-02-28",
            "/api/analysis?start=2026-02-03&end=2026-02-28&source=unknown",
        ]:
            with pytest.raises(HTTPError) as error:
                urlopen(base + route)
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/", headers={"Host": "untrusted.example"}))
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/../../.env")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _version_report(tmp_path: Path, name: str, ending_price: float) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    payload = _payload(directory)
    source = directory / "snapshot" / "US_Finalprice.parquet"
    pl.read_parquet(source).with_columns(
        pl.when(pl.col("date") == "2026-02-27")
        .then(pl.lit(ending_price))
        .otherwise(pl.col("adjusted_close"))
        .alias("adjusted_close")
    ).write_parquet(source)
    manifest_path = directory / "snapshot" / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_sha256"][source.name] = sha256_path(source)
    manifest_path.write_text(json.dumps(manifest))
    payload["lineage"]["source_files"][0]["sha256"] = sha256_path(manifest_path)
    for row in payload["monthly"]:
        if row["strategy"] != BENCHMARK:
            row["net_return"] = ending_price / 100 - 1 - 0.001
    for row in payload["holdings"]:
        row["realized_return"] = ending_price / 100 - 1
    return write_daily_analysis_report(
        payload, output_dir=directory / "report", generated_at_utc=datetime.now(timezone.utc)
    )["report"]


def test_economic_version_ignores_ui_time_and_frozen_price_followup(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    dataset = prepare_analysis_dataset(payload)
    identity = backtest_version(dataset)
    payload["generated_at_utc"] = "2026-11-22T00:00:00+00:00"
    payload["analysis"] = {"cosmetic_revision": "another render"}
    payload["recent_valuation"] = {"latest_close": "2026-11-20"}
    assert backtest_version(dataset)["id"] == identity["id"]
    payload["lineage"]["replay_git_commit"] = "a" * 40
    assert backtest_version(dataset)["id"] != identity["id"]


def test_version_catalog_keeps_archives_and_rejects_duplicate_economic_versions(
    tmp_path: Path,
) -> None:
    old = _version_report(tmp_path, "old", 110.0)
    current = _version_report(tmp_path, "current", 120.0)
    hashes = [sha256_path(old), sha256_path(current)]
    paths = write_analysis_collection(
        current,
        archive_reports=[old],
        output_dir=tmp_path / "collection",
        generated_at_utc=datetime.now(timezone.utc),
    )
    collection = load_analysis_collection(paths["report"].parent)
    assert len(collection.datasets) == 2
    assert (
        collection.default_version_id
        == backtest_version(load_analysis_report(current.parent))["id"]
    )
    assert [sha256_path(old), sha256_path(current)] == hashes
    for dataset in collection.datasets.values():
        assert len(dataset.payload["analysis"]["versions"]["entries"]) == 2
    catalog = json.loads(paths["versions_catalog"].read_text())
    child = next(
        entry for entry in catalog["entries"] if entry["id"] != catalog["default_version_id"]
    )
    default = collection.datasets[collection.default_version_id].payload["analysis"]
    archived = paths["report"].parent / child["report"]["path"]
    assert default["offline_versions"] == [child["id"]]
    assert (
        f'<script type="application/octet-stream" id="archive-{child["id"]}">'
        f"{read_packed_performance_payload(archived)}</script>"
        in paths["report"].read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match="root catalog"):
        load_analysis_collection((paths["report"].parent / child["report"]["path"]).parent)
    with pytest.raises(ValueError, match="Duplicate economic"):
        write_analysis_collection(
            current,
            archive_reports=[current],
            output_dir=tmp_path / "duplicate",
            generated_at_utc=datetime.now(timezone.utc),
        )
    with pytest.raises(ValueError, match="overwrite"):
        write_analysis_collection(
            current,
            archive_reports=[old],
            output_dir=tmp_path / "collection",
            generated_at_utc=datetime.now(timezone.utc),
        )


def test_version_catalog_rejects_a_modified_report_or_an_escaped_path(tmp_path: Path) -> None:
    current = _version_report(tmp_path, "current", 120.0)
    paths = write_analysis_collection(
        current,
        archive_reports=[],
        output_dir=tmp_path / "collection",
        generated_at_utc=datetime.now(timezone.utc),
    )
    path = paths["versions_catalog"]
    catalog = json.loads(path.read_text())
    original = deepcopy(catalog)
    catalog["entries"][0]["report"]["path"] = "../outside.html"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="path|SHA"):
        load_analysis_collection(path.parent)
    path.write_text(json.dumps(original))
    paths["report"].write_text(paths["report"].read_text() + "changed")
    with pytest.raises(ValueError, match="SHA"):
        load_analysis_collection(path.parent)


def test_version_api_binds_each_query_and_comparison_to_exact_captured_versions(
    tmp_path: Path,
) -> None:
    old = _version_report(tmp_path, "old", 110.0)
    current = _version_report(tmp_path, "current", 120.0)
    paths = write_analysis_collection(
        current,
        archive_reports=[old],
        output_dir=tmp_path / "collection",
        generated_at_utc=datetime.now(timezone.utc),
    )
    server = create_analysis_server(paths["report"].parent, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/versions") as response:
            catalog = json.load(response)
        left, right = [entry["id"] for entry in catalog["entries"]]
        assert catalog["default_version_id"] == left
        query = "start=2026-02-03&end=2026-02-28"
        for identity, expected in [(left, 1.199 / 0.899 - 1), (right, 1.099 / 0.899 - 1)]:
            with urlopen(base + f"/api/analysis?{query}&version={identity}") as response:
                result = json.load(response)
            assert result["version_id"] == identity
            assert result["series"]["Alpha"]["metrics"]["total_return"] == pytest.approx(expected)
            with urlopen(
                base + f"/backtest_performance_report.html?version={identity}"
            ) as response:
                assert identity.encode() in gzip.decompress(
                    base64.b64decode(
                        re.search(rb'const PAYLOAD_GZIP_BASE64="([^"]+)"', response.read())[1]
                    )
                )
        route = f"/api/version-comparison?{query}&left={left}&right={right}"
        with urlopen(base + route) as response:
            comparison = json.load(response)
        assert comparison["requested_start"] == "2026-02-03"
        assert comparison["frequency"] == "daily"
        alpha = next(row for row in comparison["metrics"] if row["strategy"] == "Alpha")
        assert alpha["left"]["total_return"] > alpha["right"]["total_return"]
        assert comparison["holdings"]["changed_positions"] == 0
        with urlopen(
            base
            + f"/api/version-comparison?start=2026-02-01&end=2026-02-28&left={left}&right={right}&frequency=monthly"
        ) as response:
            monthly = json.load(response)
        assert monthly["frequency"] == "monthly"
        assert monthly["metrics"][0]["left"]["total_return"] == pytest.approx(0.199)
        for route in [
            f"/api/analysis?{query}&version=unknown",
            f"/api/analysis?{query}&version={left}&version={right}",
            f"/api/version-comparison?{query}&left={left}&right=unknown",
            f"/api/version-comparison?start=2026-01-01&end=2026-02-28&left={left}&right={right}",
            f"/api/version-comparison?{query}&left={left}&right={right}&source=recent",
            f"/api/version-comparison?{query}&left={left}&right={right}&frequency=monthly",
        ]:
            with pytest.raises(HTTPError) as error:
                urlopen(base + route)
            assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_old_version_without_frontier_policy_does_not_invent_one(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    del payload["strategy_frontiers"]
    dataset = prepare_analysis_dataset(payload)
    with pytest.raises(ValueError, match="politique de frontière"):
        query_analysis(dataset, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28), frontier=True))


def _payload_with_gap(tmp_path: Path, day: str = "2026-02-03") -> dict:
    payload = _payload(tmp_path)
    source = tmp_path / "snapshot" / "US_Finalprice.parquet"
    pl.read_parquet(source).filter(pl.col("date") != day).write_parquet(source)
    manifest_path = tmp_path / "snapshot" / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_sha256"][source.name] = sha256_path(source)
    manifest_path.write_text(json.dumps(manifest))
    payload["lineage"]["source_files"][0]["sha256"] = sha256_path(manifest_path)
    return payload


def test_offline_capture_uses_sealed_recent_and_estimated_endpoint_audit(tmp_path: Path) -> None:
    payload = _payload_with_gap(tmp_path, day="2026-02-27")
    recent = [
        {"date": "2026-02-27", "wealth": 1.0},
        {"date": "2026-03-02", "wealth": 1.03},
    ]
    payload["recent_valuation"] = {
        "windows": {"since_entry": {"series": dict.fromkeys(payload["strategy_order"], recent)}}
    }
    paths = write_daily_analysis_report(
        payload,
        output_dir=tmp_path / "captured",
        generated_at_utc=datetime.now(timezone.utc),
        valuation_policy="last_observed_mark_v1",
    )
    dataset = load_analysis_report(paths["report"].parent)
    captured = dataset.payload["analysis"]
    offline = captured["offline"]
    assert set(offline["ledgers"]) == {"history", "recent", "monthly_reference"}
    assert offline["ledgers"]["recent"]["series"]["Alpha"]["wealth"] == [1.0, 1.03]
    assert "month_factor" not in offline["ledgers"]["recent"]["series"]["Alpha"]
    assert offline["ledgers"]["history"]["series"]["Alpha"]["estimated_close"] == [
        False, False, False, True
    ]
    expected = query_analysis(dataset, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28)))
    assert len(expected["valuation_reconciliation"]) == 3
    assert offline["valuation_reconciliation"] == expected["valuation_reconciliation"]
    rebuilt = attach_offline_inputs(replace(dataset, payload=payload))
    assert rebuilt["analysis"]["price_gaps"] == captured["price_gaps"]
    assert rebuilt["analysis"]["offline"] == offline
    assert rebuilt["analysis"]["sources"] == dataset.sources
    assert "analysis" not in payload


def test_explicit_valuation_policy_is_captured_hashed_and_keeps_source_payload(
    tmp_path: Path,
) -> None:
    payload = _payload_with_gap(tmp_path)
    before = deepcopy(payload)
    paths = write_daily_analysis_report(
        payload,
        output_dir=tmp_path / "estimate",
        generated_at_utc=datetime.now(timezone.utc),
        valuation_policy="last_observed_mark_v1",
    )
    assert payload == before
    captured = read_performance_payload(paths["report"])
    for field in [
        "monthly",
        "holdings",
        "methodologies",
        "portfolio_composer",
        "strategy_frontiers",
    ]:
        assert captured[field] == payload[field]
    assert captured["contracts"]["daily_valuation"]["policy"] == "last_observed_mark_v1"
    restored = load_analysis_report(paths["report"].parent)
    view = query_analysis(restored, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28)))
    assert view["valuation_policy"] == "last_observed_mark_v1"
    assert view["series"]["Alpha"]["coverage"]["estimated_closes"] == 1
    assert view["series"]["Alpha"]["metrics"]["annualized_volatility"] is not None
    mark = view["price_gaps"][0]["marks"][0]
    assert mark == {"date": "2026-02-03", "mark_date": "2026-02-02", "mark_value": 90.0}
    manifest = json.loads(paths["analysis_manifest"].read_text())
    audit = paths["report"].parent / manifest["audit_artifacts"]["gaps"]["path"]
    audit.write_bytes(b"tampered audit")
    with pytest.raises(ValueError, match="SHA-256"):
        load_analysis_report(paths["report"].parent)


def test_collection_keeps_strict_and_estimated_economic_versions_distinct(tmp_path: Path) -> None:
    payload = _payload_with_gap(tmp_path)
    source = write_daily_analysis_report(
        payload, output_dir=tmp_path / "strict", generated_at_utc=datetime.now(timezone.utc)
    )["report"]
    paths = write_analysis_collection(
        source,
        archive_reports=[source],
        output_dir=tmp_path / "collection",
        generated_at_utc=datetime.now(timezone.utc),
        valuation_policy="last_observed_mark_v1",
    )
    collection = load_analysis_collection(paths["report"].parent)
    assert len(collection.datasets) == 2
    default = collection.datasets[collection.default_version_id]
    other = next(
        dataset
        for identity, dataset in collection.datasets.items()
        if identity != collection.default_version_id
    )
    estimated = query_analysis(default, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28)))
    strict = query_analysis(other, AnalysisQuery(date(2026, 2, 1), date(2026, 2, 28)))
    assert strict["series"]["Alpha"]["metrics"]["annualized_volatility"] is None
    assert estimated["series"]["Alpha"]["metrics"]["annualized_volatility"] is not None
    assert (
        estimated["series"]["Alpha"]["metrics"]["total_return"]
        == strict["series"]["Alpha"]["metrics"]["total_return"]
    )
