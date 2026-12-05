#!/usr/bin/env python3
"""Revalue frozen price-only orders in the monthly cash and settlement scenario."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alpharank.replay.experiments.sequence_research.cash_replay import run_sequence_cash_replay
from alpharank.replay.experiments.sequence_research.study import SequenceStudyConfig
from alpharank.reporting.frozen_order_research import write_frozen_order_research_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-study", type=Path, required=True)
    parser.add_argument("--common-dir", type=Path, required=True)
    parser.add_argument("--sector-release-dir", type=Path, required=True)
    parser.add_argument("--settlement-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_sequence_cash_replay(
        SequenceStudyConfig(
            args.common_dir,
            args.sector_release_dir,
            args.output_dir,
            Path(__file__).resolve().parents[3],
            tuple(sys.argv),
        ),
        sealed_study=args.sealed_study,
        settlement_config=args.settlement_config,
    )
    write_frozen_order_research_report(
        monthly=result.monthly,
        holdings=result.holdings,
        snapshot_manifest=result.snapshot_manifest,
        evidence=result.evidence,
        output_dir=args.report_dir,
        source_files={
            "frozen_study_manifest": args.sealed_study / "manifest.json",
            "settlement_config": args.settlement_config,
            "unfilled_cash_orders": args.output_dir / "unfilled_cash_orders.parquet",
            "terminal_settlement_ledger": args.output_dir / "terminal_settlement_ledger.parquet",
        },
    )
    print(result.evidence)
    print(args.report_dir / "backtest_performance_report.html")


if __name__ == "__main__":
    main()
