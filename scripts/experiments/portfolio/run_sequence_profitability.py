#!/usr/bin/env python3
"""Materialize SEC annual profitability and research-universe coverage."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alpharank.replay.experiments.sequence_research.sec_profitability_package import (
    run_sequence_profitability,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decision-universe", type=Path)
    parser.add_argument(
        "--filing-availability-policy",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "configs/data_quality/filing_availability_policy_v1.json",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run_sequence_profitability(
        args.common_dir,
        args.filing_availability_policy,
        args.output_dir,
        decision_universe_path=args.decision_universe,
    )
    logging.info(
        "%s %s/%s %s",
        result["status"],
        result["available_rows"],
        result["decision_rows"],
        args.output_dir,
    )
    return 0 if result["available_rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
