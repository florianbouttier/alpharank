#!/usr/bin/env python3
"""Replay monthly union weighting against sealed model and index portfolios."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alpharank.replay.experiments.selection_package import DEFAULT_MAX_WEIGHT, SelectionStudy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-receipt", type=Path, required=True)
    parser.add_argument("--portfolio-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-weight",
        type=float,
        default=DEFAULT_MAX_WEIGHT,
        help="Per-stock cap in the active sleeve, e.g. 0.12 for 12%% (default: %(default)s).",
    )
    parser.add_argument(
        "--diversify", action="store_true", help="Include the five REPLAY-023 risk controls."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    study = SelectionStudy(
        models_receipt=args.models_receipt,
        portfolio_dir=args.portfolio_dir,
        index_dir=args.index_dir,
        output_dir=args.output_dir,
    )
    report = study.run(max_weight=args.max_weight, diversify=args.diversify)
    logging.info("Selection report: %s", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
