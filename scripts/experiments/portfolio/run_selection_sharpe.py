#!/usr/bin/env python3
"""Replay monthly union weighting against sealed model and index portfolios."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alpharank.replay.experiments.selection_package import run_selection_study


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-receipt", type=Path, required=True)
    parser.add_argument("--portfolio-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = run_selection_study(**vars(args))
    logging.info("REPLAY-022 report: %s", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
