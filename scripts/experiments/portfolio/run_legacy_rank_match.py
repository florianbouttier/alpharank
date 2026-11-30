#!/usr/bin/env python3
"""Run the research replay that replaces Legacy names by matched Boosting ranks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alpharank.replay.experiments.rank_match import run_rank_match

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-dir", type=Path, required=True)
    parser.add_argument("--sector-release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = run_rank_match(
        common_dir=args.common_dir,
        sector_release_dir=args.sector_release_dir,
        output_dir=args.output_dir,
    )
    LOGGER.info("Legacy rank-match %s. Artifacts saved to %s", result["status"], args.output_dir)


if __name__ == "__main__":
    main()
