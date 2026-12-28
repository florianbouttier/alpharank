"""Assemble the public AlphaRank research portal from sealed local packages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpharank.reporting.strategy_analysis.portal import build_portfolio_portal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "signal", "review", "output"):
        parser.add_argument(f"--{name}-dir", type=Path, required=True)
    parser.add_argument(
        "--marks-dir", type=Path, help="Optional sealed valuation of the open month."
    )
    args = parser.parse_args()
    result = build_portfolio_portal(
        args.replay_dir, args.signal_dir, args.review_dir, args.output_dir, args.marks_dir
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
