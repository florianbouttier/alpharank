#!/usr/bin/env python3
"""Run the frozen Ridge, CNN and LSTM ranking study."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from alpharank.replay.experiments.sequence_research.study import (
    SequenceStudyConfig,
    run_sequence_research,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-dir", type=Path, required=True)
    parser.add_argument("--sector-release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    receipt = run_sequence_research(
        SequenceStudyConfig(
            args.common_dir,
            args.sector_release_dir,
            args.output_dir,
            Path(__file__).resolve().parents[3],
            tuple(sys.argv),
        )
    )
    logging.info("Sequence study status=%s, evidence=%s", receipt["status"], args.output_dir)
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
