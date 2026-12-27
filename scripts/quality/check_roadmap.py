#!/usr/bin/env python3
"""Check that each AlphaRank commit completes exactly one matching roadmap task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alpharank.quality.roadmap_commits import (
    validate_commit,
    validate_handoff,
    validate_range,
    validate_staged,
)

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--message-file", type=Path, help="Message for the current Git index")
    mode.add_argument("--commit", help="Existing commit to check")
    mode.add_argument("--range", nargs=2, metavar=("BASE", "TIP"), help="New commits in BASE..TIP")
    mode.add_argument("--handoff", nargs="+", metavar="TASK-ID", help="Verify actual publication")
    args = parser.parse_args()
    try:
        if args.message_file is not None:
            task = validate_staged(ROOT, args.message_file.read_text(encoding="utf-8"))
        elif args.range is not None:
            task = ", ".join(validate_range(ROOT, *args.range))
        elif args.handoff is not None:
            confirmed = validate_handoff(ROOT, args.handoff)
            task = ", ".join(f"{key} ({sha})" for key, sha in confirmed.items())
        else:
            task = validate_commit(ROOT, args.commit)
    except (OSError, ValueError) as exc:
        print(f"Contrôle Git refusé. {exc}", file=sys.stderr)
        return 1
    print(f"Contrôle Git validé pour {task}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
