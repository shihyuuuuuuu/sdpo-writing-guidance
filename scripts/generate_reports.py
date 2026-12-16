#!/usr/bin/env python3
"""Generate per-run ``report.md`` (+ PNG chart) and master ``eval/SUMMARY.md`` & ``eval/summary.csv``.

Usage:
    # Rebuild reports for all runs under eval/ and update SUMMARY.md + summary.csv
    .venv/bin/python scripts/generate_reports.py

    # Rebuild report for a single run and refresh SUMMARY.md + summary.csv
    .venv/bin/python scripts/generate_reports.py --run eval/exp6-critique-exemplar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_sdpo.helpers.report import generate_master_summary, generate_run_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment reports and master summary.")
    parser.add_argument(
        "--eval_root",
        type=Path,
        default=REPO_ROOT / "eval",
        help="Root directory containing experiment run folders (default: eval/).",
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Optional single run directory to generate report.md for.",
    )
    args = parser.parse_args()

    if args.run is not None:
        report_path = generate_run_report(args.run)
        print(f"Generated: {report_path}")
        eval_root = args.run.resolve().parent
    else:
        eval_root = args.eval_root.resolve()
        count = 0
        for child in sorted(eval_root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name.startswith("_"):
                continue
            if generate_run_report(child) is not None:
                count += 1
        print(f"Generated {count} per-run report(s) under {eval_root}")

    summary_md, summary_csv = generate_master_summary(eval_root)
    print(f"Updated: {summary_md}")
    print(f"Updated: {summary_csv}")


if __name__ == "__main__":
    main()
