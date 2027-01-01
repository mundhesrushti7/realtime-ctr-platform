#!/usr/bin/env python
"""CLI script to build the Stage 3.2 dataset structure and quality summary.

Usage:
    python scripts/eda/run_quality.py
    python scripts/eda/run_quality.py --check-row-counts
    python scripts/eda/run_quality.py --dataset-dir data/raw/synthetic --output-dir reports/eda
"""

import argparse
from pathlib import Path

from ctr_platform.eda.config import STATIC_DATASET_DIR, DatasetConfig, dev_dataset_config
from ctr_platform.eda.loading import load_dataset_bundle
from ctr_platform.eda.quality import (
    DEFAULT_REPORT_DIR,
    build_quality_report,
    save_quality_report,
)


def main(argv: list[str] | None = None) -> int:
    """Build and save the quality report. Return 0 when all checks pass."""
    parser = argparse.ArgumentParser(
        description="Build the dataset structure and quality summary for Stage 3 EDA"
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(STATIC_DATASET_DIR),
        help=f"Dataset directory (default: {STATIC_DATASET_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_REPORT_DIR),
        help=f"Report output directory (default: {DEFAULT_REPORT_DIR})",
    )
    parser.add_argument(
        "--check-row-counts",
        action="store_true",
        help="Check the expected 100K development row counts",
    )
    parser.add_argument(
        "--start-timestamp",
        type=int,
        default=None,
        help="Optional expected start timestamp (give with --end-timestamp)",
    )
    parser.add_argument(
        "--end-timestamp",
        type=int,
        default=None,
        help="Optional expected end timestamp (give with --start-timestamp)",
    )

    args = parser.parse_args(argv)

    if (args.start_timestamp is None) != (args.end_timestamp is None):
        parser.error("--start-timestamp and --end-timestamp must be given together")
    if args.start_timestamp is not None and args.start_timestamp >= args.end_timestamp:
        parser.error("--start-timestamp must be less than --end-timestamp")

    dataset_dir = Path(args.dataset_dir)
    config = (
        dev_dataset_config(dataset_dir)
        if args.check_row_counts
        else DatasetConfig(dataset_dir=dataset_dir)
    )

    bundle = load_dataset_bundle(config)
    report = build_quality_report(
        bundle,
        start_timestamp=args.start_timestamp,
        end_timestamp=args.end_timestamp,
    )
    path = save_quality_report(report, args.output_dir)

    print(f"Quality report saved: {path}")
    for name, table in report["tables"].items():
        print(f"  {name}: {table['n_rows']:,} rows, {len(table['columns'])} columns")
    failed = [name for name, passed in report["checks"].items() if not passed]
    print(f"Checks passed: {len(report['checks']) - len(failed)}/{len(report['checks'])}")
    print(f"All checks passed: {report['all_checks_passed']}")
    if failed:
        print("Failed checks: " + ", ".join(failed))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
