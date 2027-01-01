#!/usr/bin/env python
"""CLI script to build the Stage 3.3 basic distributions and CTR summary.

Usage:
    python scripts/eda/run_distributions.py
    python scripts/eda/run_distributions.py --check-row-counts
    python scripts/eda/run_distributions.py \
        --dataset-dir data/raw/synthetic --output-dir reports/eda
"""

import argparse
from pathlib import Path

from ctr_platform.eda.config import STATIC_DATASET_DIR, DatasetConfig, dev_dataset_config
from ctr_platform.eda.distributions import (
    DEFAULT_REPORT_DIR,
    build_distributions_report,
    save_distributions_report,
)
from ctr_platform.eda.loading import load_dataset_bundle


def main(argv: list[str] | None = None) -> int:
    """Build and save the distributions report.

    Return 0 when all sections are complete and labels are valid.
    """
    parser = argparse.ArgumentParser(
        description="Build basic distributions and CTR summary for Stage 3 EDA"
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

    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    config = (
        dev_dataset_config(dataset_dir)
        if args.check_row_counts
        else DatasetConfig(dataset_dir=dataset_dir)
    )

    bundle = load_dataset_bundle(config)
    report = build_distributions_report(bundle)
    path = save_distributions_report(report, args.output_dir)

    print(f"Distributions report saved: {path}")
    overall = report["overall_ctr"]
    if overall is not None:
        print(f"  impressions: {overall['n_impressions']:,}, clicks: {overall['n_clicks']:,}")
        if overall["ctr"] is not None:
            print(f"  CTR: {overall['ctr']:.5f}")
    if report["skipped_sections"]:
        print("Skipped sections: " + ", ".join(sorted(report["skipped_sections"])))
    print(f"Complete: {report['complete']}")
    print(f"Labels valid: {report['labels_valid']}")
    return 0 if report["complete"] and report["labels_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
