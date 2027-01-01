#!/usr/bin/env python
"""CLI script to generate synthetic CTR dataset.

Usage:
    python scripts/generate_synthetic_dataset.py --help
    python scripts/generate_synthetic_dataset.py --size dev
    python scripts/generate_synthetic_dataset.py --size full --seed 123
    python scripts/generate_synthetic_dataset.py --enable-temporal-effects
"""

import argparse
from pathlib import Path

from ctr_platform.data.synthetic_generator import generate_synthetic_dataset

STATIC_DEFAULT_OUTPUT = "data/raw/synthetic"
TEMPORAL_DEFAULT_OUTPUT = "data/raw/synthetic_temporal"


def main():
    """Main entry point for synthetic dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic CTR dataset for development and testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 100K development dataset (default)
  python scripts/generate_synthetic_dataset.py

  # Generate 1M full dataset
  python scripts/generate_synthetic_dataset.py --size full

  # Custom configuration
  python scripts/generate_synthetic_dataset.py --impressions 50000 --users 5000 --ads 2500

  # Different random seed
  python scripts/generate_synthetic_dataset.py --seed 123

  # Generate temporal-enabled dataset in the temporal default directory
  python scripts/generate_synthetic_dataset.py --enable-temporal-effects

  # Generate temporal-enabled dataset in an explicit directory
  python scripts/generate_synthetic_dataset.py --enable-temporal-effects --output data/raw/custom
        """,
    )

    parser.add_argument(
        "--size",
        choices=["dev", "full", "custom"],
        default="dev",
        help="Preset dataset size (dev=100K, full=1M, custom=use other flags)",
    )

    parser.add_argument(
        "--impressions",
        type=int,
        help="Number of impressions (overrides --size)",
    )

    parser.add_argument(
        "--users",
        type=int,
        help="Number of unique users (overrides --size)",
    )

    parser.add_argument(
        "--ads",
        type=int,
        help="Number of unique ads (overrides --size)",
    )

    parser.add_argument(
        "--ctr",
        type=float,
        default=0.05,
        help="Target CTR (default: 0.05)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--enable-temporal-effects",
        action="store_true",
        help="Enable temporal effects in click probabilities (default: disabled)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            f"Output directory (default: {STATIC_DEFAULT_OUTPUT}, or "
            f"{TEMPORAL_DEFAULT_OUTPUT} with --enable-temporal-effects)"
        ),
    )

    args = parser.parse_args()

    # Select output directory without letting the temporal default overwrite static data
    if args.output is None:
        output_dir = (
            TEMPORAL_DEFAULT_OUTPUT if args.enable_temporal_effects else STATIC_DEFAULT_OUTPUT
        )
    else:
        output_dir = args.output

    if (
        args.output is None
        and args.enable_temporal_effects
        and Path(output_dir).resolve() == Path(STATIC_DEFAULT_OUTPUT).resolve()
    ):
        parser.error("temporal default output directory must differ from static default")

    # Determine configuration
    if args.impressions is not None:
        # Custom configuration
        n_impressions = args.impressions
        n_users = args.users if args.users is not None else n_impressions // 10
        n_ads = args.ads if args.ads is not None else n_impressions // 20
    elif args.size == "dev":
        # Development: 100K impressions
        n_impressions = 100_000
        n_users = 10_000
        n_ads = 5_000
    elif args.size == "full":
        # Full: 1M impressions
        n_impressions = 1_000_000
        n_users = 50_000
        n_ads = 20_000
    else:
        parser.error("Must specify --size or --impressions")

    # Validate
    if n_impressions <= 0:
        parser.error(f"impressions must be positive, got {n_impressions}")
    if n_users <= 0 or n_users > n_impressions:
        parser.error(f"users must be in (0, {n_impressions}], got {n_users}")
    if n_ads <= 0 or n_ads > n_impressions:
        parser.error(f"ads must be in (0, {n_impressions}], got {n_ads}")
    if not 0.0 < args.ctr < 1.0:
        parser.error(f"ctr must be in (0, 1), got {args.ctr}")

    # Generate
    print("=" * 70)
    print("SYNTHETIC CTR DATASET GENERATOR")
    print("=" * 70)
    print("Configuration:")
    print(f"  Size preset: {args.size}")
    print(f"  Impressions: {n_impressions:,}")
    print(f"  Users: {n_users:,}")
    print(f"  Ads: {n_ads:,}")
    print(f"  Target CTR: {args.ctr:.1%}")
    print(f"  Random seed: {args.seed}")
    print(f"  Temporal effects: {'enabled' if args.enable_temporal_effects else 'disabled'}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    generate_synthetic_dataset(
        output_dir=output_dir,
        n_impressions=n_impressions,
        n_users=n_users,
        n_ads=n_ads,
        target_ctr=args.ctr,
        random_seed=args.seed,
        enable_temporal_effects=args.enable_temporal_effects,
    )

    print()
    print("=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
