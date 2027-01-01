"""Configuration for Stage 3 exploratory data analysis.

This module holds dataset paths, file names, optional expected row counts,
and the frozen configuration object used by the EDA loader.
"""

from dataclasses import dataclass
from pathlib import Path

STATIC_DATASET_DIR = Path("data/raw/synthetic")

IMPRESSIONS_FILE = "raw_sample.csv"
USERS_FILE = "user_profile.csv"
ADS_FILE = "ad_feature.csv"

DATASET_FILES: tuple[str, ...] = (IMPRESSIONS_FILE, USERS_FILE, ADS_FILE)

DEFAULT_SEED = 42
DEFAULT_TARGET_CTR = 0.05

# Expected row counts for the existing 100K development dataset.
DEV_ROW_COUNTS: dict[str, int] = {
    IMPRESSIONS_FILE: 100_000,
    USERS_FILE: 10_000,
    ADS_FILE: 5_000,
}


@dataclass(frozen=True)
class DatasetConfig:
    """EDA dataset location and optional expected row counts.

    Attributes:
        dataset_dir: Directory that contains the three dataset CSV files.
        expected_row_counts: Optional file-name to row-count pairs. An empty
            tuple means the loader does not check row counts.
    """

    dataset_dir: Path = STATIC_DATASET_DIR
    expected_row_counts: tuple[tuple[str, int], ...] = ()


def dev_dataset_config(
    dataset_dir: Path | str = STATIC_DATASET_DIR,
) -> DatasetConfig:
    """Return the config for the 100K development dataset with row-count checks."""
    return DatasetConfig(
        dataset_dir=Path(dataset_dir),
        expected_row_counts=tuple(DEV_ROW_COUNTS.items()),
    )
