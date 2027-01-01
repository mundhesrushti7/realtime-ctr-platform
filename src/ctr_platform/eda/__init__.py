"""Exploratory data analysis modules for the synthetic CTR dataset."""

from ctr_platform.eda.config import (
    ADS_FILE,
    DEFAULT_SEED,
    DEFAULT_TARGET_CTR,
    DEV_ROW_COUNTS,
    IMPRESSIONS_FILE,
    STATIC_DATASET_DIR,
    USERS_FILE,
    DatasetConfig,
    dev_dataset_config,
)
from ctr_platform.eda.loading import DatasetBundle, load_dataset_bundle
from ctr_platform.eda.quality import (
    DEFAULT_REPORT_DIR,
    REPORT_FILE_NAME,
    build_quality_report,
    save_quality_report,
    summarize_duplicates,
    summarize_labels,
    summarize_referential_integrity,
    summarize_table,
    summarize_timestamps,
)

__all__ = [
    "ADS_FILE",
    "DEFAULT_REPORT_DIR",
    "DEFAULT_SEED",
    "DEFAULT_TARGET_CTR",
    "DEV_ROW_COUNTS",
    "IMPRESSIONS_FILE",
    "REPORT_FILE_NAME",
    "STATIC_DATASET_DIR",
    "USERS_FILE",
    "DatasetBundle",
    "DatasetConfig",
    "build_quality_report",
    "dev_dataset_config",
    "load_dataset_bundle",
    "save_quality_report",
    "summarize_duplicates",
    "summarize_labels",
    "summarize_referential_integrity",
    "summarize_table",
    "summarize_timestamps",
]
