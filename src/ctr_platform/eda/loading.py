"""Safe dataset loading for Stage 3 exploratory data analysis.

The loader wraps ``ctr_platform.data.validation.load_dataset`` and the existing
schema constants. It adds clear errors and optional row-count checks. It does
not write files and does not change source row order.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ctr_platform.data.validation import (
    SCHEMA_AD_FEATURE,
    SCHEMA_RAW_SAMPLE,
    SCHEMA_USER_PROFILE,
    load_dataset,
    validate_schema,
)
from ctr_platform.eda.config import (
    ADS_FILE,
    DATASET_FILES,
    IMPRESSIONS_FILE,
    USERS_FILE,
    DatasetConfig,
)

_TABLE_SCHEMAS: tuple[tuple[str, str, dict[str, str]], ...] = (
    (IMPRESSIONS_FILE, "impressions", SCHEMA_RAW_SAMPLE),
    (USERS_FILE, "users", SCHEMA_USER_PROFILE),
    (ADS_FILE, "ads", SCHEMA_AD_FEATURE),
)


@dataclass(frozen=True)
class DatasetBundle:
    """The three loaded dataset tables and their source directory.

    The dataclass is frozen, so its attributes cannot be reassigned. The
    pandas DataFrames are mutable objects. Callers must treat them as read-only
    and must not write changes back to the source files.
    """

    impressions: pd.DataFrame
    users: pd.DataFrame
    ads: pd.DataFrame
    source_dir: Path


def _check_schema(
    file_name: str, table_name: str, df: pd.DataFrame, schema: dict[str, str]
) -> None:
    """Raise ``ValueError`` with schema details when a table does not match."""
    if validate_schema(df, schema):
        return

    missing = [column for column in schema if column not in df.columns]
    extra = [column for column in df.columns if column not in schema]
    dtype_mismatches = [
        f"{column}: got {df[column].dtype}, expected {expected}"
        for column, expected in schema.items()
        if column in df.columns and str(df[column].dtype) != expected
    ]
    details = []
    if missing:
        details.append(f"missing columns {missing}")
    if extra:
        details.append(f"unexpected columns {extra}")
    if dtype_mismatches:
        details.append(f"dtype mismatches [{'; '.join(dtype_mismatches)}]")
    raise ValueError(
        f"{file_name} ({table_name}) does not match the dataset schema: " + ", ".join(details) + "."
    )


def load_dataset_bundle(config: DatasetConfig | None = None) -> DatasetBundle:
    """Load the three dataset CSV files and run basic schema checks.

    Args:
        config: Dataset configuration. When omitted, the loader reads the
            default static dataset directory and does not check row counts.

    Returns:
        ``DatasetBundle`` with impressions, users, ads, and the source
        directory. Row count and row order match the source CSV files.

    Raises:
        FileNotFoundError: If the dataset directory or a CSV file is missing.
        ValueError: If a file is empty, a table does not match its schema, an
            expected file name is unknown, or a row count does not match.
    """
    resolved_config = config if config is not None else DatasetConfig()
    dataset_dir = Path(resolved_config.dataset_dir)

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    for file_name in DATASET_FILES:
        if not (dataset_dir / file_name).is_file():
            raise FileNotFoundError(f"Dataset file not found in {dataset_dir}: {file_name}")

    expected_map = dict(resolved_config.expected_row_counts)
    unknown_files = [name for name in expected_map if name not in DATASET_FILES]
    if unknown_files:
        raise ValueError(
            f"Unknown file names in expected_row_counts: {unknown_files}. "
            f"Allowed names: {list(DATASET_FILES)}."
        )

    try:
        impressions, users, ads = load_dataset(dataset_dir)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"A dataset CSV file is empty in {dataset_dir}.") from exc

    tables = {
        IMPRESSIONS_FILE: impressions,
        USERS_FILE: users,
        ADS_FILE: ads,
    }

    for file_name, table_name, schema in _TABLE_SCHEMAS:
        _check_schema(file_name, table_name, tables[file_name], schema)

    mismatches = [
        f"{file_name}: expected {expected:,} rows, got {len(tables[file_name]):,}"
        for file_name, expected in expected_map.items()
        if len(tables[file_name]) != expected
    ]
    if mismatches:
        raise ValueError("Row count mismatch: " + "; ".join(mismatches) + ".")

    return DatasetBundle(
        impressions=impressions,
        users=users,
        ads=ads,
        source_dir=dataset_dir,
    )
