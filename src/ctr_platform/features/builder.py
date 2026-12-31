"""Unified Level 2 feature builder for Stage 2.4.

``build_all_features`` orchestrates the three existing feature builders:

1. Stage 2.1 static features (Group A, 19 columns)
2. Stage 2.2 hourly exposure features (Group B, 12 columns)
3. Stage 2.3 real-time exposure features (Group C, 34 columns)

It does not compute features itself. Each builder receives the original input
frames. Each builder output is checked against its output contract before the
three outputs are combined positionally into the 65-column schema order.
"""

import numpy as np
import pandas as pd

from ctr_platform.features.hourly import HOURLY_FEATURE_COLUMNS, build_hourly_features
from ctr_platform.features.realtime import (
    REALTIME_FEATURE_COLUMNS,
    build_realtime_features,
)
from ctr_platform.features.schema import (
    EXPECTED_GROUP_COUNTS,
    EXPECTED_TOTAL_FEATURES,
    feature_names,
    feature_spec,
)
from ctr_platform.features.static import STATIC_FEATURE_COLUMNS, build_static_features

ALL_FEATURE_COLUMNS: tuple[str, ...] = feature_names()


def _check_output_contract(
    result: object,
    expected_columns: tuple[str, ...],
    expected_index: pd.Index,
    label: str,
) -> None:
    """Raise ``RuntimeError`` when a builder output violates its contract."""
    if not isinstance(result, pd.DataFrame):
        raise RuntimeError(f"{label} did not return a pandas DataFrame.")

    if len(result) != len(expected_index):
        raise RuntimeError(
            f"{label} returned {len(result)} rows; expected {len(expected_index)} rows."
        )

    if not result.index.equals(expected_index):
        raise RuntimeError(f"{label} did not preserve the impression index.")

    if not result.columns.is_unique:
        raise RuntimeError(f"{label} returned duplicate column names.")

    if tuple(result.columns) != expected_columns:
        raise RuntimeError(
            f"{label} columns do not match the schema contract. "
            f"Expected {list(expected_columns)}, got {list(result.columns)}."
        )

    for name in expected_columns:
        expected_dtype = feature_spec(name).dtype
        actual_dtype = str(result[name].dtype)
        if actual_dtype != expected_dtype:
            raise RuntimeError(
                f"{label} column {name!r} has dtype {actual_dtype}; expected {expected_dtype}."
            )


def build_all_features(
    impressions: pd.DataFrame,
    users: pd.DataFrame,
    ads: pd.DataFrame,
) -> pd.DataFrame:
    """Build all 65 Level 2 features with one unified entry point.

    Args:
        impressions: Impression rows with ``userid``, ``adgroup_id``, and
            ``timestamp``. Other columns, such as click labels, are ignored.
        users: User profile lookup keyed by unique, non-null ``userid``.
        ads: Ad metadata lookup keyed by unique, non-null ``adgroup_id``.

    Returns:
        DataFrame with exactly the 65 schema-defined feature columns in
        ``feature_names()`` order, with schema-defined dtypes. Row count, row
        order, and index match ``impressions``.

    Raises:
        ValueError: Propagated from the existing builders for missing columns,
            null or duplicate lookup keys, or negative timestamps.
        TypeError: Propagated from the existing builders for non-integer
            timestamps.
        RuntimeError: If an existing builder violates its output contract.
    """
    static_features = build_static_features(impressions, users, ads)
    _check_output_contract(
        static_features,
        STATIC_FEATURE_COLUMNS,
        impressions.index,
        "Static feature builder",
    )

    hourly_features = build_hourly_features(impressions, users, ads)
    _check_output_contract(
        hourly_features,
        HOURLY_FEATURE_COLUMNS,
        impressions.index,
        "Hourly feature builder",
    )

    realtime_features = build_realtime_features(impressions, users, ads)
    _check_output_contract(
        realtime_features,
        REALTIME_FEATURE_COLUMNS,
        impressions.index,
        "Real-time feature builder",
    )

    # Combine positionally with column arrays. Do not use index alignment:
    # input indexes may be non-default, unsorted, or contain duplicate labels.
    arrays: dict[str, np.ndarray] = {}
    for part in (static_features, hourly_features, realtime_features):
        for name in part.columns:
            arrays[name] = part[name].to_numpy(copy=True)

    result = pd.DataFrame(arrays, index=impressions.index)

    _check_output_contract(
        result,
        ALL_FEATURE_COLUMNS,
        impressions.index,
        "Unified feature builder",
    )

    expected_group_total = sum(EXPECTED_GROUP_COUNTS.values())
    if len(ALL_FEATURE_COLUMNS) != EXPECTED_TOTAL_FEATURES or (
        expected_group_total != EXPECTED_TOTAL_FEATURES
    ):
        raise RuntimeError("Feature schema total does not match the expected 65 features.")

    return result
