"""Temporal pattern helpers for Stage 3 EDA.

This module provides timestamp classification and timestamp quality summarization
for the loaded dataset. It does not analyze temporal patterns, activity
buckets, or split coverage. Those topics stay in later increments of Step 3.4.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

MAX_TIMESTAMP = 253402300799  # 9999-12-31 23:59:59 UTC


def _to_native(value: Any) -> Any:
    """Convert a NumPy scalar to a native Python value."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


def _classify_timestamps(
    timestamps: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Classify each timestamp as missing, invalid, or valid.

    Returns three boolean masks aligned with the input series.

    Missing: None or NaN.
    Invalid: negative, fractional, boolean, string (including numeric
    strings), infinite, or greater than ``MAX_TIMESTAMP``.
    Valid: finite integer-valued numeric timestamps within the supported
    range. Integer-valued floats are accepted to handle pandas NaN
    coercion.
    """
    missing_mask = timestamps.isna()

    valid_list: list[bool] = []
    for value in timestamps.tolist():
        if value is None or (isinstance(value, float) and math.isnan(value)):
            valid_list.append(False)
            continue
        if isinstance(value, bool):
            valid_list.append(False)
            continue
        if isinstance(value, str):
            valid_list.append(False)
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            valid_list.append(False)
            continue
        if not math.isfinite(numeric):
            valid_list.append(False)
            continue
        if numeric != int(numeric):
            valid_list.append(False)
            continue
        if numeric < 0 or numeric > MAX_TIMESTAMP:
            valid_list.append(False)
            continue
        valid_list.append(True)

    valid_mask = pd.Series(valid_list, index=timestamps.index, dtype=bool)
    # A missing value must never be marked valid.
    valid_mask = valid_mask & ~missing_mask
    invalid_mask = ~missing_mask & ~valid_mask
    return valid_mask, missing_mask, invalid_mask


def summarize_timestamps(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize timestamp range, quality, and basic integrity.

    Missing and invalid values are counted. Valid timestamps are used for
    range, span, and uniqueness statistics. UTC timestamps are used
    consistently.

    Returns:
        A JSON-serializable dict with native Python values only.
    """
    n_total = int(len(timestamps))
    valid_mask, missing_mask, invalid_mask = _classify_timestamps(timestamps)

    n_missing = int(missing_mask.sum())
    n_invalid = int(invalid_mask.sum())
    n_valid = int(valid_mask.sum())

    invalid_examples = [_to_native(value) for value in timestamps[invalid_mask].head(5).tolist()]

    valid_values = timestamps[valid_mask]
    valid_ints = [int(value) for value in valid_values.tolist()]

    if n_valid > 0:
        t_min = int(min(valid_ints))
        t_max = int(max(valid_ints))
        min_utc = (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=t_min)).isoformat()
        max_utc = (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=t_max)).isoformat()
        span_seconds = int(t_max - t_min)
        span_days = float((t_max - t_min) / 86400)
        n_unique = int(len(set(valid_ints)))
    else:
        t_min = None
        t_max = None
        min_utc = None
        max_utc = None
        span_seconds = None
        span_days = None
        n_unique = 0

    try:
        timestamps_sorted = bool(timestamps.is_monotonic_increasing)
    except (TypeError, ValueError):
        timestamps_sorted = False

    return {
        "n_total": n_total,
        "n_missing": n_missing,
        "n_invalid": n_invalid,
        "n_valid": n_valid,
        "invalid_examples": invalid_examples,
        "min": t_min,
        "max": t_max,
        "min_utc": min_utc,
        "max_utc": max_utc,
        "span_seconds": span_seconds,
        "span_days": span_days,
        "n_unique": n_unique,
        "timestamps_sorted": timestamps_sorted,
    }
