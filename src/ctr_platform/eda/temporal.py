"""Temporal pattern helpers for Stage 3 EDA.

This module provides timestamp classification, timestamp quality summarization,
and timestamp-based time-bucket summaries for the loaded dataset. It does not
analyze CTR, labels, inter-event gaps, split coverage, generator distributions,
report assembly, or CLI behavior.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from ctr_platform.features.time_utils import hour_of_day_utc

MAX_TIMESTAMP = 253402300799  # 9999-12-31 23:59:59 UTC
MAX_HOURLY_BUCKETS = 8784

WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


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


def _eligible_timestamps(timestamps: pd.Series) -> list[int]:
    """Return valid, in-range timestamps as native integers."""
    valid_mask, _missing_mask, _invalid_mask = _classify_timestamps(timestamps)
    return [int(value) for value in timestamps[valid_mask].tolist()]


def _utc_datetime(timestamp: int) -> datetime:
    """Return a UTC datetime without using platform timestamp conversion."""
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=timestamp)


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


def summarize_hour_of_day(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize impression counts by UTC hour of day.

    Only valid, in-range timestamps are included. All 24 hours are reported,
    including hours with zero impressions.
    """
    eligible = _eligible_timestamps(timestamps)
    counts = [0] * 24
    for timestamp in eligible:
        counts[hour_of_day_utc(timestamp)] += 1

    return {
        "n_eligible": len(eligible),
        "buckets": [{"hour": hour, "count": counts[hour]} for hour in range(24)],
    }


def summarize_calendar_days(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize impression counts by UTC calendar date.

    Only valid, in-range timestamps are included. One bucket is reported for
    every UTC date from the first eligible date through the last eligible
    date, including dates with zero impressions.
    """
    eligible = _eligible_timestamps(timestamps)
    if not eligible:
        return {
            "n_eligible": 0,
            "start_date": None,
            "end_date": None,
            "buckets": [],
        }

    first_timestamp = min(eligible)
    last_timestamp = max(eligible)
    first_date = _utc_datetime(first_timestamp).date()
    last_date = _utc_datetime(last_timestamp).date()

    date_counts: dict[datetime.date, int] = {}
    for timestamp in eligible:
        date = _utc_datetime(timestamp).date()
        date_counts[date] = date_counts.get(date, 0) + 1

    buckets: list[dict[str, Any]] = []
    day_index = 0
    current_date = first_date
    while current_date <= last_date:
        weekday = current_date.weekday()
        buckets.append(
            {
                "date": current_date.isoformat(),
                "day_index": day_index,
                "weekday": weekday,
                "weekday_name": WEEKDAY_NAMES[weekday],
                "is_weekend": bool(weekday >= 5),
                "count": date_counts.get(current_date, 0),
            }
        )
        current_date = current_date + timedelta(days=1)
        day_index += 1

    return {
        "n_eligible": len(eligible),
        "start_date": first_date.isoformat(),
        "end_date": last_date.isoformat(),
        "buckets": buckets,
    }


def summarize_day_of_week(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize impression counts by UTC day of week.

    Only valid, in-range timestamps are included. Monday is 0 and Sunday is 6.
    All seven days are reported, including days with zero impressions.
    """
    eligible = _eligible_timestamps(timestamps)
    counts = [0] * 7
    for timestamp in eligible:
        counts[_utc_datetime(timestamp).weekday()] += 1

    return {
        "n_eligible": len(eligible),
        "buckets": [{"weekday": weekday, "count": counts[weekday]} for weekday in range(7)],
    }


def summarize_weekend(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize impression counts by weekday and weekend.

    Only valid, in-range timestamps are included. Both buckets are reported,
    including a bucket with zero impressions.
    """
    eligible = _eligible_timestamps(timestamps)
    weekday_count = 0
    weekend_count = 0
    for timestamp in eligible:
        if _utc_datetime(timestamp).weekday() >= 5:
            weekend_count += 1
        else:
            weekday_count += 1

    return {
        "n_eligible": len(eligible),
        "weekday": weekday_count,
        "weekend": weekend_count,
        "buckets": [
            {"bucket": "weekday", "count": weekday_count},
            {"bucket": "weekend", "count": weekend_count},
        ],
    }


def summarize_hourly_series(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize impressions by contiguous UTC clock hours.

    Only valid, in-range timestamps are included. One bucket is reported for
    every UTC clock hour from the first eligible timestamp's hour through the
    last eligible timestamp's hour, including empty hours. The required bucket
    count is checked before any oversized result is allocated.
    """
    eligible = _eligible_timestamps(timestamps)
    if not eligible:
        return {
            "n_eligible": 0,
            "start_timestamp": None,
            "end_timestamp": None,
            "n_buckets": 0,
            "skipped": True,
            "reason": "No eligible timestamps to aggregate.",
            "buckets": [],
        }

    first_timestamp = min(eligible)
    last_timestamp = max(eligible)
    first_hour = (first_timestamp // 3600) * 3600
    last_hour = (last_timestamp // 3600) * 3600
    n_buckets = (last_hour - first_hour) // 3600 + 1

    if n_buckets > MAX_HOURLY_BUCKETS:
        return {
            "n_eligible": len(eligible),
            "start_timestamp": first_hour,
            "end_timestamp": last_hour,
            "n_buckets": n_buckets,
            "skipped": True,
            "reason": (
                f"Required hourly buckets ({n_buckets}) exceed "
                f"MAX_HOURLY_BUCKETS ({MAX_HOURLY_BUCKETS})."
            ),
            "buckets": [],
        }

    counts: dict[int, int] = {}
    for timestamp in eligible:
        hour = (timestamp // 3600) * 3600
        counts[hour] = counts.get(hour, 0) + 1

    buckets = [
        {"timestamp": hour, "count": counts.get(hour, 0)}
        for hour in range(first_hour, last_hour + 1, 3600)
    ]

    return {
        "n_eligible": len(eligible),
        "start_timestamp": first_hour,
        "end_timestamp": last_hour,
        "n_buckets": n_buckets,
        "skipped": False,
        "reason": None,
        "buckets": buckets,
    }


def summarize_inter_event_gaps(timestamps: pd.Series) -> dict[str, Any]:
    """Summarize gaps between consecutive eligible impression timestamps.

    Only valid, in-range timestamps are included. Eligible timestamps are
    sorted numerically before gap calculation. The input series is not
    modified.
    """
    eligible = sorted(_eligible_timestamps(timestamps))
    n_eligible = len(eligible)

    if n_eligible < 2:
        return {
            "n_eligible": n_eligible,
            "n_gaps": 0,
            "n_zero_gaps": 0,
            "zero_gap_share": None,
            "min_gap_seconds": None,
            "median_gap_seconds": None,
            "mean_gap_seconds": None,
            "p90_gap_seconds": None,
            "p95_gap_seconds": None,
            "max_gap_seconds": None,
        }

    gaps = [eligible[index + 1] - eligible[index] for index in range(n_eligible - 1)]
    gap_series = pd.Series(gaps, dtype="int64")

    n_gaps = len(gaps)
    n_zero_gaps = int(sum(1 for gap in gaps if gap == 0))

    return {
        "n_eligible": n_eligible,
        "n_gaps": n_gaps,
        "n_zero_gaps": n_zero_gaps,
        "zero_gap_share": float(n_zero_gaps / n_gaps),
        "min_gap_seconds": int(min(gaps)),
        "median_gap_seconds": float(gap_series.median()),
        "mean_gap_seconds": float(gap_series.mean()),
        "p90_gap_seconds": float(gap_series.quantile(0.90)),
        "p95_gap_seconds": float(gap_series.quantile(0.95)),
        "max_gap_seconds": int(max(gaps)),
    }
