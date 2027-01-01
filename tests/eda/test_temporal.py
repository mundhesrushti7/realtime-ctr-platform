"""Tests for the Stage 3.4 timestamp quality infrastructure."""

import math
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from ctr_platform.eda.temporal import (
    MAX_TIMESTAMP,
    _classify_timestamps,
    summarize_timestamps,
)


def test_summarize_timestamps_valid_fixture():
    timestamps = pd.Series([1494028800, 1494028810, 1494028820], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 3
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 0
    assert result["n_valid"] == 3
    assert result["invalid_examples"] == []
    assert result["min"] == 1494028800
    assert result["max"] == 1494028820
    assert (
        result["min_utc"]
        == (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=1494028800)).isoformat()
    )
    assert (
        result["max_utc"]
        == (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=1494028820)).isoformat()
    )
    assert result["span_seconds"] == 20
    assert result["span_days"] == pytest.approx(20 / 86400)
    assert result["n_unique"] == 3
    assert result["timestamps_sorted"] is True


def test_summarize_timestamps_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 0
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 0
    assert result["n_valid"] == 0
    assert result["invalid_examples"] == []
    assert result["min"] is None
    assert result["max"] is None
    assert result["min_utc"] is None
    assert result["max_utc"] is None
    assert result["span_seconds"] is None
    assert result["span_days"] is None
    assert result["n_unique"] == 0
    assert result["timestamps_sorted"] is True


def test_summarize_timestamps_all_missing():
    timestamps = pd.Series([None, float("nan")], dtype="float64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 2
    assert result["n_missing"] == 2
    assert result["n_invalid"] == 0
    assert result["n_valid"] == 0
    assert result["min"] is None
    assert result["max"] is None


def test_summarize_timestamps_all_invalid():
    timestamps = pd.Series([-1, 1.5, "123", True, math.inf, MAX_TIMESTAMP + 1])

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 6
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 6
    assert result["n_valid"] == 0
    assert len(result["invalid_examples"]) == 5


def test_summarize_timestamps_mixed_values():
    timestamps = pd.Series(
        [1494028800, None, -5, 1494028810, 1.5, "1494028820", True, math.inf],
        dtype="object",
    )

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 8
    assert result["n_missing"] == 1
    assert result["n_invalid"] == 5
    assert result["n_valid"] == 2
    assert result["min"] == 1494028800
    assert result["max"] == 1494028810
    assert result["n_unique"] == 2


def test_summarize_timestamps_integer_valued_float_accepted():
    timestamps = pd.Series([1494028800.0, float("nan"), 1494028810.0])

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 3
    assert result["n_missing"] == 1
    assert result["n_invalid"] == 0
    assert result["n_valid"] == 2
    assert result["min"] == 1494028800
    assert result["max"] == 1494028810


def test_summarize_timestamps_duplicate_timestamps():
    timestamps = pd.Series([1494028800, 1494028800, 1494028810], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 3
    assert result["n_valid"] == 3
    assert result["n_unique"] == 2
    assert result["min"] == 1494028800
    assert result["max"] == 1494028810


def test_summarize_timestamps_unsorted():
    timestamps = pd.Series([1494028820, 1494028800, 1494028810], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 3
    assert result["n_valid"] == 3
    assert result["min"] == 1494028800
    assert result["max"] == 1494028820
    assert result["timestamps_sorted"] is False


def test_summarize_timestamps_utc_boundary_values():
    timestamps = pd.Series([0, MAX_TIMESTAMP], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 2
    assert result["n_valid"] == 2
    assert result["min"] == 0
    assert result["max"] == MAX_TIMESTAMP
    assert (
        result["min_utc"] == (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=0)).isoformat()
    )
    assert (
        result["max_utc"]
        == (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=MAX_TIMESTAMP)).isoformat()
    )


def test_summarize_timestamps_single_valid():
    timestamps = pd.Series([1494028800], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 1
    assert result["n_valid"] == 1
    assert result["span_seconds"] == 0
    assert result["span_days"] == 0.0


def test_summarize_timestamps_invalid_examples_capped_at_five():
    timestamps = pd.Series([-1, -2, -3, -4, -5, -6, -7], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["n_invalid"] == 7
    assert len(result["invalid_examples"]) == 5


def test_classify_timestamps_masks():
    timestamps = pd.Series([1494028800, None, -1, 1.5, "123", True, math.inf])

    valid_mask, missing_mask, invalid_mask = _classify_timestamps(timestamps)

    assert valid_mask.tolist() == [True, False, False, False, False, False, False]
    assert missing_mask.tolist() == [False, True, False, False, False, False, False]
    assert invalid_mask.tolist() == [False, False, True, True, True, True, True]


def test_summarize_timestamps_none_in_object_series():
    timestamps = pd.Series([1494028800, None, 1494028810], dtype="object")

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 3
    assert result["n_missing"] == 1
    assert result["n_valid"] == 2
    assert result["n_invalid"] == 0
