"""Tests for the Stage 3.4 timestamp quality infrastructure."""

import math
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from ctr_platform.eda.temporal import (
    MAX_HOURLY_BUCKETS,
    MAX_TIMESTAMP,
    _classify_timestamps,
    summarize_calendar_days,
    summarize_day_of_week,
    summarize_hour_of_day,
    summarize_hourly_series,
    summarize_inter_event_gaps,
    summarize_timestamps,
    summarize_weekend,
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


WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

SATURDAY_START = 1494028800


def test_summarize_hour_of_day_fixed_buckets_and_counts():
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 3599, SATURDAY_START + 3600],
        dtype="int64",
    )

    result = summarize_hour_of_day(timestamps)

    assert result["n_eligible"] == 3
    assert len(result["buckets"]) == 24
    assert [bucket["hour"] for bucket in result["buckets"]] == list(range(24))
    assert sum(bucket["count"] for bucket in result["buckets"]) == 3
    assert result["buckets"][0]["count"] == 2
    assert result["buckets"][1]["count"] == 1
    assert all(bucket["count"] == 0 for bucket in result["buckets"][2:])


def test_summarize_hour_of_day_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_hour_of_day(timestamps)

    assert result["n_eligible"] == 0
    assert len(result["buckets"]) == 24
    assert all(bucket["count"] == 0 for bucket in result["buckets"])


def test_summarize_hour_of_day_excludes_invalid_and_missing():
    timestamps = pd.Series(
        [SATURDAY_START, None, -1, 1.5, "123", True, math.inf, SATURDAY_START + MAX_TIMESTAMP],
        dtype="object",
    )

    result = summarize_hour_of_day(timestamps)

    assert result["n_eligible"] == 1
    assert sum(bucket["count"] for bucket in result["buckets"]) == 1
    assert result["buckets"][0]["count"] == 1


def test_summarize_calendar_days_zero_dates_and_fields():
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 2 * 86400 + 100],
        dtype="int64",
    )

    result = summarize_calendar_days(timestamps)

    assert result["n_eligible"] == 2
    assert result["start_date"] == "2017-05-06"
    assert result["end_date"] == "2017-05-08"
    assert len(result["buckets"]) == 3
    assert [bucket["day_index"] for bucket in result["buckets"]] == [0, 1, 2]
    assert [bucket["count"] for bucket in result["buckets"]] == [1, 0, 1]
    assert result["buckets"][0]["weekday"] == 5
    assert result["buckets"][0]["weekday_name"] == "Saturday"
    assert result["buckets"][0]["is_weekend"] is True
    assert result["buckets"][1]["weekday"] == 6
    assert result["buckets"][1]["is_weekend"] is True
    assert result["buckets"][2]["weekday"] == 0
    assert result["buckets"][2]["is_weekend"] is False


def test_summarize_calendar_days_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_calendar_days(timestamps)

    assert result["n_eligible"] == 0
    assert result["start_date"] is None
    assert result["end_date"] is None
    assert result["buckets"] == []


def test_summarize_calendar_days_midnight_boundary():
    timestamps = pd.Series([SATURDAY_START - 1], dtype="int64")

    result = summarize_calendar_days(timestamps)

    assert result["n_eligible"] == 1
    assert result["start_date"] == "2017-05-05"
    assert result["end_date"] == "2017-05-05"
    assert result["buckets"][0]["date"] == "2017-05-05"
    assert result["buckets"][0]["weekday"] == 4
    assert result["buckets"][0]["weekday_name"] == "Friday"
    assert result["buckets"][0]["is_weekend"] is False


def test_summarize_day_of_week_fixed_buckets():
    monday_start = SATURDAY_START + 2 * 86400
    timestamps = pd.Series(
        [SATURDAY_START, monday_start, monday_start + 1],
        dtype="int64",
    )

    result = summarize_day_of_week(timestamps)

    assert result["n_eligible"] == 3
    assert len(result["buckets"]) == 7
    assert [bucket["weekday"] for bucket in result["buckets"]] == list(range(7))
    assert sum(bucket["count"] for bucket in result["buckets"]) == 3
    assert result["buckets"][5]["count"] == 1
    assert result["buckets"][0]["count"] == 2
    assert result["buckets"][1]["count"] == 0


def test_summarize_day_of_week_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_day_of_week(timestamps)

    assert result["n_eligible"] == 0
    assert len(result["buckets"]) == 7
    assert all(bucket["count"] == 0 for bucket in result["buckets"])


def test_summarize_weekend_fixed_buckets():
    monday_start = SATURDAY_START + 2 * 86400
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 86400, monday_start],
        dtype="int64",
    )

    result = summarize_weekend(timestamps)

    assert result["n_eligible"] == 3
    assert result["weekday"] == 1
    assert result["weekend"] == 2
    assert len(result["buckets"]) == 2
    assert [bucket["bucket"] for bucket in result["buckets"]] == ["weekday", "weekend"]
    assert [bucket["count"] for bucket in result["buckets"]] == [1, 2]


def test_summarize_weekend_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_weekend(timestamps)

    assert result["n_eligible"] == 0
    assert result["weekday"] == 0
    assert result["weekend"] == 0
    assert [bucket["count"] for bucket in result["buckets"]] == [0, 0]


def test_summarize_hourly_series_contiguous_buckets():
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 7200],
        dtype="int64",
    )

    result = summarize_hourly_series(timestamps)

    assert result["n_eligible"] == 2
    assert result["skipped"] is False
    assert result["reason"] is None
    assert result["start_timestamp"] == SATURDAY_START
    assert result["end_timestamp"] == SATURDAY_START + 7200
    assert result["n_buckets"] == 3
    assert len(result["buckets"]) == 3
    assert [bucket["timestamp"] for bucket in result["buckets"]] == [
        SATURDAY_START,
        SATURDAY_START + 3600,
        SATURDAY_START + 7200,
    ]
    assert [bucket["count"] for bucket in result["buckets"]] == [1, 0, 1]
    assert sum(bucket["count"] for bucket in result["buckets"]) == 2


def test_summarize_hourly_series_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_hourly_series(timestamps)

    assert result["n_eligible"] == 0
    assert result["start_timestamp"] is None
    assert result["end_timestamp"] is None
    assert result["n_buckets"] == 0
    assert result["skipped"] is True
    assert result["reason"] == "No eligible timestamps to aggregate."
    assert result["buckets"] == []


def test_summarize_hourly_series_guard_does_not_allocate():
    timestamps = pd.Series([0, MAX_TIMESTAMP], dtype="int64")

    result = summarize_hourly_series(timestamps)

    assert result["n_eligible"] == 2
    assert result["skipped"] is True
    assert result["buckets"] == []
    assert "MAX_HOURLY_BUCKETS" in result["reason"]
    assert result["n_buckets"] > MAX_HOURLY_BUCKETS


def test_summarize_hourly_series_bucket_starts_not_raw_timestamps():
    timestamps = pd.Series([SATURDAY_START + 1800], dtype="int64")

    result = summarize_hourly_series(timestamps)

    assert result["start_timestamp"] == SATURDAY_START
    assert result["end_timestamp"] == SATURDAY_START
    assert result["buckets"][0]["timestamp"] == SATURDAY_START


def test_increment2_bucket_counts_reconcile():
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 100, SATURDAY_START + 86400, None, -5],
        dtype="object",
    )

    hour_result = summarize_hour_of_day(timestamps)
    calendar_result = summarize_calendar_days(timestamps)
    dow_result = summarize_day_of_week(timestamps)
    weekend_result = summarize_weekend(timestamps)
    hourly_result = summarize_hourly_series(timestamps)

    assert hour_result["n_eligible"] == 3
    assert sum(b["count"] for b in hour_result["buckets"]) == hour_result["n_eligible"]
    assert sum(b["count"] for b in calendar_result["buckets"]) == calendar_result["n_eligible"]
    assert sum(b["count"] for b in dow_result["buckets"]) == dow_result["n_eligible"]
    assert sum(b["count"] for b in weekend_result["buckets"]) == weekend_result["n_eligible"]
    assert sum(b["count"] for b in hourly_result["buckets"]) == hourly_result["n_eligible"]


def test_increment2_input_not_modified():
    original = pd.Series([SATURDAY_START, SATURDAY_START + 3600], dtype="int64")
    before = original.copy()

    summarize_hour_of_day(original)
    summarize_calendar_days(original)
    summarize_day_of_week(original)
    summarize_weekend(original)
    summarize_hourly_series(original)

    pd.testing.assert_series_equal(original, before)


def test_increment2_deterministic_results():
    timestamps = pd.Series(
        [SATURDAY_START, SATURDAY_START + 3600, SATURDAY_START + 7200],
        dtype="int64",
    )

    first_hour = summarize_hour_of_day(timestamps)
    second_hour = summarize_hour_of_day(timestamps)
    first_calendar = summarize_calendar_days(timestamps)
    second_calendar = summarize_calendar_days(timestamps)

    assert first_hour == second_hour
    assert first_calendar == second_calendar


def test_increment2_preserves_increment1_behavior():
    timestamps = pd.Series([1494028800, None, -1, 1.5, "123", True, math.inf])

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 7
    assert result["n_missing"] == 1
    assert result["n_invalid"] == 5
    assert result["n_valid"] == 1


def test_summarize_inter_event_gaps_known_values():
    timestamps = pd.Series([10, 10, 12, 15], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 4
    assert result["n_gaps"] == 3
    assert result["n_zero_gaps"] == 1
    assert result["zero_gap_share"] == pytest.approx(1 / 3)
    assert result["min_gap_seconds"] == 0
    assert result["median_gap_seconds"] == 2.0
    assert result["mean_gap_seconds"] == pytest.approx(5 / 3)
    assert result["p90_gap_seconds"] == pytest.approx(2.8)
    assert result["p95_gap_seconds"] == pytest.approx(2.9)
    assert result["max_gap_seconds"] == 3


def test_summarize_inter_event_gaps_unsorted_input():
    timestamps = pd.Series([15, 10, 12], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 3
    assert result["n_gaps"] == 2
    assert result["min_gap_seconds"] == 2
    assert result["max_gap_seconds"] == 3
    assert result["mean_gap_seconds"] == pytest.approx(2.5)


def test_summarize_inter_event_gaps_duplicate_timestamps():
    timestamps = pd.Series([10, 10, 10], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 3
    assert result["n_gaps"] == 2
    assert result["n_zero_gaps"] == 2
    assert result["zero_gap_share"] == 1.0
    assert result["min_gap_seconds"] == 0
    assert result["max_gap_seconds"] == 0
    assert result["median_gap_seconds"] == 0.0
    assert result["mean_gap_seconds"] == 0.0
    assert result["p90_gap_seconds"] == 0.0
    assert result["p95_gap_seconds"] == 0.0


def test_summarize_inter_event_gaps_zero_gaps():
    timestamps = pd.Series([10, 10, 20], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 3
    assert result["n_gaps"] == 2
    assert result["n_zero_gaps"] == 1
    assert result["zero_gap_share"] == 0.5
    assert result["min_gap_seconds"] == 0
    assert result["max_gap_seconds"] == 10


def test_summarize_inter_event_gaps_one_eligible_timestamp():
    timestamps = pd.Series([10], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 1
    assert result["n_gaps"] == 0
    assert result["n_zero_gaps"] == 0
    assert result["zero_gap_share"] is None
    assert result["min_gap_seconds"] is None
    assert result["median_gap_seconds"] is None
    assert result["mean_gap_seconds"] is None
    assert result["p90_gap_seconds"] is None
    assert result["p95_gap_seconds"] is None
    assert result["max_gap_seconds"] is None


def test_summarize_inter_event_gaps_empty_input():
    timestamps = pd.Series([], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 0
    assert result["n_gaps"] == 0
    assert result["n_zero_gaps"] == 0
    assert result["zero_gap_share"] is None
    assert result["min_gap_seconds"] is None
    assert result["max_gap_seconds"] is None


def test_summarize_inter_event_gaps_excludes_invalid_and_out_of_range():
    timestamps = pd.Series(
        [10, None, -1, 1.5, "123", True, math.inf, MAX_TIMESTAMP + 1, 20],
        dtype="object",
    )

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 2
    assert result["n_gaps"] == 1
    assert result["min_gap_seconds"] == 10
    assert result["max_gap_seconds"] == 10


def test_summarize_inter_event_gaps_input_not_modified():
    original = pd.Series([20, 10, 15], dtype="int64")
    before = original.copy()

    summarize_inter_event_gaps(original)

    pd.testing.assert_series_equal(original, before)


def test_summarize_inter_event_gaps_deterministic():
    timestamps = pd.Series([10, 20, 30, 35], dtype="int64")

    first = summarize_inter_event_gaps(timestamps)
    second = summarize_inter_event_gaps(timestamps)

    assert first == second


def test_summarize_inter_event_gaps_percentiles():
    timestamps = pd.Series([0, 10, 20, 30, 40], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_gaps"] == 4
    assert result["min_gap_seconds"] == 10
    assert result["median_gap_seconds"] == 10.0
    assert result["mean_gap_seconds"] == 10.0
    assert result["p90_gap_seconds"] == 10.0
    assert result["p95_gap_seconds"] == 10.0
    assert result["max_gap_seconds"] == 10


def test_summarize_inter_event_gaps_count_reconciliation():
    timestamps = pd.Series([1, 2, 2, 5], dtype="int64")

    result = summarize_inter_event_gaps(timestamps)

    assert result["n_eligible"] == 4
    assert result["n_gaps"] == result["n_eligible"] - 1
    assert result["n_zero_gaps"] <= result["n_gaps"]
    assert result["zero_gap_share"] == pytest.approx(result["n_zero_gaps"] / result["n_gaps"])


def test_summarize_inter_event_gaps_preserves_increment1_and_2_behavior():
    timestamps = pd.Series([1494028800, None, -1, 1.5, "123", True, math.inf])

    result = summarize_timestamps(timestamps)

    assert result["n_total"] == 7
    assert result["n_missing"] == 1
    assert result["n_invalid"] == 5
    assert result["n_valid"] == 1
