"""Tests for Stage 2.0 time utilities."""

import pytest

from ctr_platform.features.time_utils import (
    day_of_week_utc,
    hour_of_day_utc,
    hourly_bucket,
    hourly_window_bounds,
    in_half_open_interval,
    is_weekend_utc,
    realtime_window_bounds,
    validate_timestamp,
)

# May 6, 2017 00:00:00 UTC (a Saturday)
SATURDAY_START = 1494028800


@pytest.mark.unit
def test_hourly_bucket_floor_behavior():
    """B(t) = floor(t / 3600) * 3600."""
    assert hourly_bucket(0) == 0
    assert hourly_bucket(1) == 0
    assert hourly_bucket(3599) == 0
    assert hourly_bucket(3600) == 3600
    assert hourly_bucket(7199) == 3600
    assert hourly_bucket(SATURDAY_START) == SATURDAY_START
    assert hourly_bucket(SATURDAY_START + 3599) == SATURDAY_START
    assert hourly_bucket(SATURDAY_START + 3600) == SATURDAY_START + 3600


@pytest.mark.unit
def test_hourly_window_bounds_exact_intervals():
    """1-hour and 24-hour windows end at B(t) and use half-open bounds."""
    t = SATURDAY_START + 1200
    bucket = hourly_bucket(t) == SATURDAY_START
    assert bucket

    assert hourly_window_bounds(t, 3600) == (SATURDAY_START - 3600, SATURDAY_START)
    assert hourly_window_bounds(t, 86400) == (SATURDAY_START - 86400, SATURDAY_START)


@pytest.mark.unit
def test_hourly_window_boundary_semantics():
    """Event at B(t) is excluded; event at B(t)-1 is included."""
    t = SATURDAY_START + 3600 + 5
    start, end = hourly_window_bounds(t, 3600)
    assert end == SATURDAY_START + 3600
    assert in_half_open_interval(end, start, end) is False
    assert in_half_open_interval(end - 1, start, end) is True
    assert in_half_open_interval(end + 1, start, end) is False
    assert in_half_open_interval(start, start, end) is True
    assert in_half_open_interval(start - 1, start, end) is False


@pytest.mark.unit
def test_hourly_window_bounds_match_bucket_at_edge():
    """Timestamps at exact hour edges use that hour's bucket."""
    assert hourly_window_bounds(SATURDAY_START, 3600) == (
        SATURDAY_START - 3600,
        SATURDAY_START,
    )
    just_before = SATURDAY_START - 1
    assert hourly_window_bounds(just_before, 3600) == (
        SATURDAY_START - 7200,
        SATURDAY_START - 3600,
    )


@pytest.mark.unit
def test_hourly_window_rejects_invalid_width():
    """Only 1-hour and 24-hour hourly windows are accepted."""
    with pytest.raises(ValueError, match="window_seconds must be"):
        hourly_window_bounds(SATURDAY_START, 10)


@pytest.mark.unit
def test_realtime_window_bounds_exact_intervals():
    """Real-time windows are [t - W, t) for 10, 60, 300, 3600 seconds."""
    t = SATURDAY_START + 100
    assert realtime_window_bounds(t, 10) == (t - 10, t)
    assert realtime_window_bounds(t, 60) == (t - 60, t)
    assert realtime_window_bounds(t, 300) == (t - 300, t)
    assert realtime_window_bounds(t, 3600) == (t - 3600, t)


@pytest.mark.unit
def test_realtime_window_boundary_semantics():
    """t-W is included, t-W-1 and t are excluded."""
    t = SATURDAY_START + 100
    for width in (10, 60, 300, 3600):
        start, end = realtime_window_bounds(t, width)
        assert end == t
        assert in_half_open_interval(start, start, end) is True
        assert in_half_open_interval(start - 1, start, end) is False
        assert in_half_open_interval(t - 1, start, end) is True
        assert in_half_open_interval(t, start, end) is False
        assert in_half_open_interval(t + 1, start, end) is False


@pytest.mark.unit
def test_realtime_window_rejects_invalid_width():
    """Real-time windows reject widths outside the approved set."""
    for width in (0, 1, 30, 600, 7200):
        with pytest.raises(ValueError, match="window_seconds must be one of"):
            realtime_window_bounds(SATURDAY_START, width)


@pytest.mark.unit
def test_window_widths_reject_floats_and_booleans():
    """Window widths must be integers, even when a float equals a valid width."""
    for width in (3600.0, 86400.0, True, False):
        with pytest.raises(TypeError, match="window_seconds must be an integer"):
            hourly_window_bounds(SATURDAY_START, width)

    for width in (10.0, 60.0, 300.0, 3600.0, True, False):
        with pytest.raises(TypeError, match="window_seconds must be an integer"):
            realtime_window_bounds(SATURDAY_START, width)


@pytest.mark.unit
def test_invalid_timestamps_raise_clear_errors():
    """Negative timestamps raise ValueError; non-integers raise TypeError."""
    for bad in (-1, -3600):
        with pytest.raises(ValueError, match="must be non-negative"):
            validate_timestamp(bad)
        with pytest.raises(ValueError, match="must be non-negative"):
            hourly_bucket(bad)
        with pytest.raises(ValueError, match="must be non-negative"):
            realtime_window_bounds(bad, 10)

    for bad in (1.5, "1494028800", None, True, False):
        with pytest.raises(TypeError, match="must be an integer Unix seconds value"):
            validate_timestamp(bad)
        with pytest.raises(TypeError, match="must be an integer Unix seconds value"):
            hourly_bucket(bad)


@pytest.mark.unit
def test_utc_calendar_helpers():
    """Hour, weekday, and weekend use UTC without timezone ambiguity."""
    # 2017-05-06 00:00 UTC is Saturday.
    assert hour_of_day_utc(SATURDAY_START) == 0
    assert day_of_week_utc(SATURDAY_START) == 5
    assert is_weekend_utc(SATURDAY_START) == 1

    # One second before is Friday 23:59:59 UTC.
    assert hour_of_day_utc(SATURDAY_START - 1) == 23
    assert day_of_week_utc(SATURDAY_START - 1) == 4
    assert is_weekend_utc(SATURDAY_START - 1) == 0

    # 2017-05-06 09:00 UTC.
    assert hour_of_day_utc(SATURDAY_START + 9 * 3600) == 9

    # Unix epoch, 1970-01-01, is Thursday.
    assert day_of_week_utc(0) == 3
    assert hour_of_day_utc(0) == 0
    assert is_weekend_utc(0) == 0

    # Monday 2017-05-08 00:00 UTC.
    monday_start = SATURDAY_START + 2 * 86400
    assert day_of_week_utc(monday_start) == 0
    assert is_weekend_utc(monday_start) == 0
