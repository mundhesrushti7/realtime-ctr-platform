"""Time utilities for Level 2 feature engineering.

All timestamps are Unix seconds. All calendar-derived values use UTC.
All intervals are half-open: start is included, end is excluded.
"""

from datetime import UTC, datetime
from numbers import Integral

HOUR_SECONDS = 3600
DAY_SECONDS = 86400

HOURLY_WINDOWS: dict[str, int] = {
    "last_1h": HOUR_SECONDS,
    "last_24h": DAY_SECONDS,
}
REALTIME_WINDOWS: dict[str, int] = {
    "10s": 10,
    "60s": 60,
    "300s": 300,
    "3600s": 3600,
}


def validate_timestamp(timestamp: int) -> int:
    """Validate a Unix-seconds timestamp and return it as an int.

    Raises:
        TypeError: If timestamp is not an integer or is a bool.
        ValueError: If timestamp is negative.
    """
    if isinstance(timestamp, bool) or not isinstance(timestamp, Integral):
        raise TypeError(f"timestamp must be an integer Unix seconds value, got {timestamp!r}")
    value = int(timestamp)
    if value < 0:
        raise ValueError(f"timestamp must be non-negative, got {value}")
    return value


def hourly_bucket(timestamp: int) -> int:
    """Return B(t) = floor(t / 3600) * 3600 for a Unix-seconds timestamp."""
    value = validate_timestamp(timestamp)
    return (value // HOUR_SECONDS) * HOUR_SECONDS


def _validate_window_width(window_seconds: int, allowed: tuple[int, ...], label: str) -> int:
    """Validate that a window width is an allowed integer number of seconds."""
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, Integral):
        raise TypeError(f"window_seconds must be an integer, got {window_seconds!r}")
    value = int(window_seconds)
    if value not in allowed:
        raise ValueError(f"window_seconds must be {label}, got {window_seconds!r}")
    return value


def hourly_window_bounds(timestamp: int, window_seconds: int) -> tuple[int, int]:
    """Return half-open [B(t) - window, B(t)) bounds for an hourly window.

    Raises:
        TypeError: If window_seconds is not an integer or is a bool.
        ValueError: If window_seconds is not 3600 or 86400.
    """
    width = _validate_window_width(
        window_seconds,
        (HOUR_SECONDS, DAY_SECONDS),
        f"{HOUR_SECONDS} or {DAY_SECONDS}",
    )
    bucket = hourly_bucket(timestamp)
    return bucket - width, bucket


def realtime_window_bounds(timestamp: int, window_seconds: int) -> tuple[int, int]:
    """Return half-open [t - window, t) bounds for a real-time window.

    Raises:
        TypeError: If window_seconds is not an integer or is a bool.
        ValueError: If window_seconds is not one of 10, 60, 300, 3600.
    """
    allowed = tuple(REALTIME_WINDOWS.values())
    label = "one of (" + ", ".join(str(value) for value in allowed) + ")"
    width = _validate_window_width(window_seconds, allowed, label)
    value = validate_timestamp(timestamp)
    return value - width, value


def in_half_open_interval(value: int, start: int, end: int) -> bool:
    """Return True when start <= value < end."""
    return start <= value < end


def hour_of_day_utc(timestamp: int) -> int:
    """Return the UTC hour of day (0-23) for a timestamp."""
    value = validate_timestamp(timestamp)
    return (value % DAY_SECONDS) // HOUR_SECONDS


def day_of_week_utc(timestamp: int) -> int:
    """Return the UTC weekday (0 = Monday, 6 = Sunday) for a timestamp."""
    value = validate_timestamp(timestamp)
    return datetime.fromtimestamp(value, tz=UTC).weekday()


def is_weekend_utc(timestamp: int) -> int:
    """Return 1 when the UTC timestamp is Saturday or Sunday, else 0."""
    return int(day_of_week_utc(timestamp) >= 5)
