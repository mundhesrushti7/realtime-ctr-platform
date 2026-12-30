"""Chronological UTC split contract for Level 2 feature engineering.

Splits use half-open Unix-second intervals. Assignment is deterministic.
No random splitting is used.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from ctr_platform.features.time_utils import validate_timestamp

DATA_START = 1494028800  # May 6, 2017 00:00:00 UTC
DATA_END = 1494720000  # May 14, 2017 00:00:00 UTC


@dataclass(frozen=True)
class SplitSpec:
    """One chronological split with half-open [start, end) bounds."""

    name: str
    start: int
    end: int


TRAIN_SPLIT = SplitSpec("train", 1494028800, 1494460800)  # May 6-10, 2017
VALIDATION_SPLIT = SplitSpec("validation", 1494460800, 1494547200)  # May 11, 2017
TEST_SPLIT = SplitSpec("test", 1494547200, 1494720000)  # May 12-13, 2017

SPLITS: tuple[SplitSpec, ...] = (TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT)
SPLIT_BY_NAME: dict[str, SplitSpec] = {split.name: split for split in SPLITS}


def get_split(name: str) -> SplitSpec:
    """Return a split by name."""
    try:
        return SPLIT_BY_NAME[name]
    except KeyError as exc:
        raise KeyError(f"Unknown split: {name}") from exc


def assign_split(timestamp: int) -> str:
    """Return the split name for a timestamp.

    The interval start is included and the interval end is excluded.

    Raises:
        TypeError: If timestamp is not an integer or is a bool.
        ValueError: If timestamp is negative or outside [DATA_START, DATA_END).
    """
    value = validate_timestamp(timestamp)
    for split in SPLITS:
        if split.start <= value < split.end:
            return split.name
    raise ValueError(
        f"timestamp {value} is outside the supported interval [{DATA_START}, {DATA_END})"
    )


def assign_splits(timestamps: Iterable[int]) -> list[str]:
    """Assign split names to timestamps in input order.

    Raises:
        TypeError: If any timestamp is not an integer or is a bool, with its row
            index in the message.
        ValueError: If any timestamp is negative or outside the supported interval,
            with its row index in the message.
    """
    assigned: list[str] = []
    for index, timestamp in enumerate(timestamps):
        try:
            assigned.append(assign_split(timestamp))
        except TypeError as exc:
            raise TypeError(f"invalid timestamp at row {index}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"invalid timestamp at row {index}: {exc}") from exc
    return assigned
