"""Tests for the Stage 2.0 chronological split contract."""

import pytest

from ctr_platform.features.splits import (
    DATA_END,
    DATA_START,
    SPLITS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    assign_split,
    assign_splits,
    get_split,
)


@pytest.mark.unit
def test_exact_split_boundaries():
    """Split boundaries match the approved UTC Unix-second values."""
    assert (TRAIN_SPLIT.name, TRAIN_SPLIT.start, TRAIN_SPLIT.end) == (
        "train",
        1494028800,
        1494460800,
    )
    assert (VALIDATION_SPLIT.name, VALIDATION_SPLIT.start, VALIDATION_SPLIT.end) == (
        "validation",
        1494460800,
        1494547200,
    )
    assert (TEST_SPLIT.name, TEST_SPLIT.start, TEST_SPLIT.end) == (
        "test",
        1494547200,
        1494720000,
    )
    assert DATA_START == 1494028800
    assert DATA_END == 1494720000


@pytest.mark.unit
def test_first_timestamp_included_and_final_excluded():
    """The full interval start is included and the end is excluded."""
    assert assign_split(DATA_START) == "train"
    assert assign_split(DATA_END - 1) == "test"
    with pytest.raises(ValueError, match="outside the supported interval"):
        assign_split(DATA_END)


@pytest.mark.unit
def test_split_edges_follow_half_open_rule():
    """Each split start is included and each end belongs to the next split."""
    assert assign_split(TRAIN_SPLIT.start) == "train"
    assert assign_split(TRAIN_SPLIT.end - 1) == "train"
    assert assign_split(TRAIN_SPLIT.end) == "validation"
    assert assign_split(VALIDATION_SPLIT.start) == "validation"
    assert assign_split(VALIDATION_SPLIT.end - 1) == "validation"
    assert assign_split(VALIDATION_SPLIT.end) == "test"
    assert assign_split(TEST_SPLIT.start) == "test"
    assert assign_split(TEST_SPLIT.end - 1) == "test"


@pytest.mark.unit
def test_splits_have_no_overlap_and_full_coverage():
    """Splits are contiguous, non-overlapping, and cover [DATA_START, DATA_END)."""
    assert SPLITS == (TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT)
    for left, right in zip(SPLITS, SPLITS[1:], strict=False):
        assert left.end == right.start
        assert left.start < left.end
    assert SPLITS[0].start == DATA_START
    assert SPLITS[-1].end == DATA_END

    for split in SPLITS:
        for timestamp in (split.start, split.start + 1, split.end - 1):
            matches = [s.name for s in SPLITS if s.start <= timestamp < s.end]
            assert matches == [split.name]


@pytest.mark.unit
def test_timestamps_outside_range_raise_clear_errors():
    """Before-range and at/after-end timestamps raise ValueError."""
    for timestamp in (DATA_START - 1, DATA_START - 86400, 0, DATA_END, DATA_END + 1):
        with pytest.raises(ValueError, match="outside the supported interval"):
            assign_split(timestamp)
    with pytest.raises(ValueError, match="must be non-negative"):
        assign_split(-1)


@pytest.mark.unit
def test_assign_splits_preserves_order_and_determinism():
    """Batch assignment keeps input order and rejects invalid rows with an index."""
    timestamps = [
        DATA_END - 1,
        DATA_START,
        VALIDATION_SPLIT.start,
        TEST_SPLIT.start,
        TRAIN_SPLIT.end - 1,
    ]
    assert assign_splits(timestamps) == ["test", "train", "validation", "test", "train"]
    assert assign_splits(timestamps) == assign_splits(timestamps)

    with pytest.raises(ValueError, match="invalid timestamp at row 2"):
        assign_splits([DATA_START, DATA_START, DATA_END])

    with pytest.raises(ValueError, match="invalid timestamp at row 1"):
        assign_splits([DATA_START, -1])

    with pytest.raises(TypeError, match="invalid timestamp at row 1"):
        assign_splits([DATA_START, 1494028800.0])

    with pytest.raises(TypeError, match="invalid timestamp at row 2"):
        assign_splits([DATA_START, DATA_START, True])


@pytest.mark.unit
def test_get_split_and_invalid_name():
    """Splits can be looked up by name; unknown names raise KeyError."""
    assert get_split("train") is TRAIN_SPLIT
    assert get_split("validation") is VALIDATION_SPLIT
    assert get_split("test") is TEST_SPLIT
    with pytest.raises(KeyError, match="Unknown split"):
        get_split("dev")


@pytest.mark.unit
def test_non_integer_timestamp_raises_type_error():
    """Non-integer timestamps are rejected rather than coerced."""
    with pytest.raises(TypeError, match="must be an integer Unix seconds value"):
        assign_split(1494028800.0)
    with pytest.raises(TypeError, match="must be an integer Unix seconds value"):
        assign_split(True)
