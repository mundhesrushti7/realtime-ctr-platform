"""Tests for the Stage 2.5 temporal exposure calculation."""

import math

import numpy as np
import pandas as pd
import pytest

from ctr_platform.data.temporal import (
    BETA_AD,
    BETA_CATE,
    BETA_USER,
    W_AD,
    W_CATE,
    W_USER,
    compute_temporal_delta,
)


def _ads() -> pd.DataFrame:
    """Small ad metadata lookup with two ads in each category."""
    return pd.DataFrame(
        {
            "adgroup_id": [1, 2, 3, 4],
            "cate_id": [10, 10, 20, 20],
            "campaign_id": [100, 100, 200, 200],
            "customer": [1000, 1000, 2000, 2000],
            "brand": [5000, 5000, 6000, 6000],
            "price": [50, 60, 70, 80],
        }
    )


def _impressions(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Build an impression table from (userid, timestamp, adgroup_id) rows."""
    return pd.DataFrame(
        {
            "userid": [row[0] for row in rows],
            "timestamp": [row[1] for row in rows],
            "adgroup_id": [row[2] for row in rows],
            "clk": [0] * len(rows),
            "nonclk": [1] * len(rows),
        }
    )


def test_finalized_constants_are_exact() -> None:
    assert W_USER == 300
    assert W_AD == 60
    assert W_CATE == 300
    assert BETA_USER == 0.25
    assert BETA_AD == 0.15
    assert BETA_CATE == 0.10


def test_exact_hand_calculated_delta() -> None:
    # Target at t=1000 sees:
    # - user 1 at 700 (t - 300, included) and 800 -> C_user = 2
    # - ad 1 at 940 (t - 60, included) and 950 -> C_ad = 2
    # - category 10 at 700, 800, 940, 950 -> C_cate = 4
    impressions = _impressions(
        [
            (1, 700, 1),
            (1, 800, 1),
            (2, 940, 1),
            (2, 950, 1),
            (1, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected = -0.25 * math.log1p(2) + 0.15 * math.log1p(2) - 0.10 * math.log1p(4)
    assert delta.dtype == np.float64
    assert delta.shape == (5,)
    assert delta[0] == pytest.approx(0.0)
    assert delta[4] == pytest.approx(expected)


def test_user_ad_and_category_counts_are_independent() -> None:
    # Target (u1, a1, cate 10) at t=1000 sees:
    # - C_user = 2: user 1 at 900 and 800 on a2 (cate 10)
    # - C_ad = 1: ad 1 at 950 by user 2 (cate 10)
    # - C_cate = 4: category 10 at 950, 980, 900, and 800
    impressions = _impressions(
        [
            (1, 800, 2),
            (1, 900, 2),
            (2, 950, 1),
            (3, 970, 3),
            (4, 980, 2),
            (5, 990, 3),
            (1, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected = -0.25 * math.log1p(2) + 0.15 * math.log1p(1) - 0.10 * math.log1p(4)
    assert delta[-1] == pytest.approx(expected)


@pytest.mark.parametrize("prior_timestamp", [700, 699])
def test_user_window_lower_boundary(prior_timestamp: int) -> None:
    # Different ad and category, same user. The user lower boundary is 700.
    impressions = _impressions(
        [
            (1, prior_timestamp, 3),
            (1, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected = -0.25 * math.log1p(1) if prior_timestamp == 700 else 0.0
    assert delta[-1] == pytest.approx(expected)


@pytest.mark.parametrize("prior_timestamp", [940, 939])
def test_ad_window_lower_boundary(prior_timestamp: int) -> None:
    impressions = _impressions(
        [
            (2, prior_timestamp, 1),
            (1, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    # The prior event counts for the ad only at 940. The category window is
    # wider, so both 940 and 939 count for category 10.
    expected = 0.15 * math.log1p(1) - 0.10 * math.log1p(1)
    if prior_timestamp == 939:
        expected = -0.10 * math.log1p(1)
    assert delta[-1] == pytest.approx(expected)


@pytest.mark.parametrize("prior_timestamp", [700, 699])
def test_category_window_lower_boundary(prior_timestamp: int) -> None:
    # Different ad and user, same category 20 as ad 3.
    impressions = _impressions(
        [
            (2, prior_timestamp, 3),
            (1, 1000, 3),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected = -0.10 * math.log1p(1) if prior_timestamp == 700 else 0.0
    assert delta[-1] == pytest.approx(expected)


def test_event_before_lower_boundary_is_excluded_for_each_window() -> None:
    impressions = _impressions(
        [
            (1, 699, 3),
            (2, 939, 1),
            (3, 699, 3),
            (1, 1000, 3),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    # At t=1000, user events at 699, ad event at 939, and category events at 699
    # are all strictly outside their windows.
    assert delta[-1] == pytest.approx(0.0)


def test_same_timestamp_isolation() -> None:
    impressions = _impressions(
        [
            (1, 900, 1),
            (1, 1000, 1),
            (1, 1000, 1),
            (2, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    # At t=1000, the t=900 event is in the user and category windows but outside
    # the 60-second ad window. The first row at t=1000 for user 1 sees only the
    # t=900 event. The second row at t=1000 must see the same counts, not the
    # first t=1000 row.
    expected = -0.25 * math.log1p(1) - 0.10 * math.log1p(1)
    assert delta[1] == pytest.approx(expected)
    assert delta[2] == pytest.approx(expected)

    # Row 3 is a different user, but category 10 still has only the t=900
    # event. Its own timestamp group does not add ad or category events.
    expected_other_user = -0.10 * math.log1p(1)
    assert delta[3] == pytest.approx(expected_other_user)


def test_future_events_do_not_change_earlier_delta() -> None:
    base_rows = [(1, 900, 1), (1, 1000, 1)]
    with_future = base_rows + [(1, 1001, 1), (1, 2000, 1)]

    base_delta = compute_temporal_delta(_impressions(base_rows), _ads())
    future_delta = compute_temporal_delta(_impressions(with_future), _ads())

    assert future_delta[:2] == pytest.approx(base_delta)


def test_input_order_is_preserved() -> None:
    impressions = _impressions(
        [
            (1, 1000, 1),
            (1, 700, 1),
            (2, 1000, 1),
            (1, 800, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected_row3 = -0.25 * math.log1p(1) - 0.10 * math.log1p(1)
    expected_row0 = -0.25 * math.log1p(2) - 0.10 * math.log1p(2)
    expected_row2 = -0.10 * math.log1p(2)
    assert delta == pytest.approx(np.array([expected_row0, 0.0, expected_row2, expected_row3]))


def test_empty_input_returns_empty_float64_array() -> None:
    impressions = pd.DataFrame(
        {
            "userid": pd.Series([], dtype="int64"),
            "timestamp": pd.Series([], dtype="int64"),
            "adgroup_id": pd.Series([], dtype="int64"),
        }
    )

    delta = compute_temporal_delta(impressions, _ads())

    assert delta.dtype == np.float64
    assert delta.shape == (0,)


def test_click_labels_do_not_affect_delta() -> None:
    rows = [(1, 700, 1), (1, 800, 1), (2, 950, 1), (1, 1000, 1)]
    without_labels = _impressions(rows).drop(columns=["clk", "nonclk"])

    with_one_set_of_labels = _impressions(rows)
    with_other_labels = _impressions(rows)
    with_other_labels["clk"] = [1, 0, 1, 1]
    with_other_labels["nonclk"] = [0, 1, 0, 0]

    expected = compute_temporal_delta(without_labels, _ads())
    assert compute_temporal_delta(with_one_set_of_labels, _ads()) == pytest.approx(expected)
    assert compute_temporal_delta(with_other_labels, _ads()) == pytest.approx(expected)


def test_ad_to_category_mapping_uses_cate_id() -> None:
    # Ads 1 and 2 are different ads in the same category 10. A prior event on
    # ad 2 must count toward ad 1's category count but not its ad count.
    impressions = _impressions(
        [
            (2, 950, 2),
            (1, 1000, 1),
        ]
    )

    delta = compute_temporal_delta(impressions, _ads())

    expected = -0.10 * math.log1p(1)
    assert delta[-1] == pytest.approx(expected)


def test_missing_impression_columns_raise_value_error() -> None:
    ads = _ads()
    for missing_column in ("userid", "adgroup_id", "timestamp"):
        impressions = _impressions([(1, 1000, 1)]).drop(columns=[missing_column])
        with pytest.raises(ValueError, match="impressions is missing required columns"):
            compute_temporal_delta(impressions, ads)


def test_missing_ad_columns_raise_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    for missing_column in ("adgroup_id", "cate_id"):
        ads = _ads().drop(columns=[missing_column])
        with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
            compute_temporal_delta(impressions, ads)


def test_duplicate_ad_keys_raise_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    ads = _ads()
    ads.loc[len(ads)] = ads.loc[0]

    with pytest.raises(ValueError, match="Duplicate adgroup_id values in ad metadata lookup"):
        compute_temporal_delta(impressions, ads)


def test_null_ad_keys_raise_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    ads = _ads()
    ads.loc[0, "adgroup_id"] = np.nan

    with pytest.raises(ValueError, match="Null adgroup_id values in ad metadata lookup"):
        compute_temporal_delta(impressions, ads)


def test_unknown_impression_adgroup_raises_value_error() -> None:
    impressions = _impressions([(1, 1000, 999)])

    with pytest.raises(ValueError, match="Unknown adgroup_id values in impressions"):
        compute_temporal_delta(impressions, _ads())


def test_null_cate_id_in_ads_raises_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    ads = _ads()
    ads.loc[0, "cate_id"] = np.nan

    with pytest.raises(ValueError, match="Null cate_id values in ad metadata lookup"):
        compute_temporal_delta(impressions, ads)


def test_null_impression_userid_raises_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    impressions.loc[0, "userid"] = np.nan

    with pytest.raises(ValueError, match="Null userid values in impressions"):
        compute_temporal_delta(impressions, _ads())


def test_null_impression_adgroup_id_raises_value_error() -> None:
    impressions = _impressions([(1, 1000, 1)])
    impressions.loc[0, "adgroup_id"] = np.nan

    with pytest.raises(ValueError, match="Null adgroup_id values in impressions"):
        compute_temporal_delta(impressions, _ads())


def test_invalid_timestamps_raise_consistent_errors() -> None:
    ads = _ads()

    negative = _impressions([(1, -1, 1)])
    with pytest.raises(ValueError, match="timestamp must be non-negative"):
        compute_temporal_delta(negative, ads)

    non_integer = _impressions([(1, 1, 1)])
    non_integer["timestamp"] = [1.5]
    with pytest.raises(TypeError, match="timestamp must be an integer"):
        compute_temporal_delta(non_integer, ads)
