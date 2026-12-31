"""Tests for the Stage 2.3 real-time exposure feature implementation."""

import numpy as np
import pandas as pd
import pytest

from ctr_platform.features.realtime import (
    REALTIME_FEATURE_COLUMNS,
    build_realtime_features,
)
from ctr_platform.features.schema import GROUP_C, feature_names, feature_spec

T0 = 1494028800  # Saturday 2017-05-06 00:00:00 UTC
T = T0 + 20000

RECENCY_COLUMNS = (
    "user_seconds_since_last_impression",
    "ad_seconds_since_last_impression",
)


def _users(*userids):
    return pd.DataFrame({"userid": list(userids)})


def _ads(pairs):
    return pd.DataFrame(pairs, columns=["adgroup_id", "cate_id"])


@pytest.mark.unit
def test_realtime_output_has_exactly_34_ordered_features():
    """Output has the exact 34 Group C names in schema order."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [T0]})
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result.columns) == 34
    assert list(result.columns) == list(feature_names(GROUP_C))
    assert list(result.columns) == list(REALTIME_FEATURE_COLUMNS)
    assert result.columns.is_unique


@pytest.mark.unit
def test_window_boundaries_are_half_open_and_exclude_current_timestamp():
    """Start boundaries are included, older events and timestamp t are excluded."""
    offsets = [-3601, -3600, -301, -300, -61, -60, -11, -10]
    impressions = pd.DataFrame(
        {
            "userid": [1] * 10,
            "adgroup_id": [10] * 10,
            "timestamp": [T + offset for offset in offsets] + [T, T],
        }
    )
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))

    expected_counts = {"10s": 1, "60s": 3, "300s": 5, "3600s": 7}
    widths = {"10s": 10, "60s": 60, "300s": 300, "3600s": 3600}
    for index in (8, 9):
        row = result.iloc[index]
        for suffix, count in expected_counts.items():
            assert row[f"user_imp_rt_{suffix}"] == count
            assert row[f"ad_imp_rt_{suffix}"] == count
            assert row[f"cate_imp_rt_{suffix}"] == count
            assert row[f"user_imp_rate_rt_{suffix}"] == pytest.approx(count / widths[suffix])
            assert row[f"ad_imp_rate_rt_{suffix}"] == pytest.approx(count / widths[suffix])
            assert row[f"cate_imp_rate_rt_{suffix}"] == pytest.approx(count / widths[suffix])
        assert row["user_seconds_since_last_impression"] == 10.0
        assert row["ad_seconds_since_last_impression"] == 10.0

    # Both rows share timestamp t, so they see the same prior state.
    pd.testing.assert_series_equal(result.iloc[8], result.iloc[9], check_names=False)


@pytest.mark.unit
def test_user_ad_and_category_counts_use_their_own_keys():
    """User, ad, and category counts match only their own entity key."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 2, 1],
            "adgroup_id": [10, 20, 10, 10, 10],
            "timestamp": [T - 50, T - 40, T - 30, T - 20, T],
        }
    )
    ads = _ads([(10, 100), (20, 200)])
    result = build_realtime_features(impressions, _users(1, 2), ads)
    query = result.iloc[4]

    assert query["user_imp_rt_60s"] == 2
    assert query["ad_imp_rt_60s"] == 3
    assert query["cate_imp_rt_60s"] == 3
    assert query["user_imp_rt_10s"] == 0
    assert query["ad_imp_rt_10s"] == 0
    assert query["cate_imp_rt_10s"] == 0
    assert query["ad_unique_users_rt_60s"] == 2
    assert query["user_unique_ads_rt_60s"] == 2


@pytest.mark.unit
def test_exposure_rates_equal_count_divided_by_window_seconds():
    """Every exposure rate is its matching count divided by window seconds."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1, 1, 1],
            "adgroup_id": [10, 10, 10, 10, 10],
            "timestamp": [T - 1000, T - 200, T - 30, T - 5, T],
        }
    )
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))
    row = result.iloc[4]

    expected = {"10s": (1, 10), "60s": (2, 60), "300s": (3, 300), "3600s": (4, 3600)}
    for suffix, (count, width) in expected.items():
        for entity in ("user", "ad", "cate"):
            assert row[f"{entity}_imp_rt_{suffix}"] == count
            assert row[f"{entity}_imp_rate_rt_{suffix}"] == pytest.approx(count / width)


@pytest.mark.unit
def test_ad_unique_users_count_distinct_users_and_ignore_repeats():
    """Repeated exposures by one user count once for ad unique users."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 3, 1],
            "adgroup_id": [10, 10, 10, 20, 10],
            "timestamp": [T - 50, T - 40, T - 30, T - 20, T],
        }
    )
    ads = _ads([(10, 100), (20, 200)])
    result = build_realtime_features(impressions, _users(1, 2, 3), ads)
    query = result.iloc[4]

    assert query["ad_imp_rt_60s"] == 3
    assert query["ad_unique_users_rt_60s"] == 2
    assert query["ad_unique_users_rt_300s"] == 2
    assert query["ad_unique_users_rt_3600s"] == 2
    assert query["ad_unique_users_rt_10s"] == 0


@pytest.mark.unit
def test_user_unique_ads_count_distinct_ads_and_ignore_repeats():
    """Repeated exposures to one ad count once for user unique ads."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1, 2, 1],
            "adgroup_id": [10, 10, 20, 20, 10],
            "timestamp": [T - 50, T - 40, T - 30, T - 20, T],
        }
    )
    ads = _ads([(10, 100), (20, 100)])
    result = build_realtime_features(impressions, _users(1, 2), ads)
    query = result.iloc[4]

    assert query["user_imp_rt_60s"] == 3
    assert query["user_unique_ads_rt_60s"] == 2
    assert query["user_unique_ads_rt_300s"] == 2
    assert query["user_unique_ads_rt_3600s"] == 2
    assert query["user_unique_ads_rt_10s"] == 0


@pytest.mark.unit
def test_recency_uses_all_prior_history_even_older_than_3600_seconds():
    """Recency is not limited to the 3600-second window and defaults to null."""
    t = T0 + 5000
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1],
            "adgroup_id": [10, 20, 10],
            "timestamp": [T0, t, t],
        },
        index=[0, 1, 2],
    )
    ads = _ads([(10, 100), (20, 200)])
    result = build_realtime_features(impressions, _users(1, 2), ads)

    old_history = result.loc[2]
    assert old_history["user_imp_rt_3600s"] == 0
    assert old_history["ad_imp_rt_3600s"] == 0
    assert old_history["cate_imp_rt_3600s"] == 0
    assert old_history["user_seconds_since_last_impression"] == 5000.0
    assert old_history["ad_seconds_since_last_impression"] == 5000.0

    no_history = result.loc[1]
    assert pd.isna(no_history["user_seconds_since_last_impression"])
    assert pd.isna(no_history["ad_seconds_since_last_impression"])


@pytest.mark.unit
def test_missing_user_and_ad_metadata_behavior():
    """Missing lookups keep impressions; missing or null categories share -1."""
    users = _users(1)
    ads = _ads([(10, 100), (20, None), (30, 300)])
    impressions = pd.DataFrame(
        {
            "userid": [999, 2, 1, 1, 999, 1],
            "adgroup_id": [999, 10, 20, 30, 999, 10],
            "timestamp": [T - 50, T - 40, T - 30, T - 20, T, T],
        },
        index=[0, 1, 2, 3, 10, 11],
    )
    result = build_realtime_features(impressions, users, ads)

    missing = result.loc[10]  # user 999 and ad 999 are absent from lookups
    assert missing["user_imp_rt_60s"] == 1
    assert missing["ad_imp_rt_60s"] == 1
    assert missing["cate_imp_rt_60s"] == 2  # missing ad and null cate both use -1
    assert missing["cate_imp_rt_10s"] == 0
    assert missing["ad_unique_users_rt_60s"] == 1
    assert missing["user_unique_ads_rt_60s"] == 1
    assert missing["user_seconds_since_last_impression"] == 50.0
    assert missing["ad_seconds_since_last_impression"] == 50.0

    known = result.loc[11]
    assert known["user_imp_rt_60s"] == 2
    assert known["ad_imp_rt_60s"] == 1
    assert known["cate_imp_rt_60s"] == 1
    assert known["ad_unique_users_rt_60s"] == 1
    assert known["user_unique_ads_rt_60s"] == 2
    assert known["user_seconds_since_last_impression"] == 20.0
    assert known["ad_seconds_since_last_impression"] == 40.0


@pytest.mark.unit
def test_null_impression_keys_get_defaults_and_do_not_join_history():
    """Null impression userid or adgroup_id never match or create history."""
    impressions = pd.DataFrame(
        {
            "userid": [np.nan, 1, np.nan, 1],
            "adgroup_id": [10, np.nan, 10, np.nan],
            "timestamp": [T - 50, T - 40, T, T],
        },
        index=[0, 1, 2, 3],
    )
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))

    null_user = result.loc[2]
    assert null_user["user_imp_rt_60s"] == 0
    assert pd.isna(null_user["user_seconds_since_last_impression"])
    assert null_user["ad_imp_rt_60s"] == 1
    assert null_user["ad_unique_users_rt_60s"] == 0
    assert null_user["ad_seconds_since_last_impression"] == 50.0
    assert null_user["cate_imp_rt_60s"] == 1

    null_ad = result.loc[3]
    assert null_ad["user_imp_rt_60s"] == 1
    assert null_ad["user_unique_ads_rt_60s"] == 0
    assert null_ad["user_seconds_since_last_impression"] == 40.0
    assert null_ad["ad_imp_rt_60s"] == 0
    assert pd.isna(null_ad["ad_seconds_since_last_impression"])
    assert null_ad["cate_imp_rt_60s"] == 1  # null ad uses category -1


@pytest.mark.unit
def test_duplicate_and_null_lookup_keys_are_rejected():
    """Both lookup tables reject null keys first, then duplicate keys."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [T0]})
    users = _users(1)
    ads = _ads([(10, 100)])

    users_duplicate = pd.concat([users, users.iloc[[0]]], ignore_index=True)
    ads_duplicate = pd.concat([ads, ads.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate userid values in user profile lookup"):
        build_realtime_features(impressions, users_duplicate, ads)
    with pytest.raises(ValueError, match="Duplicate adgroup_id values in ad metadata lookup"):
        build_realtime_features(impressions, users, ads_duplicate)

    users_null = pd.DataFrame({"userid": [np.nan]})
    ads_null = pd.DataFrame({"adgroup_id": [np.nan], "cate_id": [100]})
    with pytest.raises(ValueError, match="Null userid values in user profile lookup"):
        build_realtime_features(impressions, users_null, ads)
    with pytest.raises(ValueError, match="Null adgroup_id values in ad metadata lookup"):
        build_realtime_features(impressions, users, ads_null)


@pytest.mark.unit
def test_preserves_row_count_order_index_and_handles_unsorted_input():
    """Unsorted impressions keep their input index and row order in the output."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T + 30, T, T + 20],
        },
        index=[30, 10, 20],
    )
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result) == len(impressions) == 3
    assert result.index.equals(impressions.index)
    assert list(result.index) == [30, 10, 20]
    assert result.loc[10, "user_imp_rt_60s"] == 0
    assert pd.isna(result.loc[10, "user_seconds_since_last_impression"])
    assert result.loc[20, "user_imp_rt_60s"] == 1
    assert result.loc[20, "user_imp_rt_10s"] == 0
    assert result.loc[30, "user_imp_rt_10s"] == 1
    assert result.loc[30, "user_imp_rt_60s"] == 2
    assert result.loc[30, "ad_imp_rt_60s"] == 2
    assert result.loc[30, "cate_imp_rt_60s"] == 2
    assert result.loc[30, "user_seconds_since_last_impression"] == 10.0


@pytest.mark.unit
def test_output_is_deterministic():
    """Repeated calls with the same inputs give identical output."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1],
            "adgroup_id": [10, 10, 20],
            "timestamp": [T + 100, T + 200, T + 50],
        }
    )
    users = _users(1, 2)
    ads = _ads([(10, 100), (20, 100)])

    first = build_realtime_features(impressions, users, ads)
    second = build_realtime_features(impressions, users, ads)

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.unit
def test_inputs_are_not_mutated():
    """The impression, user, and ad input frames stay unchanged."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1],
            "adgroup_id": [10, 10, 20],
            "timestamp": [T + 100, T + 200, T + 50],
            "clk": [1, 0, 1],
        }
    )
    users = _users(1, 2)
    ads = _ads([(10, 100), (20, 100)])
    impressions_before = impressions.copy()
    users_before = users.copy()
    ads_before = ads.copy()

    build_realtime_features(impressions, users, ads)

    pd.testing.assert_frame_equal(impressions, impressions_before)
    pd.testing.assert_frame_equal(users, users_before)
    pd.testing.assert_frame_equal(ads, ads_before)


@pytest.mark.unit
def test_features_do_not_depend_on_click_labels():
    """Dropping or flipping click labels leaves real-time features unchanged."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1],
            "adgroup_id": [10, 10],
            "timestamp": [T + 100, T + 150],
            "clk": [1, 0],
            "nonclk": [0, 1],
        }
    )
    users = _users(1)
    ads = _ads([(10, 100)])
    without_labels = impressions.drop(columns=["clk", "nonclk"])
    flipped = impressions.copy()
    flipped["clk"] = 1 - flipped["clk"]
    flipped["nonclk"] = 1 - flipped["nonclk"]

    baseline = build_realtime_features(impressions, users, ads)
    no_labels = build_realtime_features(without_labels, users, ads)
    flipped_labels = build_realtime_features(flipped, users, ads)

    pd.testing.assert_frame_equal(baseline, no_labels)
    pd.testing.assert_frame_equal(baseline, flipped_labels)


@pytest.mark.unit
def test_future_event_mutation_does_not_change_earlier_rows():
    """Changing or adding later events never changes earlier rows' features."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T, T + 50, T + 100],
        },
        index=[0, 1, 2],
    )
    users = _users(1, 2)
    ads = _ads([(10, 100), (20, 200)])
    baseline = build_realtime_features(impressions, users, ads)

    mutated = impressions.copy()
    mutated.loc[2, "userid"] = 2
    mutated.loc[2, "adgroup_id"] = 20
    mutated.loc[2, "timestamp"] = T + 70
    mutated_result = build_realtime_features(mutated, users, ads)
    pd.testing.assert_frame_equal(baseline.loc[[1]], mutated_result.loc[[1]])

    future = pd.concat(
        [
            impressions,
            pd.DataFrame(
                {
                    "userid": [2],
                    "adgroup_id": [20],
                    "timestamp": [T + 500],
                },
                index=[3],
            ),
        ]
    )
    future_result = build_realtime_features(future, users, ads)
    pd.testing.assert_frame_equal(baseline, future_result.loc[baseline.index])


@pytest.mark.unit
def test_empty_input_returns_empty_schema_ordered_frame():
    """Empty impressions return zero rows with all 34 columns and schema dtypes."""
    impressions = pd.DataFrame(
        {
            "userid": pd.Series([], dtype="int64"),
            "adgroup_id": pd.Series([], dtype="int64"),
            "timestamp": pd.Series([], dtype="int64"),
        }
    )
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result) == 0
    assert list(result.columns) == list(REALTIME_FEATURE_COLUMNS)
    assert result.index.equals(impressions.index)
    for name in REALTIME_FEATURE_COLUMNS:
        assert str(result[name].dtype) == feature_spec(name).dtype


@pytest.mark.unit
def test_invalid_timestamps_are_rejected():
    """Invalid timestamps are rejected through the real-time feature interface."""
    users = _users(1)
    ads = _ads([(10, 100)])

    for bad_timestamp, error_type in (
        (-1, ValueError),
        (T0 + 0.5, TypeError),
        (True, TypeError),
        (None, TypeError),
        (str(T0), TypeError),
    ):
        impressions = pd.DataFrame(
            {"userid": [1], "adgroup_id": [10], "timestamp": [bad_timestamp]}
        )
        with pytest.raises(error_type, match="timestamp must be"):
            build_realtime_features(impressions, users, ads)


@pytest.mark.unit
def test_missing_required_columns_are_rejected():
    """Missing required columns raise clear ValueErrors for all three inputs."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [T0]})
    users = _users(1)
    ads = _ads([(10, 100)])

    with pytest.raises(ValueError, match="impressions is missing required columns"):
        build_realtime_features(impressions.drop(columns=["timestamp"]), users, ads)
    with pytest.raises(ValueError, match="impressions is missing required columns"):
        build_realtime_features(impressions.drop(columns=["userid"]), users, ads)
    with pytest.raises(ValueError, match="user profile lookup is missing required columns"):
        build_realtime_features(impressions, users.drop(columns=["userid"]), ads)
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_realtime_features(impressions, users, ads.drop(columns=["cate_id"]))
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_realtime_features(impressions, users, ads.drop(columns=["adgroup_id"]))


@pytest.mark.unit
def test_output_types_and_defaults_match_schema():
    """Output dtypes and no-history defaults match schema.py."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [T0]})
    result = build_realtime_features(impressions, _users(1), _ads([(10, 100)]))
    row = result.iloc[0]

    for name in REALTIME_FEATURE_COLUMNS:
        assert str(result[name].dtype) == feature_spec(name).dtype

    for name in REALTIME_FEATURE_COLUMNS:
        spec = feature_spec(name)
        if spec.default is None:
            assert spec.dtype == "float64"
            assert pd.isna(row[name])
        else:
            assert row[name] == spec.default
    assert not result.drop(columns=list(RECENCY_COLUMNS)).isna().any().any()
