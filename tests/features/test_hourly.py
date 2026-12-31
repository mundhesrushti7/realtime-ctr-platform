"""Tests for the Stage 2.2 hourly exposure feature implementation."""

import numpy as np
import pandas as pd
import pytest

from ctr_platform.features.hourly import HOURLY_FEATURE_COLUMNS, build_hourly_features
from ctr_platform.features.schema import GROUP_B, feature_names, feature_spec

H0 = 1494028800  # Saturday 2017-05-06 00:00:00 UTC
HOUR = 3600
DAY = 86400


def _users(*userids):
    return pd.DataFrame({"userid": list(userids)})


def _ads(pairs):
    return pd.DataFrame(pairs, columns=["adgroup_id", "cate_id"])


@pytest.mark.unit
def test_hourly_output_has_exactly_12_ordered_features():
    """Output has the exact 12 Group B names in schema order."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [H0]})
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result.columns) == 12
    assert list(result.columns) == list(feature_names(GROUP_B))
    assert list(result.columns) == list(HOURLY_FEATURE_COLUMNS)
    assert result.columns.is_unique


@pytest.mark.unit
def test_window_boundaries_are_half_open_and_exclude_current_hour():
    """1h and 24h include the start boundary and exclude the end boundary."""
    bucket = H0 + 10 * HOUR
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1, 1, 1, 1, 1],
            "adgroup_id": [10, 10, 10, 10, 10, 10, 10],
            "timestamp": [
                bucket - DAY - 1,  # too old for both windows
                bucket - DAY,  # included in 24h start
                bucket - HOUR - 1,  # included in 24h, excluded from 1h
                bucket - HOUR,  # included in both windows
                bucket - 1,
                bucket,  # current hour excluded
                bucket + 100,  # query row
            ],
        },
        index=[0, 1, 2, 3, 5, 6, 99],
    )

    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))
    query = result.loc[99]

    assert query["user_imp_hourly_1h"] == 2
    assert query["user_imp_hourly_24h"] == 4
    assert query["ad_imp_hourly_1h"] == 2
    assert query["ad_imp_hourly_24h"] == 4
    assert query["cate_imp_hourly_1h"] == 2
    assert query["cate_imp_hourly_24h"] == 4
    assert query["ad_unique_users_hourly_1h"] == 1
    assert query["ad_unique_users_hourly_24h"] == 1
    assert query["user_unique_ads_hourly_1h"] == 1
    assert query["user_unique_ads_hourly_24h"] == 1
    assert query["user_seconds_since_last_hourly"] == 1.0
    assert query["ad_seconds_since_last_hourly"] == 1.0


@pytest.mark.unit
def test_current_hour_and_same_timestamp_rows_never_count_each_other():
    """Rows in one hour share history from before B(t), not from their bucket."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 1, 1],
            "adgroup_id": [10, 10, 20, 10, 10],
            "timestamp": [
                H0 + 100,
                H0 + 100,
                H0 + 200,
                H0 + HOUR,
                H0 + HOUR,
            ],
        },
        index=[10, 11, 12, 13, 14],
    )
    ads = _ads([(10, 100), (20, 100)])
    result = build_hourly_features(impressions, _users(1, 2), ads)

    for index in (10, 11, 12):
        row = result.loc[index]
        assert row["user_imp_hourly_1h"] == 0
        assert row["ad_imp_hourly_1h"] == 0
        assert row["cate_imp_hourly_1h"] == 0
        assert pd.isna(row["user_seconds_since_last_hourly"])
        assert pd.isna(row["ad_seconds_since_last_hourly"])

    for index in (13, 14):
        row = result.loc[index]
        assert row["user_imp_hourly_1h"] == 2
        assert row["ad_imp_hourly_1h"] == 2
        assert row["cate_imp_hourly_1h"] == 3
        assert row["ad_unique_users_hourly_1h"] == 1
        assert row["user_unique_ads_hourly_1h"] == 1
        assert row["user_seconds_since_last_hourly"] == 3500.0
        assert row["ad_seconds_since_last_hourly"] == 3500.0


@pytest.mark.unit
def test_hourly_buckets_work_across_midnight_and_day_boundaries():
    """Midnight is an ordinary hour boundary, not a reset in the wrong place."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [H0 - 5401, H0 - 1800, H0 + 600],
        }
    )
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))
    query = result.iloc[2]

    assert query["user_imp_hourly_1h"] == 1
    assert query["user_imp_hourly_24h"] == 2
    assert query["ad_imp_hourly_1h"] == 1
    assert query["ad_imp_hourly_24h"] == 2
    assert query["cate_imp_hourly_1h"] == 1
    assert query["cate_imp_hourly_24h"] == 2
    assert query["user_seconds_since_last_hourly"] == 1800.0
    assert query["ad_seconds_since_last_hourly"] == 1800.0


@pytest.mark.unit
def test_user_ad_category_counts_and_unique_counts():
    """Counts and distinct-entity counts use only the two prior buckets."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1, 1, 1, 2],
            "adgroup_id": [10, 10, 20, 10, 10, 20],
            "timestamp": [
                H0 + 100,
                H0 + 200,
                H0 + 300,
                H0 + HOUR + 500,
                H0 + 2 * HOUR + 10,
                H0 + 2 * HOUR + 20,
            ],
        },
        index=[0, 1, 2, 3, 100, 101],
    )
    ads = _ads([(10, 100), (20, 100)])
    result = build_hourly_features(impressions, _users(1, 2), ads)

    q1 = result.loc[100]  # user 1, ad 10 at bucket H0 + 2h
    assert q1["user_imp_hourly_1h"] == 1
    assert q1["user_imp_hourly_24h"] == 3
    assert q1["ad_imp_hourly_1h"] == 1
    assert q1["ad_imp_hourly_24h"] == 3
    assert q1["cate_imp_hourly_1h"] == 1
    assert q1["cate_imp_hourly_24h"] == 4
    assert q1["ad_unique_users_hourly_1h"] == 1
    assert q1["ad_unique_users_hourly_24h"] == 2
    assert q1["user_unique_ads_hourly_1h"] == 1
    assert q1["user_unique_ads_hourly_24h"] == 2
    assert q1["user_seconds_since_last_hourly"] == 3100.0
    assert q1["ad_seconds_since_last_hourly"] == 3100.0

    q2 = result.loc[101]  # user 2, ad 20 at the same bucket
    assert q2["user_imp_hourly_1h"] == 0
    assert q2["user_imp_hourly_24h"] == 1
    assert q2["ad_imp_hourly_1h"] == 0
    assert q2["ad_imp_hourly_24h"] == 1
    assert q2["cate_imp_hourly_1h"] == 1
    assert q2["cate_imp_hourly_24h"] == 4
    assert q2["ad_unique_users_hourly_1h"] == 0
    assert q2["ad_unique_users_hourly_24h"] == 1
    assert q2["user_unique_ads_hourly_1h"] == 0
    assert q2["user_unique_ads_hourly_24h"] == 1
    assert q2["user_seconds_since_last_hourly"] == 7000.0
    assert q2["ad_seconds_since_last_hourly"] == 6900.0


@pytest.mark.unit
def test_recency_uses_all_prior_events_and_no_history_is_null():
    """Recency is relative to B(t), is not window-limited, and defaults to null."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2],
            "adgroup_id": [10, 10, 20],
            "timestamp": [H0 + 100, H0 + 25 * HOUR + 10, H0 + 25 * HOUR + 20],
        }
    )
    ads = _ads([(10, 100), (20, 200)])
    result = build_hourly_features(impressions, _users(1, 2), ads)

    first = result.iloc[0]
    assert first["user_imp_hourly_1h"] == 0
    assert first["user_imp_hourly_24h"] == 0
    assert pd.isna(first["user_seconds_since_last_hourly"])
    assert pd.isna(first["ad_seconds_since_last_hourly"])

    query = result.iloc[1]
    assert query["user_imp_hourly_1h"] == 0
    assert query["user_imp_hourly_24h"] == 0
    assert query["ad_imp_hourly_1h"] == 0
    assert query["ad_imp_hourly_24h"] == 0
    assert query["cate_imp_hourly_1h"] == 0
    assert query["cate_imp_hourly_24h"] == 0
    assert query["user_seconds_since_last_hourly"] == 89900.0
    assert query["ad_seconds_since_last_hourly"] == 89900.0

    no_history = result.iloc[2]
    assert no_history["user_imp_hourly_1h"] == 0
    assert no_history["user_imp_hourly_24h"] == 0
    assert pd.isna(no_history["user_seconds_since_last_hourly"])
    assert pd.isna(no_history["ad_seconds_since_last_hourly"])


@pytest.mark.unit
def test_missing_user_and_ad_metadata_behavior():
    """Missing users do not drop impressions; missing cate metadata uses -1."""
    users = _users(1)
    ads = _ads([(10, 100), (20, None), (30, 300)])
    impressions = pd.DataFrame(
        {
            "userid": [999, 1, 1, 2, 999, 1],
            "adgroup_id": [999, 10, 30, 20, 999, 10],
            "timestamp": [
                H0 + 100,
                H0 + 200,
                H0 + 300,
                H0 + 400,
                H0 + HOUR + 10,
                H0 + HOUR + 20,
            ],
        },
        index=[0, 1, 2, 3, 10, 11],
    )
    result = build_hourly_features(impressions, users, ads)

    missing = result.loc[10]  # user 999 and ad 999 are absent from lookups
    assert missing["user_imp_hourly_1h"] == 1
    assert missing["user_imp_hourly_24h"] == 1
    assert missing["ad_imp_hourly_1h"] == 1
    assert missing["ad_imp_hourly_24h"] == 1
    assert missing["cate_imp_hourly_1h"] == 2  # missing ad and null cate both use -1
    assert missing["cate_imp_hourly_24h"] == 2
    assert missing["ad_unique_users_hourly_1h"] == 1
    assert missing["user_unique_ads_hourly_1h"] == 1
    assert missing["user_seconds_since_last_hourly"] == 3500.0
    assert missing["ad_seconds_since_last_hourly"] == 3500.0

    known = result.loc[11]
    assert known["user_imp_hourly_1h"] == 2
    assert known["user_imp_hourly_24h"] == 2
    assert known["ad_imp_hourly_1h"] == 1
    assert known["ad_imp_hourly_24h"] == 1
    assert known["cate_imp_hourly_1h"] == 1
    assert known["cate_imp_hourly_24h"] == 1
    assert known["ad_unique_users_hourly_1h"] == 1
    assert known["user_unique_ads_hourly_1h"] == 2
    assert known["user_unique_ads_hourly_24h"] == 2
    assert known["user_seconds_since_last_hourly"] == 3300.0
    assert known["ad_seconds_since_last_hourly"] == 3400.0


@pytest.mark.unit
def test_null_impression_keys_get_defaults_and_do_not_join_history():
    """Null impression userid or adgroup_id never match or create history."""
    impressions = pd.DataFrame(
        {
            "userid": [1, np.nan, np.nan, 1, 1],
            "adgroup_id": [10, 10, 10, np.nan, 10],
            "timestamp": [
                H0 + 100,
                H0 + 200,
                H0 + HOUR + 10,
                H0 + HOUR + 20,
                H0 + HOUR + 30,
            ],
        }
    )
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))

    null_user = result.iloc[2]
    assert null_user["user_imp_hourly_1h"] == 0
    assert null_user["user_imp_hourly_24h"] == 0
    assert pd.isna(null_user["user_seconds_since_last_hourly"])
    assert null_user["ad_imp_hourly_1h"] == 2
    assert null_user["ad_unique_users_hourly_1h"] == 1
    assert null_user["ad_seconds_since_last_hourly"] == 3400.0
    assert null_user["cate_imp_hourly_1h"] == 2

    null_ad = result.iloc[3]
    assert null_ad["user_imp_hourly_1h"] == 1
    assert null_ad["user_unique_ads_hourly_1h"] == 1
    assert null_ad["user_seconds_since_last_hourly"] == 3500.0
    assert null_ad["ad_imp_hourly_1h"] == 0
    assert null_ad["ad_imp_hourly_24h"] == 0
    assert pd.isna(null_ad["ad_seconds_since_last_hourly"])
    assert null_ad["cate_imp_hourly_1h"] == 0

    normal = result.iloc[4]
    assert normal["user_imp_hourly_1h"] == 1
    assert normal["user_unique_ads_hourly_1h"] == 1
    assert normal["ad_imp_hourly_1h"] == 2
    assert normal["ad_unique_users_hourly_1h"] == 1
    assert normal["ad_seconds_since_last_hourly"] == 3400.0
    assert normal["cate_imp_hourly_1h"] == 2


@pytest.mark.unit
def test_duplicate_and_null_lookup_keys_are_rejected():
    """Both lookup tables reject null keys first, then duplicate keys."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [H0]})
    users = _users(1)
    ads = _ads([(10, 100)])

    users_duplicate = pd.concat([users, users.iloc[[0]]], ignore_index=True)
    ads_duplicate = pd.concat([ads, ads.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate userid values in user profile lookup"):
        build_hourly_features(impressions, users_duplicate, ads)
    with pytest.raises(ValueError, match="Duplicate adgroup_id values in ad metadata lookup"):
        build_hourly_features(impressions, users, ads_duplicate)

    users_null = pd.DataFrame({"userid": [np.nan]})
    ads_null = pd.DataFrame({"adgroup_id": [np.nan], "cate_id": [100]})
    with pytest.raises(ValueError, match="Null userid values in user profile lookup"):
        build_hourly_features(impressions, users_null, ads)
    with pytest.raises(ValueError, match="Null adgroup_id values in ad metadata lookup"):
        build_hourly_features(impressions, users, ads_null)


@pytest.mark.unit
def test_preserves_row_count_order_index_and_handles_unsorted_input():
    """Unsorted impressions keep their input index and row order in the output."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [H0 + HOUR + 10, H0 + 100, H0 + 200],
        },
        index=[30, 10, 20],
    )
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result) == len(impressions) == 3
    assert result.index.equals(impressions.index)
    assert list(result.index) == [30, 10, 20]
    assert result.loc[30, "user_imp_hourly_1h"] == 2
    assert result.loc[10, "user_imp_hourly_1h"] == 0
    assert result.loc[20, "user_imp_hourly_1h"] == 0


@pytest.mark.unit
def test_output_is_deterministic_and_inputs_are_not_mutated():
    """Repeated calls are identical and input frames stay unchanged."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1],
            "adgroup_id": [10, 10, 20],
            "timestamp": [H0 + 100, H0 + 200, H0 + HOUR + 50],
            "clk": [1, 0, 1],
        }
    )
    users = _users(1, 2)
    ads = _ads([(10, 100), (20, 100)])
    impressions_before = impressions.copy()
    users_before = users.copy()
    ads_before = ads.copy()

    first = build_hourly_features(impressions, users, ads)
    second = build_hourly_features(impressions, users, ads)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(impressions, impressions_before)
    pd.testing.assert_frame_equal(users, users_before)
    pd.testing.assert_frame_equal(ads, ads_before)


@pytest.mark.unit
def test_features_do_not_depend_on_click_labels():
    """Dropping or flipping click labels leaves hourly features unchanged."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1],
            "adgroup_id": [10, 10],
            "timestamp": [H0 + 100, H0 + HOUR + 10],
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

    baseline = build_hourly_features(impressions, users, ads)
    no_labels = build_hourly_features(without_labels, users, ads)
    flipped_labels = build_hourly_features(flipped, users, ads)

    pd.testing.assert_frame_equal(baseline, no_labels)
    pd.testing.assert_frame_equal(baseline, flipped_labels)


@pytest.mark.unit
def test_future_event_mutation_does_not_change_earlier_rows():
    """Changing or adding later events never changes earlier rows' features."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [H0 + 100, H0 + 2 * HOUR + 10, H0 + 2 * HOUR + 20],
        },
        index=[0, 1, 2],
    )
    users = _users(1)
    ads = _ads([(10, 100)])
    baseline = build_hourly_features(impressions, users, ads)

    mutated = impressions.copy()
    mutated.loc[2, "userid"] = 2
    mutated.loc[2, "adgroup_id"] = 20
    mutated.loc[2, "timestamp"] = H0 + 2 * HOUR + 30
    mutated_result = build_hourly_features(mutated, users, ads)
    pd.testing.assert_frame_equal(baseline.loc[[0, 1]], mutated_result.loc[[0, 1]])

    future = pd.concat(
        [
            impressions,
            pd.DataFrame(
                {
                    "userid": [2],
                    "adgroup_id": [20],
                    "timestamp": [H0 + 5 * HOUR + 1],
                },
                index=[3],
            ),
        ]
    )
    future_result = build_hourly_features(future, users, ads)
    pd.testing.assert_frame_equal(baseline, future_result.loc[baseline.index])


@pytest.mark.unit
def test_empty_input_returns_empty_schema_ordered_frame():
    """Empty impressions return zero rows with all 12 columns and schema dtypes."""
    impressions = pd.DataFrame(
        {
            "userid": pd.Series([], dtype="int64"),
            "adgroup_id": pd.Series([], dtype="int64"),
            "timestamp": pd.Series([], dtype="int64"),
        }
    )
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))

    assert len(result) == 0
    assert list(result.columns) == list(HOURLY_FEATURE_COLUMNS)
    assert result.index.equals(impressions.index)
    for name in HOURLY_FEATURE_COLUMNS:
        assert str(result[name].dtype) == feature_spec(name).dtype


@pytest.mark.unit
def test_invalid_timestamps_are_rejected():
    """Invalid timestamps are rejected through the hourly feature interface."""
    users = _users(1)
    ads = _ads([(10, 100)])

    for bad_timestamp, error_type in (
        (-1, ValueError),
        (H0 + 0.5, TypeError),
        (True, TypeError),
        (None, TypeError),
        (str(H0), TypeError),
    ):
        impressions = pd.DataFrame(
            {"userid": [1], "adgroup_id": [10], "timestamp": [bad_timestamp]}
        )
        with pytest.raises(error_type, match="timestamp must be"):
            build_hourly_features(impressions, users, ads)


@pytest.mark.unit
def test_missing_required_columns_are_rejected():
    """Missing required columns raise clear ValueErrors for all three inputs."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [H0]})
    users = _users(1)
    ads = _ads([(10, 100)])

    with pytest.raises(ValueError, match="impressions is missing required columns"):
        build_hourly_features(impressions.drop(columns=["timestamp"]), users, ads)
    with pytest.raises(ValueError, match="user profile lookup is missing required columns"):
        build_hourly_features(impressions, users.drop(columns=["userid"]), ads)
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_hourly_features(impressions, users, ads.drop(columns=["cate_id"]))
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_hourly_features(impressions, users, ads.drop(columns=["adgroup_id"]))


@pytest.mark.unit
def test_output_types_and_defaults_match_schema():
    """Output dtypes and no-history defaults match schema.py."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [10], "timestamp": [H0]})
    result = build_hourly_features(impressions, _users(1), _ads([(10, 100)]))
    row = result.iloc[0]

    for name in HOURLY_FEATURE_COLUMNS:
        assert str(result[name].dtype) == feature_spec(name).dtype

    for name in HOURLY_FEATURE_COLUMNS:
        spec = feature_spec(name)
        if spec.default is None:
            assert spec.dtype == "float64"
            assert pd.isna(row[name])
        else:
            assert row[name] == spec.default == 0
    assert not result.drop(columns=list(RECENCY_COLUMNS)).isna().any().any()


RECENCY_COLUMNS = (
    "user_seconds_since_last_hourly",
    "ad_seconds_since_last_hourly",
)
