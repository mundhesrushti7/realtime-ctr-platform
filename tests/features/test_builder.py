"""Tests for the Stage 2.4 unified feature builder."""

import numpy as np
import pandas as pd
import pytest

from ctr_platform.features import builder
from ctr_platform.features.builder import build_all_features
from ctr_platform.features.hourly import HOURLY_FEATURE_COLUMNS, build_hourly_features
from ctr_platform.features.realtime import REALTIME_FEATURE_COLUMNS, build_realtime_features
from ctr_platform.features.schema import (
    EXPECTED_GROUP_COUNTS,
    EXPECTED_TOTAL_FEATURES,
    GROUP_A,
    GROUP_B,
    GROUP_C,
    feature_names,
    feature_spec,
)
from ctr_platform.features.static import STATIC_FEATURE_COLUMNS, build_static_features

H0 = 1494028800  # Saturday 2017-05-06 00:00:00 UTC
HOUR = 3600
DAY = 86400
T = H0 + 20000


def _full_users() -> pd.DataFrame:
    """User lookup with every column required by the static builder."""
    return pd.DataFrame(
        {
            "userid": [1, 2, 3],
            "cms_segid": [101, 102, 103],
            "cms_group_id": [11, 12, 13],
            "final_gender_code": [0, 1, 2],
            "age_level": [3, 5, 7],
            "pvalue_level": [1, 2, 3],
            "shopping_level": [2, 3, 1],
            "occupation": [0, 1, 1],
            "new_user_class_level": [2, 1, 2],
        }
    )


def _full_ads() -> pd.DataFrame:
    """Ad lookup with every column required by the static builder."""
    return pd.DataFrame(
        {
            "adgroup_id": [10, 20, 30],
            "cate_id": [100, 200, 300],
            "campaign_id": [1000, 2000, 3000],
            "customer": [10000, 20000, 30000],
            "brand": [100000, 200000, 300000],
            "price": [10, 100, -1],
        }
    )


@pytest.fixture
def full_inputs():
    """Full lookup fixtures and unsorted impressions with missing metadata."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 999, 1, 3],
            "adgroup_id": [10, 10, 20, 10, 999, 30],
            "timestamp": [T + 100, T + 100, T + 50, T + 10, T + 200, H0 + 5],
            "clk": [1, 0, 1, 0, 0, 1],
            "nonclk": [0, 1, 0, 1, 1, 0],
        },
        index=[30, 10, 20, 50, 40, 5],
    )
    return impressions, _full_users(), _full_ads()


@pytest.mark.unit
def test_output_has_exactly_65_unique_columns(full_inputs):
    """Unified output has exactly the 65 schema features with unique names."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    assert len(result.columns) == 65
    assert len(result.columns) == EXPECTED_TOTAL_FEATURES
    assert result.columns.is_unique


@pytest.mark.unit
def test_output_columns_follow_exact_schema_order(full_inputs):
    """Unified output columns equal feature_names() in exact order."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    assert list(result.columns) == list(feature_names())
    assert list(result.columns) == list(builder.ALL_FEATURE_COLUMNS)


@pytest.mark.unit
def test_group_sizes_are_19_12_and_34(full_inputs):
    """Group A, B, and C sizes are 19, 12, and 34 in schema order."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)
    columns = list(result.columns)

    group_a = list(feature_names(GROUP_A))
    group_b = list(feature_names(GROUP_B))
    group_c = list(feature_names(GROUP_C))

    assert EXPECTED_GROUP_COUNTS == {GROUP_A: 19, GROUP_B: 12, GROUP_C: 34}
    assert columns == group_a + group_b + group_c
    assert len(group_a) == 19
    assert len(group_b) == 12
    assert len(group_c) == 34
    assert columns[:19] == list(STATIC_FEATURE_COLUMNS)
    assert columns[19:31] == list(HOURLY_FEATURE_COLUMNS)
    assert columns[31:] == list(REALTIME_FEATURE_COLUMNS)


@pytest.mark.unit
def test_output_dtypes_match_schema(full_inputs):
    """Every unified output column has its schema-defined dtype."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    for name in feature_names():
        assert str(result[name].dtype) == feature_spec(name).dtype


@pytest.mark.unit
def test_row_count_is_preserved(full_inputs):
    """Unified output has exactly one row per input impression."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    assert len(result) == len(impressions) == 6


@pytest.mark.unit
def test_preserves_non_default_unsorted_index(full_inputs):
    """Non-default unsorted input index and row order are preserved."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    assert list(result.index) == [30, 10, 20, 50, 40, 5]
    assert result.index.equals(impressions.index)


@pytest.mark.unit
def test_preserves_duplicate_index_labels():
    """Duplicate index labels keep all group rows in place with no reordering."""
    users = _full_users()
    ads = _full_ads()
    impressions = pd.DataFrame(
        {
            "userid": [1, 2, 1, 2],
            "adgroup_id": [10, 20, 10, 20],
            "timestamp": [H0 + 100, H0 + 3700, H0 + 7300, H0 + 200],
        },
        index=[7, 7, 7, 3],
    )
    result = build_all_features(impressions, users, ads)

    assert len(result) == 4
    assert list(result.index) == [7, 7, 7, 3]
    assert result.index.equals(impressions.index)

    # Row 1 sees row 3 in the prior hour and the 3600-second window.
    assert result.iloc[1]["user_imp_hourly_1h"] == 1
    assert result.iloc[1]["user_imp_rt_3600s"] == 1
    # Row 2 is in the third hour and has not seen user 1 since row 0.
    assert result.iloc[2]["user_imp_hourly_24h"] == 1
    assert result.iloc[2]["user_seconds_since_last_impression"] == 7200.0

    static = build_static_features(impressions, users, ads)
    hourly = build_hourly_features(impressions, users, ads)
    realtime = build_realtime_features(impressions, users, ads)
    pd.testing.assert_frame_equal(result[list(STATIC_FEATURE_COLUMNS)], static)
    pd.testing.assert_frame_equal(result[list(HOURLY_FEATURE_COLUMNS)], hourly)
    pd.testing.assert_frame_equal(result[list(REALTIME_FEATURE_COLUMNS)], realtime)


@pytest.mark.unit
def test_unsorted_timestamps_preserve_row_order(full_inputs):
    """Rows with unsorted timestamps keep input position and row order."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    # Row 0 (index 30) is at T + 100. Row 5 (index 5) is at H0 + 5.
    assert result.iloc[0]["ad_cate_id"] == 100
    assert result.iloc[5]["ad_cate_id"] == 300
    assert result.iloc[5]["user_imp_rt_3600s"] == 0
    # User 1 has no prior event in the window. Ad 10 has one prior event at T + 10.
    assert result.iloc[0]["user_imp_rt_3600s"] == 0
    assert result.iloc[0]["ad_imp_rt_3600s"] == 1

    static = build_static_features(impressions, users, ads)
    hourly = build_hourly_features(impressions, users, ads)
    realtime = build_realtime_features(impressions, users, ads)
    pd.testing.assert_frame_equal(result[list(STATIC_FEATURE_COLUMNS)], static)
    pd.testing.assert_frame_equal(result[list(HOURLY_FEATURE_COLUMNS)], hourly)
    pd.testing.assert_frame_equal(result[list(REALTIME_FEATURE_COLUMNS)], realtime)


@pytest.mark.unit
def test_duplicate_timestamps_are_mutually_exclusive():
    """Rows at one timestamp never count each other in real-time or hourly features."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T - 50, T, T],
        },
        index=[0, 1, 2],
    )
    result = build_all_features(impressions, _full_users(), _full_ads())

    first_same = result.iloc[1]
    second_same = result.iloc[2]
    for name in REALTIME_FEATURE_COLUMNS:
        left = first_same[name]
        right = second_same[name]
        if pd.isna(left):
            assert pd.isna(right)
        else:
            assert left == right

    assert first_same["user_imp_rt_60s"] == 1
    assert second_same["user_imp_rt_60s"] == 1
    assert first_same["user_seconds_since_last_impression"] == 50.0
    assert second_same["user_seconds_since_last_impression"] == 50.0
    assert first_same["user_imp_hourly_1h"] == 0
    assert second_same["user_imp_hourly_1h"] == 0


@pytest.mark.unit
def test_future_event_mutation_does_not_change_earlier_rows():
    """Changing or adding later events leaves earlier rows unchanged."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T, T + 50, T + 100],
        },
        index=[0, 1, 2],
    )
    users = _full_users()
    ads = _full_ads()
    baseline = build_all_features(impressions, users, ads)

    mutated = impressions.copy()
    mutated.loc[2, "userid"] = 2
    mutated.loc[2, "adgroup_id"] = 20
    mutated.loc[2, "timestamp"] = T + 70
    mutated_result = build_all_features(mutated, users, ads)
    pd.testing.assert_frame_equal(baseline.loc[[0, 1]], mutated_result.loc[[0, 1]])

    future = pd.concat(
        [
            impressions,
            pd.DataFrame(
                {"userid": [2], "adgroup_id": [20], "timestamp": [T + 500]},
                index=[3],
            ),
        ]
    )
    future_result = build_all_features(future, users, ads)
    pd.testing.assert_frame_equal(baseline, future_result.loc[baseline.index])


@pytest.mark.unit
def test_current_event_is_excluded():
    """A single impression has zero counts and null recency for its own row."""
    impressions = pd.DataFrame(
        {"userid": [1], "adgroup_id": [10], "timestamp": [T]},
        index=["only"],
    )
    result = build_all_features(impressions, _full_users(), _full_ads())
    row = result.loc["only"]

    for name in HOURLY_FEATURE_COLUMNS + REALTIME_FEATURE_COLUMNS:
        spec = feature_spec(name)
        if spec.default is None:
            assert pd.isna(row[name])
        else:
            assert row[name] == spec.default
    assert row["user_seconds_since_last_impression"] != row["user_seconds_since_last_impression"]
    assert pd.isna(row["ad_seconds_since_last_hourly"])


@pytest.mark.unit
def test_missing_user_metadata_keeps_row_and_uses_defaults():
    """A missing user profile keeps the row, sets user defaults, and keeps history."""
    impressions = pd.DataFrame(
        {
            "userid": [999, 1, 999],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T - 50, T - 40, T],
        },
        index=[0, 1, 2],
    )
    result = build_all_features(impressions, _full_users(), _full_ads())

    missing = result.iloc[0]
    assert missing["user_profile_missing"] == 1
    assert missing["ad_meta_missing"] == 0
    assert missing["user_age_level"] == -1
    assert missing["ad_cate_id"] == 100

    later = result.iloc[2]
    assert later["user_profile_missing"] == 1
    assert later["user_imp_rt_60s"] == 1
    assert later["ad_imp_rt_60s"] == 2
    assert later["user_seconds_since_last_impression"] == 50.0
    assert later["user_imp_hourly_1h"] == 0


@pytest.mark.unit
def test_missing_ad_metadata_and_unknown_category_share_sentinel():
    """Missing ads and null categories use -1 and share one category bucket."""
    users = _full_users()
    ads = pd.DataFrame(
        {
            "adgroup_id": [10, 20],
            "cate_id": [100, None],
            "campaign_id": [1000, 2000],
            "customer": [10000, 20000],
            "brand": [100000, 200000],
            "price": [10, 100],
        }
    )
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 1],
            "adgroup_id": [20, 999, 999],
            "timestamp": [T - 50, T - 40, T],
        },
        index=[0, 1, 2],
    )
    result = build_all_features(impressions, users, ads)

    null_cate_ad = result.iloc[0]
    assert null_cate_ad["ad_cate_id"] == -1
    assert null_cate_ad["ad_meta_missing"] == 0
    assert null_cate_ad["ad_price"] == 100.0

    missing_ad = result.iloc[1]
    assert missing_ad["ad_cate_id"] == -1
    assert missing_ad["ad_price"] == -1.0
    assert missing_ad["ad_log_price"] == -1.0
    assert missing_ad["ad_meta_missing"] == 1

    query = result.iloc[2]  # ad 999 is missing, so its category is also -1
    assert query["ad_imp_rt_60s"] == 1
    assert query["cate_imp_rt_60s"] == 2  # null cate and missing ad share the -1 bucket
    assert query["ad_unique_users_rt_60s"] == 1


@pytest.mark.unit
def test_empty_impressions_return_empty_65_column_frame():
    """Empty impressions return zero rows with 65 typed columns and same index."""
    impressions = pd.DataFrame(
        {
            "userid": pd.Series([], dtype="int64"),
            "adgroup_id": pd.Series([], dtype="int64"),
            "timestamp": pd.Series([], dtype="int64"),
        },
        index=pd.Index([], dtype="int64", name="impression_id"),
    )
    result = build_all_features(impressions, _full_users(), _full_ads())

    assert len(result) == 0
    assert list(result.columns) == list(feature_names())
    assert result.index.equals(impressions.index)
    for name in feature_names():
        assert str(result[name].dtype) == feature_spec(name).dtype


@pytest.mark.unit
def test_agrees_with_the_three_individual_builders(full_inputs):
    """Each column block equals the matching individual builder output."""
    impressions, users, ads = full_inputs
    result = build_all_features(impressions, users, ads)

    static = build_static_features(impressions, users, ads)
    hourly = build_hourly_features(impressions, users, ads)
    realtime = build_realtime_features(impressions, users, ads)

    pd.testing.assert_frame_equal(result[list(STATIC_FEATURE_COLUMNS)], static)
    pd.testing.assert_frame_equal(result[list(HOURLY_FEATURE_COLUMNS)], hourly)
    pd.testing.assert_frame_equal(result[list(REALTIME_FEATURE_COLUMNS)], realtime)


@pytest.mark.unit
def test_builders_are_called_in_order_with_original_inputs(monkeypatch):
    """The unified builder calls the three builders in order with the same inputs."""
    impressions = pd.DataFrame(
        {"userid": [1], "adgroup_id": [10], "timestamp": [T]},
        index=[4],
    )
    users = _full_users()
    ads = _full_ads()
    calls: list[str] = []

    static = build_static_features
    hourly = build_hourly_features
    realtime = build_realtime_features

    def spy_static(imp, usr, ad):
        assert imp is impressions and usr is users and ad is ads
        calls.append("static")
        return static(imp, usr, ad)

    def spy_hourly(imp, usr, ad):
        assert imp is impressions and usr is users and ad is ads
        calls.append("hourly")
        return hourly(imp, usr, ad)

    def spy_realtime(imp, usr, ad):
        assert imp is impressions and usr is users and ad is ads
        calls.append("realtime")
        return realtime(imp, usr, ad)

    monkeypatch.setattr(builder, "build_static_features", spy_static)
    monkeypatch.setattr(builder, "build_hourly_features", spy_hourly)
    monkeypatch.setattr(builder, "build_realtime_features", spy_realtime)

    build_all_features(impressions, users, ads)

    assert calls == ["static", "hourly", "realtime"]


@pytest.mark.unit
def test_features_do_not_depend_on_click_labels():
    """Adding, removing, or flipping clk and nonclk keeps all features unchanged."""
    baseline_frame = pd.DataFrame(
        {
            "userid": [1, 1, 2],
            "adgroup_id": [10, 10, 10],
            "timestamp": [T, T + 50, T + 100],
        },
        index=[3, 1, 2],
    )
    with_labels = baseline_frame.copy()
    with_labels["clk"] = [1, 0, 1]
    with_labels["nonclk"] = [0, 1, 0]
    flipped = with_labels.copy()
    flipped["clk"] = 1 - flipped["clk"]
    flipped["nonclk"] = 1 - flipped["nonclk"]
    users = _full_users()
    ads = _full_ads()

    baseline = build_all_features(baseline_frame, users, ads)
    added = build_all_features(with_labels, users, ads)
    flipped_result = build_all_features(flipped, users, ads)

    pd.testing.assert_frame_equal(baseline, added)
    pd.testing.assert_frame_equal(baseline, flipped_result)


@pytest.mark.unit
def test_inputs_are_not_mutated(full_inputs):
    """The unified builder does not change the impression, user, or ad frames."""
    impressions, users, ads = full_inputs
    impressions_before = impressions.copy()
    users_before = users.copy()
    ads_before = ads.copy()

    build_all_features(impressions, users, ads)

    pd.testing.assert_frame_equal(impressions, impressions_before)
    pd.testing.assert_frame_equal(users, users_before)
    pd.testing.assert_frame_equal(ads, ads_before)


@pytest.mark.unit
def test_repeated_calls_are_deterministic(full_inputs):
    """Repeated calls with the same inputs give identical output."""
    impressions, users, ads = full_inputs

    first = build_all_features(impressions, users, ads)
    second = build_all_features(impressions, users, ads)

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.unit
def test_invalid_inputs_propagate_existing_errors(full_inputs):
    """Missing columns, invalid timestamps, and bad lookup keys propagate errors."""
    impressions, users, ads = full_inputs

    with pytest.raises(ValueError, match="impressions is missing required columns"):
        build_all_features(impressions.drop(columns=["timestamp"]), users, ads)
    with pytest.raises(ValueError, match="user profile lookup is missing required columns"):
        build_all_features(impressions, users.drop(columns=["age_level"]), ads)
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_all_features(impressions, users, ads.drop(columns=["price"]))

    negative = impressions.copy()
    negative["timestamp"] = -1
    with pytest.raises(ValueError, match="timestamp must be"):
        build_all_features(negative, users, ads)

    non_integer = impressions.copy()
    non_integer["timestamp"] = T + 0.5
    with pytest.raises(TypeError, match="timestamp must be"):
        build_all_features(non_integer, users, ads)

    users_duplicate = pd.concat([users, users.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate userid values in user profile lookup"):
        build_all_features(impressions, users_duplicate, ads)

    ads_duplicate = pd.concat([ads, ads.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate adgroup_id values in ad metadata lookup"):
        build_all_features(impressions, users, ads_duplicate)

    users_null = users.copy()
    users_null.loc[0, "userid"] = np.nan
    with pytest.raises(ValueError, match="Null userid values in user profile lookup"):
        build_all_features(impressions, users_null, ads)

    ads_null = ads.copy()
    ads_null.loc[0, "adgroup_id"] = np.nan
    with pytest.raises(ValueError, match="Null adgroup_id values in ad metadata lookup"):
        build_all_features(impressions, users, ads_null)


@pytest.mark.unit
def test_builder_contract_violation_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that breaks its output contract raises RuntimeError."""
    impressions, users, ads = full_inputs

    def wrong_columns(imp, usr, ad):
        result = build_hourly_features(imp, usr, ad)
        return result.rename(columns={result.columns[0]: "unexpected_column"})

    monkeypatch.setattr(builder, "build_hourly_features", wrong_columns)
    with pytest.raises(RuntimeError, match="Hourly feature builder columns"):
        build_all_features(impressions, users, ads)


@pytest.mark.unit
def test_builder_row_count_violation_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that drops rows raises RuntimeError."""
    impressions, users, ads = full_inputs

    def dropped_rows(imp, usr, ad):
        return build_realtime_features(imp, usr, ad).iloc[:-1]

    monkeypatch.setattr(builder, "build_realtime_features", dropped_rows)
    with pytest.raises(RuntimeError, match="Real-time feature builder returned"):
        build_all_features(impressions, users, ads)


@pytest.mark.unit
def test_builder_index_violation_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that changes the index raises RuntimeError."""
    impressions, users, ads = full_inputs

    def reindexed(imp, usr, ad):
        result = build_static_features(imp, usr, ad)
        result.index = pd.RangeIndex(len(result))
        return result

    monkeypatch.setattr(builder, "build_static_features", reindexed)
    with pytest.raises(RuntimeError, match="Static feature builder did not preserve"):
        build_all_features(impressions, users, ads)


@pytest.mark.unit
def test_builder_non_dataframe_result_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that returns a non-DataFrame raises RuntimeError."""
    impressions, users, ads = full_inputs

    def not_a_frame(imp, usr, ad):
        return "not a DataFrame"

    monkeypatch.setattr(builder, "build_static_features", not_a_frame)
    with pytest.raises(RuntimeError, match="Static feature builder did not return"):
        build_all_features(impressions, users, ads)


@pytest.mark.unit
def test_builder_duplicate_columns_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that returns duplicate column names raises RuntimeError."""
    impressions, users, ads = full_inputs

    def duplicate_columns(imp, usr, ad):
        result = build_hourly_features(imp, usr, ad)
        return pd.concat([result, result.iloc[:, [0]]], axis=1)

    monkeypatch.setattr(builder, "build_hourly_features", duplicate_columns)
    with pytest.raises(
        RuntimeError, match="Hourly feature builder returned duplicate column names"
    ):
        build_all_features(impressions, users, ads)


@pytest.mark.unit
def test_builder_dtype_violation_raises_runtime_error(full_inputs, monkeypatch):
    """A builder that changes a dtype raises RuntimeError."""
    impressions, users, ads = full_inputs

    def wrong_dtype(imp, usr, ad):
        result = build_static_features(imp, usr, ad)
        result["ad_price"] = result["ad_price"].astype("float32")
        return result

    monkeypatch.setattr(builder, "build_static_features", wrong_dtype)
    with pytest.raises(RuntimeError, match="has dtype float32"):
        build_all_features(impressions, users, ads)
