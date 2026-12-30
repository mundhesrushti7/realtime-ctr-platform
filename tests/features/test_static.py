"""Tests for the Stage 2.1 static feature implementation."""

import math

import pandas as pd
import pytest

from ctr_platform.features import static
from ctr_platform.features.schema import GROUP_A, feature_names, feature_spec
from ctr_platform.features.static import STATIC_FEATURE_COLUMNS, build_static_features


@pytest.fixture
def small_inputs():
    """Small dataset with present, missing, and sentinel-price lookups."""
    users = pd.DataFrame(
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
    ads = pd.DataFrame(
        {
            "adgroup_id": [10, 20, 30],
            "cate_id": [100, 200, 300],
            "campaign_id": [1000, 2000, 3000],
            "customer": [10000, 20000, 30000],
            "brand": [100000, 200000, 300000],
            "price": [10, 100, -1],
        }
    )
    impressions = pd.DataFrame(
        {
            "userid": [2, 1, 3, 999, 1],
            "adgroup_id": [20, 10, 30, 10, 999],
            "timestamp": [
                1494028800,  # Saturday 2017-05-06 00:00:00 UTC
                1494028799,  # Friday 2017-05-05 23:59:59 UTC
                1494201600,  # Monday 2017-05-08 00:00:00 UTC
                1494115200,  # Sunday 2017-05-07 00:00:00 UTC
                1494201599,  # Sunday 2017-05-07 23:59:59 UTC
            ],
            "clk": [1, 0, 0, 1, 0],
            "nonclk": [0, 1, 1, 0, 1],
        },
        index=[50, 10, 40, 20, 30],
    )
    return impressions, users, ads


@pytest.mark.unit
def test_static_output_has_exactly_19_ordered_features(small_inputs):
    """Output has the exact 19 Group A names in schema order."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)

    assert len(result.columns) == 19
    assert list(result.columns) == list(feature_names(GROUP_A))
    assert list(result.columns) == list(STATIC_FEATURE_COLUMNS)
    assert result.columns.is_unique


@pytest.mark.unit
def test_all_user_and_ad_fields_map_correctly(small_inputs):
    """All eight user fields and four ad fields map from the lookup tables."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)
    row = result.loc[50]  # user 2, ad 20

    assert row["user_age_level"] == 5
    assert row["user_pvalue_level"] == 2
    assert row["user_shopping_level"] == 3
    assert row["user_final_gender_code"] == 1
    assert row["user_occupation"] == 1
    assert row["user_new_user_class_level"] == 1
    assert row["user_cms_segid"] == 102
    assert row["user_cms_group_id"] == 12

    assert row["ad_cate_id"] == 200
    assert row["ad_campaign_id"] == 2000
    assert row["ad_customer"] == 20000
    assert row["ad_brand"] == 200000


@pytest.mark.unit
def test_price_and_log_price_for_present_metadata(small_inputs):
    """Present price uses ln(1 + price) and missing indicators are zero."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)
    row = result.loc[50]  # price 100

    assert row["ad_price"] == 100.0
    assert row["ad_log_price"] == pytest.approx(math.log1p(100))
    assert row["user_profile_missing"] == 0
    assert row["ad_meta_missing"] == 0


@pytest.mark.unit
def test_missing_user_profile_uses_defaults_and_flag(small_inputs):
    """Missing user lookup sets eight fields to -1 and flag to 1."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)
    row = result.loc[20]  # userid 999 is missing

    for name in (
        "user_age_level",
        "user_pvalue_level",
        "user_shopping_level",
        "user_final_gender_code",
        "user_occupation",
        "user_new_user_class_level",
        "user_cms_segid",
        "user_cms_group_id",
    ):
        assert row[name] == -1
    assert row["user_profile_missing"] == 1
    assert row["ad_meta_missing"] == 0
    assert row["ad_cate_id"] == 100


@pytest.mark.unit
def test_missing_ad_metadata_uses_defaults_and_flag(small_inputs):
    """Missing ad lookup sets ad fields and price to -1 and flag to 1."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)
    row = result.loc[30]  # adgroup_id 999 is missing

    assert row["ad_cate_id"] == -1
    assert row["ad_campaign_id"] == -1
    assert row["ad_customer"] == -1
    assert row["ad_brand"] == -1
    assert row["ad_price"] == -1.0
    assert row["ad_log_price"] == -1.0
    assert row["ad_meta_missing"] == 1
    assert row["user_profile_missing"] == 0
    assert row["user_age_level"] == 3


@pytest.mark.unit
def test_sentinel_price_keeps_metadata_present_and_skips_log(small_inputs):
    """A present ad with price -1 keeps ids, flag 0, and log price -1."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)
    row = result.loc[40]  # ad 30 has price -1

    assert row["ad_cate_id"] == 300
    assert row["ad_campaign_id"] == 3000
    assert row["ad_customer"] == 30000
    assert row["ad_brand"] == 300000
    assert row["ad_price"] == -1.0
    assert row["ad_log_price"] == -1.0
    assert row["ad_meta_missing"] == 0


@pytest.mark.unit
def test_log_is_never_called_for_missing_or_sentinel_price(small_inputs, monkeypatch):
    """Logarithm runs only for valid non-negative present prices."""
    impressions, users, ads = small_inputs
    calls: list[float] = []
    real_log1p = math.log1p

    def spy(value):
        calls.append(value)
        return real_log1p(value)

    monkeypatch.setattr(static, "log1p", spy)
    build_static_features(impressions, users, ads)

    # Row order: price 100, price 10, sentinel -1, price 10, missing ad.
    assert calls == [100.0, 10.0, 10.0]
    assert all(value >= 0 for value in calls)


@pytest.mark.unit
def test_present_ad_with_null_price_is_safe(monkeypatch):
    """A present ad row with a null price gets fallback values and no log call."""
    impressions = pd.DataFrame({"userid": [1], "adgroup_id": [1], "timestamp": [1494028800]})
    users = pd.DataFrame(
        {
            "userid": [1],
            "cms_segid": [1],
            "cms_group_id": [1],
            "final_gender_code": [0],
            "age_level": [3],
            "pvalue_level": [1],
            "shopping_level": [2],
            "occupation": [1],
            "new_user_class_level": [2],
        }
    )
    ads = pd.DataFrame(
        {
            "adgroup_id": [1],
            "cate_id": [10],
            "campaign_id": [100],
            "customer": [1000],
            "brand": [5000],
            "price": [None],
        }
    )
    calls: list[float] = []
    monkeypatch.setattr(static, "log1p", lambda value: calls.append(value) or 0.0)

    result = build_static_features(impressions, users, ads)
    row = result.iloc[0]

    assert row["ad_meta_missing"] == 0
    assert row["ad_cate_id"] == 10
    assert row["ad_price"] == -1.0
    assert row["ad_log_price"] == -1.0
    assert calls == []


@pytest.mark.unit
def test_utc_hour_boundaries(small_inputs):
    """Hour uses UTC and wraps at 23 -> 0."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)

    assert result.loc[10, "time_hour_of_day"] == 23  # Friday 23:59:59 UTC
    assert result.loc[50, "time_hour_of_day"] == 0  # Saturday 00:00:00 UTC
    assert result.loc[30, "time_hour_of_day"] == 23  # Sunday 23:59:59 UTC
    assert result.loc[40, "time_hour_of_day"] == 0  # Monday 00:00:00 UTC


@pytest.mark.unit
def test_utc_weekday_and_weekend_boundaries(small_inputs):
    """Weekday uses Monday=0 and weekend is 1 only for Saturday and Sunday."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)

    assert result.loc[10, "time_day_of_week"] == 4  # Friday
    assert result.loc[10, "time_is_weekend"] == 0
    assert result.loc[50, "time_day_of_week"] == 5  # Saturday
    assert result.loc[50, "time_is_weekend"] == 1
    assert result.loc[20, "time_day_of_week"] == 6  # Sunday
    assert result.loc[20, "time_is_weekend"] == 1
    assert result.loc[30, "time_day_of_week"] == 6  # Sunday 23:59:59
    assert result.loc[30, "time_is_weekend"] == 1
    assert result.loc[40, "time_day_of_week"] == 0  # Monday
    assert result.loc[40, "time_is_weekend"] == 0


@pytest.mark.unit
def test_preserves_row_count_order_and_index(small_inputs):
    """No rows are dropped, and custom input index and order are preserved."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)

    assert len(result) == len(impressions) == 5
    assert list(result.index) == [50, 10, 40, 20, 30]
    assert result.index.equals(impressions.index)
    assert result.loc[50, "user_age_level"] == 5  # row stays aligned with its input index


@pytest.mark.unit
def test_duplicate_lookup_keys_are_rejected(small_inputs):
    """Duplicate userid and adgroup_id lookup keys raise clear ValueErrors."""
    impressions, users, ads = small_inputs
    users_duplicate = pd.concat([users, users.iloc[[0]]], ignore_index=True)
    ads_duplicate = pd.concat([ads, ads.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate userid"):
        build_static_features(impressions, users_duplicate, ads)
    with pytest.raises(ValueError, match="Duplicate adgroup_id"):
        build_static_features(impressions, users, ads_duplicate)


@pytest.mark.unit
def test_null_lookup_keys_are_rejected(small_inputs):
    """Null userid and adgroup_id lookup keys raise clear ValueErrors."""
    impressions, users, ads = small_inputs
    null_user = users.iloc[[0]].copy()
    null_user["userid"] = float("nan")
    users_null = pd.concat([users, null_user], ignore_index=True)
    null_ad = ads.iloc[[0]].copy()
    null_ad["adgroup_id"] = float("nan")
    ads_null = pd.concat([ads, null_ad], ignore_index=True)

    with pytest.raises(ValueError, match="Null userid values in user profile lookup"):
        build_static_features(impressions, users_null, ads)
    with pytest.raises(ValueError, match="Null adgroup_id values in ad metadata lookup"):
        build_static_features(impressions, users, ads_null)


@pytest.mark.unit
def test_null_impression_userid_gets_user_missing_defaults(small_inputs):
    """Null impression userid does not match a lookup row and uses user defaults."""
    _, users, ads = small_inputs
    impressions = pd.DataFrame(
        {
            "userid": [float("nan"), 1],
            "adgroup_id": [10, 10],
            "timestamp": [1494028800, 1494028800],
        }
    )
    result = build_static_features(impressions, users, ads)
    row = result.iloc[0]

    for name in (
        "user_age_level",
        "user_pvalue_level",
        "user_shopping_level",
        "user_final_gender_code",
        "user_occupation",
        "user_new_user_class_level",
        "user_cms_segid",
        "user_cms_group_id",
    ):
        assert row[name] == -1
    assert row["user_profile_missing"] == 1
    assert row["ad_meta_missing"] == 0
    assert row["ad_cate_id"] == 100
    assert result.iloc[1]["user_age_level"] == 3


@pytest.mark.unit
def test_null_impression_adgroup_id_gets_ad_missing_defaults(small_inputs):
    """Null impression adgroup_id does not match a lookup row and uses ad defaults."""
    _, users, ads = small_inputs
    impressions = pd.DataFrame(
        {
            "userid": [1, 1],
            "adgroup_id": [float("nan"), 10],
            "timestamp": [1494028800, 1494028800],
        }
    )
    result = build_static_features(impressions, users, ads)
    row = result.iloc[0]

    assert row["ad_cate_id"] == -1
    assert row["ad_campaign_id"] == -1
    assert row["ad_customer"] == -1
    assert row["ad_brand"] == -1
    assert row["ad_price"] == -1.0
    assert row["ad_log_price"] == -1.0
    assert row["ad_meta_missing"] == 1
    assert row["user_profile_missing"] == 0
    assert row["user_age_level"] == 3
    assert result.iloc[1]["ad_cate_id"] == 100


@pytest.mark.unit
def test_missing_required_columns_are_rejected(small_inputs):
    """Missing required columns raise clear ValueErrors for all three inputs."""
    impressions, users, ads = small_inputs

    with pytest.raises(ValueError, match="impressions is missing required columns"):
        build_static_features(impressions.drop(columns=["timestamp"]), users, ads)
    with pytest.raises(ValueError, match="user profile lookup is missing required columns"):
        build_static_features(impressions, users.drop(columns=["age_level"]), ads)
    with pytest.raises(ValueError, match="ad metadata lookup is missing required columns"):
        build_static_features(impressions, users, ads.drop(columns=["price"]))


@pytest.mark.unit
def test_invalid_timestamps_are_rejected(small_inputs):
    """Invalid timestamps are rejected through the static feature interface."""
    impressions, users, ads = small_inputs

    for bad_timestamp, error_type in (
        (-1, ValueError),
        (1494028800.0, TypeError),
        (True, TypeError),
    ):
        bad_impressions = impressions.copy()
        bad_impressions["timestamp"] = [bad_timestamp] * len(bad_impressions)
        with pytest.raises(error_type, match="timestamp must be"):
            build_static_features(bad_impressions, users, ads)


@pytest.mark.unit
def test_features_do_not_depend_on_click_labels(small_inputs):
    """Dropping or flipping click labels does not change static features."""
    impressions, users, ads = small_inputs
    without_labels = impressions.drop(columns=["clk", "nonclk"])
    flipped = impressions.copy()
    flipped["clk"] = 1 - flipped["clk"]
    flipped["nonclk"] = 1 - flipped["nonclk"]

    baseline = build_static_features(impressions, users, ads)
    no_labels = build_static_features(without_labels, users, ads)
    flipped_labels = build_static_features(flipped, users, ads)

    pd.testing.assert_frame_equal(baseline, no_labels)
    pd.testing.assert_frame_equal(baseline, flipped_labels)


@pytest.mark.unit
def test_output_is_deterministic_and_inputs_are_not_mutated(small_inputs):
    """Repeated calls give identical output and do not modify input frames."""
    impressions, users, ads = small_inputs
    impressions_before = impressions.copy()
    users_before = users.copy()
    ads_before = ads.copy()

    first = build_static_features(impressions, users, ads)
    second = build_static_features(impressions, users, ads)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(impressions, impressions_before)
    pd.testing.assert_frame_equal(users, users_before)
    pd.testing.assert_frame_equal(ads, ads_before)


@pytest.mark.unit
def test_output_types_and_defaults_match_schema(small_inputs):
    """Output dtypes match schema.py and missing rows use schema defaults."""
    impressions, users, ads = small_inputs
    result = build_static_features(impressions, users, ads)

    assert not result.isna().any().any()
    for name in STATIC_FEATURE_COLUMNS:
        assert str(result[name].dtype) == feature_spec(name).dtype

    # Missing user row uses schema default -1 for user profile features.
    for name in (
        "user_age_level",
        "user_pvalue_level",
        "user_shopping_level",
        "user_final_gender_code",
        "user_occupation",
        "user_new_user_class_level",
        "user_cms_segid",
        "user_cms_group_id",
    ):
        assert result.loc[20, name] == feature_spec(name).default == -1

    # Missing ad row uses schema default -1 for ad metadata and price features.
    for name in (
        "ad_cate_id",
        "ad_campaign_id",
        "ad_customer",
        "ad_brand",
        "ad_price",
        "ad_log_price",
    ):
        assert result.loc[30, name] == feature_spec(name).default == -1

    # Present metadata rows have zero missing indicators.
    for index in (50, 10, 40):
        assert result.loc[index, "user_profile_missing"] == 0
        assert result.loc[index, "ad_meta_missing"] == 0
