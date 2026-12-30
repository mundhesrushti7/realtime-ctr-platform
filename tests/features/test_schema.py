"""Tests for the Stage 2.0 feature schema contract."""

import pytest

from ctr_platform.features import schema
from ctr_platform.features.schema import (
    EXPECTED_GROUP_COUNTS,
    EXPECTED_TOTAL_FEATURES,
    FEATURES,
    GROUP_A,
    GROUP_B,
    GROUP_C,
    feature_names,
    feature_spec,
    features_in_group,
)

EXPECTED_STATIC_NAMES = {
    "user_age_level",
    "user_pvalue_level",
    "user_shopping_level",
    "user_final_gender_code",
    "user_occupation",
    "user_new_user_class_level",
    "user_cms_segid",
    "user_cms_group_id",
    "ad_cate_id",
    "ad_campaign_id",
    "ad_customer",
    "ad_brand",
    "ad_price",
    "ad_log_price",
    "time_hour_of_day",
    "time_day_of_week",
    "time_is_weekend",
    "user_profile_missing",
    "ad_meta_missing",
}

EXPECTED_HOURLY_NAMES = {
    "user_imp_hourly_1h",
    "user_imp_hourly_24h",
    "ad_imp_hourly_1h",
    "ad_imp_hourly_24h",
    "cate_imp_hourly_1h",
    "cate_imp_hourly_24h",
    "ad_unique_users_hourly_1h",
    "ad_unique_users_hourly_24h",
    "user_unique_ads_hourly_1h",
    "user_unique_ads_hourly_24h",
    "user_seconds_since_last_hourly",
    "ad_seconds_since_last_hourly",
}

EXPECTED_REALTIME_NAMES = {
    *(
        f"{entity}_imp_rt_{window}"
        for entity in ("user", "ad", "cate")
        for window in ("10s", "60s", "300s", "3600s")
    ),
    *(
        f"{entity}_imp_rate_rt_{window}"
        for entity in ("user", "ad", "cate")
        for window in ("10s", "60s", "300s", "3600s")
    ),
    *(f"ad_unique_users_rt_{window}" for window in ("10s", "60s", "300s", "3600s")),
    *(f"user_unique_ads_rt_{window}" for window in ("10s", "60s", "300s", "3600s")),
    "user_seconds_since_last_impression",
    "ad_seconds_since_last_impression",
}


@pytest.mark.unit
def test_group_counts_match_approved_contract():
    """Schema has exactly 19 + 12 + 34 = 65 features."""
    assert EXPECTED_GROUP_COUNTS == {GROUP_A: 19, GROUP_B: 12, GROUP_C: 34}
    assert len(FEATURES) == EXPECTED_TOTAL_FEATURES == 65
    assert len(features_in_group(GROUP_A)) == 19
    assert len(features_in_group(GROUP_B)) == 12
    assert len(features_in_group(GROUP_C)) == 34


@pytest.mark.unit
def test_feature_names_are_unique():
    """Every feature name appears once."""
    names = [spec.name for spec in FEATURES]
    assert len(names) == len(set(names))


@pytest.mark.unit
def test_feature_names_without_group_returns_all_65():
    """Calling feature_names() with no group returns exactly all 65 names."""
    names = feature_names()
    assert len(names) == 65
    assert names == tuple(spec.name for spec in FEATURES)
    assert set(names) == (EXPECTED_STATIC_NAMES | EXPECTED_HOURLY_NAMES | EXPECTED_REALTIME_NAMES)


@pytest.mark.unit
def test_duplicate_feature_names_are_rejected(monkeypatch):
    """Schema construction fails when two features have the same name."""
    duplicate = feature_spec("ad_price")
    monkeypatch.setattr(schema, "_static_features", lambda: [duplicate, duplicate])
    monkeypatch.setattr(schema, "_hourly_features", lambda: [])
    monkeypatch.setattr(schema, "_realtime_features", lambda: [])

    with pytest.raises(ValueError, match="duplicate names"):
        schema._build_features()


@pytest.mark.unit
def test_exact_feature_names_per_group():
    """Feature names match the approved proposal without renames or extras."""
    assert set(feature_names(GROUP_A)) == EXPECTED_STATIC_NAMES
    assert set(feature_names(GROUP_B)) == EXPECTED_HOURLY_NAMES
    assert set(feature_names(GROUP_C)) == EXPECTED_REALTIME_NAMES
    assert len(EXPECTED_REALTIME_NAMES) == 34


@pytest.mark.unit
def test_all_features_have_complete_metadata():
    """Each feature has a type, unit, default, and non-empty definition."""
    for spec in FEATURES:
        assert spec.name
        assert spec.group in {GROUP_A, GROUP_B, GROUP_C}
        assert spec.dtype in {"int8", "int64", "float64"}
        assert spec.unit
        assert spec.definition
        if spec.dtype == "int64":
            assert isinstance(spec.default, int)
        elif spec.dtype == "float64":
            assert isinstance(spec.default, (int, float)) or spec.default is None


@pytest.mark.unit
def test_price_contract_and_missing_metadata_defaults():
    """Missing ad metadata uses -1 for ids and price, and flag 1."""
    ad_price = feature_spec("ad_price")
    ad_log_price = feature_spec("ad_log_price")
    ad_meta_missing = feature_spec("ad_meta_missing")

    assert ad_price.unit == "dataset-native synthetic price units"
    assert ad_price.default == -1
    assert ad_log_price.unit == (
        "dimensionless natural log of 1 + dataset-native synthetic price value"
    )
    assert ad_log_price.default == -1
    assert ad_meta_missing.default == 0
    assert "Never evaluate the log when price is missing" in ad_log_price.definition
    assert "Missing price is -1" in ad_log_price.definition

    for name in ("ad_cate_id", "ad_campaign_id", "ad_customer", "ad_brand"):
        assert feature_spec(name).default == -1
    assert "ad_price, and ad_log_price then use -1" in ad_meta_missing.definition


@pytest.mark.unit
def test_recency_features_have_null_default():
    """All recency features default to null."""
    recency_names = [
        "user_seconds_since_last_hourly",
        "ad_seconds_since_last_hourly",
        "user_seconds_since_last_impression",
        "ad_seconds_since_last_impression",
    ]
    for name in recency_names:
        spec = feature_spec(name)
        assert spec.dtype == "float64"
        assert spec.default is None
        assert spec.unit == "seconds"


@pytest.mark.unit
def test_hourly_windows_and_entities():
    """Group B uses hourly snapshot windows and the agreed entity keys."""
    expected_windows = {
        "last_1h [B(t)-3600, B(t))",
        "last_24h [B(t)-86400, B(t))",
    }
    for spec in features_in_group(GROUP_B):
        if spec.name.endswith("_hourly"):
            assert spec.window == "recency relative to B(t)"
        else:
            assert spec.window in expected_windows
        assert spec.entity in {"user", "ad", "cate"}
        assert spec.key in {"userid", "adgroup_id", "cate_id"}

    assert feature_spec("cate_imp_hourly_1h").key == "cate_id"
    assert feature_spec("ad_unique_users_hourly_1h").key == "adgroup_id"
    assert feature_spec("user_unique_ads_hourly_1h").key == "userid"


@pytest.mark.unit
def test_realtime_windows_and_entities():
    """Group C uses the four rolling windows and the agreed entity keys."""
    expected_windows = {
        "10s [t-10, t)",
        "60s [t-60, t)",
        "300s [t-300, t)",
        "3600s [t-3600, t)",
    }
    for spec in features_in_group(GROUP_C):
        if spec.name.endswith("_impression"):
            assert spec.window == "all events with ts < t"
        else:
            assert spec.window in expected_windows
        assert spec.entity in {"ad", "user", "cate"}
        assert spec.key in {"userid", "adgroup_id", "cate_id"}

    assert feature_spec("user_imp_rt_10s").key == "userid"
    assert feature_spec("cate_imp_rt_300s").key == "cate_id"
    assert feature_spec("ad_imp_rate_rt_3600s").unit == "events per second"
    assert feature_spec("user_imp_rt_10s").default == 0
    assert feature_spec("user_imp_rate_rt_10s").default == 0.0


@pytest.mark.unit
def test_unknown_feature_and_group_raise_errors():
    """Schema lookups reject unknown names and groups."""
    with pytest.raises(KeyError, match="Unknown feature"):
        feature_spec("does_not_exist")
    with pytest.raises(ValueError, match="Unknown feature group"):
        feature_names("unknown_group")
    with pytest.raises(ValueError, match="Unknown feature group"):
        features_in_group("unknown_group")
