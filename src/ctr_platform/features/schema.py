"""Feature contracts for the Level 2 CTR feature pipeline.

This module is the single source of truth for all feature names, groups,
data types, units, windows, entity keys, and defaults. It contains no
feature computation code.

Total: 65 features.
- Group A (static): 19
- Group B (hourly snapshots): 12
- Group C (real-time rolling windows): 34
"""

from dataclasses import dataclass

GROUP_A = "A_static"
GROUP_B = "B_hourly"
GROUP_C = "C_realtime"

EXPECTED_GROUP_COUNTS = {
    GROUP_A: 19,
    GROUP_B: 12,
    GROUP_C: 34,
}
EXPECTED_TOTAL_FEATURES = 65

HOURLY_WINDOWS = {
    "1h": "last_1h [B(t)-3600, B(t))",
    "24h": "last_24h [B(t)-86400, B(t))",
}
REALTIME_WINDOWS = {
    "10s": "10s [t-10, t)",
    "60s": "60s [t-60, t)",
    "300s": "300s [t-300, t)",
    "3600s": "3600s [t-3600, t)",
}
ENTITY_KEYS = {
    "user": "userid",
    "ad": "adgroup_id",
    "cate": "cate_id",
}

PRICE_UNIT = "dataset-native synthetic price units"
LOG_PRICE_UNIT = "dimensionless natural log of 1 + dataset-native synthetic price value"
SECONDS_UNIT = "seconds"
COUNT_UNIT = "count"
UNIQUE_COUNT_UNIT = "distinct entity count"
RATE_UNIT = "events per second"


@dataclass(frozen=True)
class FeatureSpec:
    """Contract for one feature column."""

    name: str
    group: str
    dtype: str
    unit: str
    window: str | None
    entity: str | None
    key: str | None
    default: int | float | None
    definition: str


def _static_features() -> list[FeatureSpec]:
    """Return the 19 Group A static features."""
    specs = [
        FeatureSpec(
            "user_age_level",
            GROUP_A,
            "int64",
            "level",
            None,
            "user",
            "userid",
            -1,
            "Age level copied from the user profile.",
        ),
        FeatureSpec(
            "user_pvalue_level",
            GROUP_A,
            "int64",
            "level",
            None,
            "user",
            "userid",
            -1,
            "Purchase power level copied from the user profile.",
        ),
        FeatureSpec(
            "user_shopping_level",
            GROUP_A,
            "int64",
            "level",
            None,
            "user",
            "userid",
            -1,
            "Shopping level copied from the user profile.",
        ),
        FeatureSpec(
            "user_final_gender_code",
            GROUP_A,
            "int64",
            "category code",
            None,
            "user",
            "userid",
            -1,
            "Gender code copied from the user profile.",
        ),
        FeatureSpec(
            "user_occupation",
            GROUP_A,
            "int64",
            "category code",
            None,
            "user",
            "userid",
            -1,
            "Occupation code copied from the user profile.",
        ),
        FeatureSpec(
            "user_new_user_class_level",
            GROUP_A,
            "int64",
            "level",
            None,
            "user",
            "userid",
            -1,
            "New user class level copied from the user profile.",
        ),
        FeatureSpec(
            "user_cms_segid",
            GROUP_A,
            "int64",
            "category id",
            None,
            "user",
            "userid",
            -1,
            "CMS segment id copied from the user profile.",
        ),
        FeatureSpec(
            "user_cms_group_id",
            GROUP_A,
            "int64",
            "category id",
            None,
            "user",
            "userid",
            -1,
            "CMS group id copied from the user profile.",
        ),
        FeatureSpec(
            "ad_cate_id",
            GROUP_A,
            "int64",
            "category id",
            None,
            "ad",
            "adgroup_id",
            -1,
            "Category id copied from the ad metadata.",
        ),
        FeatureSpec(
            "ad_campaign_id",
            GROUP_A,
            "int64",
            "category id",
            None,
            "ad",
            "adgroup_id",
            -1,
            "Campaign id copied from the ad metadata.",
        ),
        FeatureSpec(
            "ad_customer",
            GROUP_A,
            "int64",
            "category id",
            None,
            "ad",
            "adgroup_id",
            -1,
            "Customer id copied from the ad metadata.",
        ),
        FeatureSpec(
            "ad_brand",
            GROUP_A,
            "int64",
            "category id",
            None,
            "ad",
            "adgroup_id",
            -1,
            "Brand id copied from the ad metadata.",
        ),
        FeatureSpec(
            "ad_price",
            GROUP_A,
            "float64",
            PRICE_UNIT,
            None,
            "ad",
            "adgroup_id",
            -1,
            "Ad price copied from the ad metadata. Missing price is -1.",
        ),
        FeatureSpec(
            "ad_log_price",
            GROUP_A,
            "float64",
            LOG_PRICE_UNIT,
            None,
            "ad",
            "adgroup_id",
            -1,
            (
                "Natural log of (1 + ad_price) when price is present. "
                "Missing price is -1. Never evaluate the log when price is missing."
            ),
        ),
        FeatureSpec(
            "time_hour_of_day",
            GROUP_A,
            "int8",
            "hour (0-23, UTC)",
            None,
            None,
            None,
            None,
            "UTC hour of the impression timestamp: floor((t mod 86400) / 3600).",
        ),
        FeatureSpec(
            "time_day_of_week",
            GROUP_A,
            "int8",
            "weekday (0=Monday, UTC)",
            None,
            None,
            None,
            None,
            "UTC weekday of the impression timestamp, with 0 = Monday.",
        ),
        FeatureSpec(
            "time_is_weekend",
            GROUP_A,
            "int8",
            "boolean flag",
            None,
            None,
            None,
            None,
            "1 when the UTC weekday is Saturday or Sunday, else 0.",
        ),
        FeatureSpec(
            "user_profile_missing",
            GROUP_A,
            "int8",
            "boolean flag",
            None,
            "user",
            "userid",
            0,
            (
                "1 when the user profile lookup failed, else 0. "
                "All user profile lookup fields then use -1."
            ),
        ),
        FeatureSpec(
            "ad_meta_missing",
            GROUP_A,
            "int8",
            "boolean flag",
            None,
            "ad",
            "adgroup_id",
            0,
            (
                "1 when the ad metadata lookup failed, else 0. Ad ids, ad_price, "
                "and ad_log_price then use -1."
            ),
        ),
    ]
    return specs


def _hourly_features() -> list[FeatureSpec]:
    """Return the 12 Group B hourly snapshot features."""
    specs: list[FeatureSpec] = []
    for entity, key in ENTITY_KEYS.items():
        for window_name, window_desc in HOURLY_WINDOWS.items():
            specs.append(
                FeatureSpec(
                    f"{entity}_imp_hourly_{window_name}",
                    GROUP_B,
                    "int64",
                    COUNT_UNIT,
                    window_desc,
                    entity,
                    key,
                    0,
                    (
                        f"Count of {entity} impression events in {window_desc}, "
                        "using only events with timestamp < B(t)."
                    ),
                )
            )
    for target_entity, unique_entity in (("ad", "user"), ("user", "ad")):
        target_key = ENTITY_KEYS[target_entity]
        unique_key = ENTITY_KEYS[unique_entity]
        for window_name, window_desc in HOURLY_WINDOWS.items():
            if target_entity == "ad":
                name = f"ad_unique_users_hourly_{window_name}"
                definition = (
                    f"Distinct users ({unique_key}) seen on this ad in {window_desc}, "
                    "using only events with timestamp < B(t)."
                )
            else:
                name = f"user_unique_ads_hourly_{window_name}"
                definition = (
                    f"Distinct ads ({unique_key}) seen by this user in {window_desc}, "
                    "using only events with timestamp < B(t)."
                )
            specs.append(
                FeatureSpec(
                    name,
                    GROUP_B,
                    "int64",
                    UNIQUE_COUNT_UNIT,
                    window_desc,
                    target_entity,
                    target_key,
                    0,
                    definition,
                )
            )
    specs.extend(
        [
            FeatureSpec(
                "user_seconds_since_last_hourly",
                GROUP_B,
                "float64",
                SECONDS_UNIT,
                "recency relative to B(t)",
                "user",
                "userid",
                None,
                (
                    "B(t) minus the latest user impression timestamp with ts < B(t). "
                    "Null when no such event exists."
                ),
            ),
            FeatureSpec(
                "ad_seconds_since_last_hourly",
                GROUP_B,
                "float64",
                SECONDS_UNIT,
                "recency relative to B(t)",
                "ad",
                "adgroup_id",
                None,
                (
                    "B(t) minus the latest ad impression timestamp with ts < B(t). "
                    "Null when no such event exists."
                ),
            ),
        ]
    )
    return specs


def _realtime_features() -> list[FeatureSpec]:
    """Return the 34 Group C real-time rolling window features."""
    specs: list[FeatureSpec] = []
    for entity, key in ENTITY_KEYS.items():
        for suffix, window_desc in REALTIME_WINDOWS.items():
            width = suffix.removesuffix("s")
            specs.append(
                FeatureSpec(
                    f"{entity}_imp_rt_{suffix}",
                    GROUP_C,
                    "int64",
                    COUNT_UNIT,
                    window_desc,
                    entity,
                    key,
                    0,
                    (
                        f"Count of {entity} impression events in {window_desc}. "
                        "Events with timestamp == t are excluded."
                    ),
                )
            )
            specs.append(
                FeatureSpec(
                    f"{entity}_imp_rate_rt_{suffix}",
                    GROUP_C,
                    "float64",
                    RATE_UNIT,
                    window_desc,
                    entity,
                    key,
                    0.0,
                    (
                        f"Count of {entity} impression events in {window_desc} "
                        f"divided by {width} seconds (events per second)."
                    ),
                )
            )
    for suffix, window_desc in REALTIME_WINDOWS.items():
        for target_entity, unique_key in (
            ("ad", "userid"),
            ("user", "adgroup_id"),
        ):
            target_key = ENTITY_KEYS[target_entity]
            if target_entity == "ad":
                name = f"ad_unique_users_rt_{suffix}"
                definition = (
                    f"Distinct users ({unique_key}) seen on this ad in {window_desc}. "
                    "Events with timestamp == t are excluded."
                )
            else:
                name = f"user_unique_ads_rt_{suffix}"
                definition = (
                    f"Distinct ads ({unique_key}) seen by this user in {window_desc}. "
                    "Events with timestamp == t are excluded."
                )
            specs.append(
                FeatureSpec(
                    name,
                    GROUP_C,
                    "int64",
                    UNIQUE_COUNT_UNIT,
                    window_desc,
                    target_entity,
                    target_key,
                    0,
                    definition,
                )
            )
    specs.extend(
        [
            FeatureSpec(
                "user_seconds_since_last_impression",
                GROUP_C,
                "float64",
                SECONDS_UNIT,
                "all events with ts < t",
                "user",
                "userid",
                None,
                (
                    "t minus the latest user impression timestamp with ts < t. "
                    "Null when no such event exists."
                ),
            ),
            FeatureSpec(
                "ad_seconds_since_last_impression",
                GROUP_C,
                "float64",
                SECONDS_UNIT,
                "all events with ts < t",
                "ad",
                "adgroup_id",
                None,
                (
                    "t minus the latest ad impression timestamp with ts < t. "
                    "Null when no such event exists."
                ),
            ),
        ]
    )
    return specs


def _build_features() -> tuple[FeatureSpec, ...]:
    """Build and validate the full feature contract."""
    features = tuple(_static_features() + _hourly_features() + _realtime_features())
    names = [spec.name for spec in features]
    if len(names) != len(set(names)):
        raise ValueError("Feature schema contains duplicate names.")
    counts = dict.fromkeys(EXPECTED_GROUP_COUNTS, 0)
    for spec in features:
        if spec.group not in counts:
            raise ValueError(f"Unknown feature group: {spec.group}")
        counts[spec.group] += 1
    if counts != EXPECTED_GROUP_COUNTS:
        raise ValueError(
            f"Feature group counts {counts} do not match expected {EXPECTED_GROUP_COUNTS}."
        )
    if len(features) != EXPECTED_TOTAL_FEATURES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_FEATURES} features, got {len(features)}.")
    return features


FEATURES: tuple[FeatureSpec, ...] = _build_features()
FEATURE_BY_NAME: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURES}


def feature_names(group: str | None = None) -> tuple[str, ...]:
    """Return feature names, optionally filtered by group."""
    if group is None:
        return tuple(spec.name for spec in FEATURES)
    if group not in EXPECTED_GROUP_COUNTS:
        raise ValueError(f"Unknown feature group: {group}")
    return tuple(spec.name for spec in FEATURES if spec.group == group)


def feature_spec(name: str) -> FeatureSpec:
    """Return the contract for one feature name."""
    try:
        return FEATURE_BY_NAME[name]
    except KeyError as exc:
        raise KeyError(f"Unknown feature: {name}") from exc


def features_in_group(group: str) -> tuple[FeatureSpec, ...]:
    """Return all feature contracts in one group."""
    if group not in EXPECTED_GROUP_COUNTS:
        raise ValueError(f"Unknown feature group: {group}")
    return tuple(spec for spec in FEATURES if spec.group == group)
