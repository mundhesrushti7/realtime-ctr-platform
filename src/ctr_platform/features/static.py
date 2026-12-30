"""Static (request-time) feature engineering for Level 2.

Builds the 19 approved Group A features from one impression table and two
static lookup tables:

- user profile lookup on ``userid``
- ad metadata lookup on ``adgroup_id``

The function returns one row per input impression, keeps the input row order
and index, and never uses click labels or any other future information.
"""

from math import log1p

import numpy as np
import pandas as pd

from ctr_platform.features.schema import GROUP_A, feature_names
from ctr_platform.features.time_utils import (
    day_of_week_utc,
    hour_of_day_utc,
    is_weekend_utc,
)

STATIC_FEATURE_COLUMNS: tuple[str, ...] = feature_names(GROUP_A)

IMPRESSION_REQUIRED_COLUMNS: tuple[str, ...] = ("userid", "adgroup_id", "timestamp")

USER_FEATURE_TO_SOURCE: dict[str, str] = {
    "user_age_level": "age_level",
    "user_pvalue_level": "pvalue_level",
    "user_shopping_level": "shopping_level",
    "user_final_gender_code": "final_gender_code",
    "user_occupation": "occupation",
    "user_new_user_class_level": "new_user_class_level",
    "user_cms_segid": "cms_segid",
    "user_cms_group_id": "cms_group_id",
}

AD_FEATURE_TO_SOURCE: dict[str, str] = {
    "ad_cate_id": "cate_id",
    "ad_campaign_id": "campaign_id",
    "ad_customer": "customer",
    "ad_brand": "brand",
    "ad_price": "price",
}

MISSING_INT_DEFAULT = -1
MISSING_PRICE_DEFAULT = -1.0


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...], table_name: str) -> None:
    """Raise a clear error when a required column is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _require_unique_keys(df: pd.DataFrame, key: str, table_name: str) -> None:
    """Reject null or duplicate lookup keys before merging."""
    if df[key].isna().any():
        raise ValueError(f"Null {key} values in {table_name}")
    if df[key].duplicated().any():
        raise ValueError(f"Duplicate {key} values in {table_name}")


def _build_user_lookup(users: pd.DataFrame) -> pd.DataFrame:
    """Select and rename the eight user profile fields plus a lookup marker."""
    _require_columns(users, ("userid", *USER_FEATURE_TO_SOURCE.values()), "user profile lookup")
    _require_unique_keys(users, "userid", "user profile lookup")

    lookup = users[["userid", *USER_FEATURE_TO_SOURCE.values()]].rename(
        columns={source: feature for feature, source in USER_FEATURE_TO_SOURCE.items()}
    )
    lookup = lookup.copy()
    lookup["_user_found"] = 1
    return lookup


def _build_ad_lookup(ads: pd.DataFrame) -> pd.DataFrame:
    """Select and rename the ad metadata fields plus a lookup marker."""
    _require_columns(ads, ("adgroup_id", *AD_FEATURE_TO_SOURCE.values()), "ad metadata lookup")
    _require_unique_keys(ads, "adgroup_id", "ad metadata lookup")

    lookup = ads[["adgroup_id", *AD_FEATURE_TO_SOURCE.values()]].rename(
        columns={source: feature for feature, source in AD_FEATURE_TO_SOURCE.items()}
    )
    lookup = lookup.copy()
    lookup["_ad_found"] = 1
    return lookup


def build_static_features(
    impressions: pd.DataFrame,
    users: pd.DataFrame,
    ads: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 19 Group A static features.

    Args:
        impressions: Impression rows with ``userid``, ``adgroup_id``, and
            ``timestamp``. Other columns, such as click labels, are ignored.
        users: User profile lookup keyed by unique ``userid``.
        ads: Ad metadata lookup keyed by unique ``adgroup_id``.

    Returns:
        DataFrame with exactly the 19 schema-defined Group A feature columns.
        Row count, row order, and index match ``impressions``.

    Raises:
        ValueError: If required columns are missing or lookup keys are not
            unique.
        TypeError: If an impression timestamp is not an integer.
        ValueError: If an impression timestamp is negative.
    """
    _require_columns(impressions, IMPRESSION_REQUIRED_COLUMNS, "impressions")
    _require_columns(users, ("userid",), "user profile lookup")
    _require_columns(ads, ("adgroup_id",), "ad metadata lookup")

    original_index = impressions.index
    base = impressions[["userid", "adgroup_id", "timestamp"]].copy()

    user_lookup = _build_user_lookup(users)
    ad_lookup = _build_ad_lookup(ads)

    merged = base.merge(user_lookup, on="userid", how="left", validate="many_to_one")
    merged = merged.merge(ad_lookup, on="adgroup_id", how="left", validate="many_to_one")

    if len(merged) != len(impressions):
        raise RuntimeError(
            "Static feature lookup changed the impression row count. Check lookup key uniqueness."
        )

    merged.index = original_index
    user_missing = merged["_user_found"].isna()
    ad_missing = merged["_ad_found"].isna()

    features: dict[str, object] = {}

    # User profile fields: fill missing lookup results with -1.
    for feature in USER_FEATURE_TO_SOURCE:
        features[feature] = merged[feature].fillna(MISSING_INT_DEFAULT).astype("int64").to_numpy()

    # Ad metadata fields: fill missing lookup results with -1.
    for feature in ("ad_cate_id", "ad_campaign_id", "ad_customer", "ad_brand"):
        features[feature] = merged[feature].fillna(MISSING_INT_DEFAULT).astype("int64").to_numpy()

    # Price and log price: only valid, non-sentinel prices get a logarithm.
    raw_price = merged["ad_price"]
    valid_price = raw_price.notna() & (raw_price >= 0)
    ad_price = raw_price.where(valid_price, MISSING_PRICE_DEFAULT).astype("float64").to_numpy()
    log_price = np.full(len(merged), MISSING_PRICE_DEFAULT, dtype=np.float64)
    for position in np.flatnonzero(valid_price.to_numpy()):
        log_price[position] = log1p(float(ad_price[position]))
    features["ad_price"] = ad_price
    features["ad_log_price"] = log_price

    # UTC time features. The time utilities validate every timestamp.
    timestamps = merged["timestamp"].tolist()
    features["time_hour_of_day"] = np.array(
        [hour_of_day_utc(ts) for ts in timestamps], dtype=np.int8
    )
    features["time_day_of_week"] = np.array(
        [day_of_week_utc(ts) for ts in timestamps], dtype=np.int8
    )
    features["time_is_weekend"] = np.array([is_weekend_utc(ts) for ts in timestamps], dtype=np.int8)

    # Missing indicators: 1 when the lookup failed, else 0.
    features["user_profile_missing"] = user_missing.astype("int8").to_numpy()
    features["ad_meta_missing"] = ad_missing.astype("int8").to_numpy()

    result = pd.DataFrame(features, index=original_index)
    return result.loc[:, list(STATIC_FEATURE_COLUMNS)]
