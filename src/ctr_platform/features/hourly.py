"""Hourly exposure feature engineering for Level 2.

Builds the 12 approved Group B features from one impression table and the
ad metadata lookup:

- user, ad, and category impression counts for the previous 1 and 24 hours
- distinct users per ad and distinct ads per user for the same windows
- user and ad recency relative to the start of the current hour

For an impression at timestamp ``t``, ``B(t) = floor(t / 3600) * 3600``.
The 1-hour window is ``[B(t) - 3600, B(t))`` and the 24-hour window is
``[B(t) - 86400, B(t))``. Events in the current hour, including events with
timestamp equal to ``B(t)``, never contribute to any row in that hour.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctr_platform.features.schema import GROUP_B, feature_names
from ctr_platform.features.time_utils import (
    HOUR_SECONDS,
    hourly_bucket,
    validate_timestamp,
)

HOURLY_FEATURE_COLUMNS: tuple[str, ...] = feature_names(GROUP_B)

IMPRESSION_REQUIRED_COLUMNS: tuple[str, ...] = ("userid", "adgroup_id", "timestamp")
USER_REQUIRED_COLUMNS: tuple[str, ...] = ("userid",)
AD_REQUIRED_COLUMNS: tuple[str, ...] = ("adgroup_id", "cate_id")

MISSING_CATE_DEFAULT = -1

RECENCY_COLUMNS: tuple[str, ...] = (
    "user_seconds_since_last_hourly",
    "ad_seconds_since_last_hourly",
)


@dataclass
class _BucketSummary:
    """Per-bucket aggregates used to build later hourly snapshots."""

    user_counts: Counter
    ad_counts: Counter
    cate_counts: Counter
    ad_users: dict[object, set[object]]
    user_ads: dict[object, set[object]]
    user_last_ts: dict[object, int]
    ad_last_ts: dict[object, int]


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


def _summarize_bucket(
    positions: list[int],
    timestamps: list[int],
    userids: list[object],
    adgroup_ids: list[object],
    cate_ids: list[int],
) -> _BucketSummary:
    """Aggregate one hour bucket for later window and recency lookups."""
    user_counts: Counter = Counter()
    ad_counts: Counter = Counter()
    cate_counts: Counter = Counter()
    ad_users: defaultdict[object, set[object]] = defaultdict(set)
    user_ads: defaultdict[object, set[object]] = defaultdict(set)
    user_last_ts: dict[object, int] = {}
    ad_last_ts: dict[object, int] = {}

    for position in positions:
        ts = timestamps[position]
        userid = userids[position]
        adgroup_id = adgroup_ids[position]
        cate_id = cate_ids[position]

        cate_counts[cate_id] += 1

        if userid is not None:
            user_counts[userid] += 1
            if userid not in user_last_ts or ts > user_last_ts[userid]:
                user_last_ts[userid] = ts

        if adgroup_id is not None:
            ad_counts[adgroup_id] += 1
            if adgroup_id not in ad_last_ts or ts > ad_last_ts[adgroup_id]:
                ad_last_ts[adgroup_id] = ts

        if userid is not None and adgroup_id is not None:
            ad_users[adgroup_id].add(userid)
            user_ads[userid].add(adgroup_id)

    return _BucketSummary(
        user_counts=user_counts,
        ad_counts=ad_counts,
        cate_counts=cate_counts,
        ad_users=dict(ad_users),
        user_ads=dict(user_ads),
        user_last_ts=user_last_ts,
        ad_last_ts=ad_last_ts,
    )


def _history_stats(
    prior_summaries: list[_BucketSummary | None],
    current_users: set[object],
    current_ads: set[object],
    current_cates: set[int],
) -> tuple[
    dict[object, int],
    dict[object, int],
    dict[int, int],
    dict[object, set[object]],
    dict[object, set[object]],
]:
    """Combine prior bucket summaries for keys present in the current bucket."""
    user_counts = dict.fromkeys(current_users, 0)
    ad_counts = dict.fromkeys(current_ads, 0)
    cate_counts = dict.fromkeys(current_cates, 0)
    ad_users: dict[object, set[object]] = {ad: set() for ad in current_ads}
    user_ads: dict[object, set[object]] = {user: set() for user in current_users}

    for summary in prior_summaries:
        if summary is None:
            continue
        for user in current_users:
            user_counts[user] += summary.user_counts.get(user, 0)
            users_for_ad = summary.user_ads.get(user)
            if users_for_ad:
                user_ads[user].update(users_for_ad)
        for ad in current_ads:
            ad_counts[ad] += summary.ad_counts.get(ad, 0)
            users = summary.ad_users.get(ad)
            if users:
                ad_users[ad].update(users)
        for cate in current_cates:
            cate_counts[cate] += summary.cate_counts.get(cate, 0)

    return user_counts, ad_counts, cate_counts, ad_users, user_ads


def build_hourly_features(
    impressions: pd.DataFrame,
    users: pd.DataFrame,
    ads: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 12 Group B hourly exposure features.

    Args:
        impressions: Impression rows with ``userid``, ``adgroup_id``, and
            ``timestamp``. Other columns, such as click labels, are ignored.
        users: User profile lookup keyed by unique, non-null ``userid``. Only
            key validation is needed because hourly features use the
            impression-level ``userid`` directly.
        ads: Ad metadata lookup keyed by unique, non-null ``adgroup_id`` and
            containing ``cate_id``.

    Returns:
        DataFrame with exactly the 12 schema-defined Group B feature columns.
        Row count, row order, and index match ``impressions``.

    Raises:
        ValueError: If required columns are missing, lookup keys are null or
            duplicate, or an impression timestamp is negative.
        TypeError: If an impression timestamp is not an integer.
    """
    _require_columns(impressions, IMPRESSION_REQUIRED_COLUMNS, "impressions")
    _require_columns(users, USER_REQUIRED_COLUMNS, "user profile lookup")
    _require_columns(ads, AD_REQUIRED_COLUMNS, "ad metadata lookup")

    _require_unique_keys(users, "userid", "user profile lookup")
    _require_unique_keys(ads, "adgroup_id", "ad metadata lookup")

    original_index = impressions.index
    row_count = len(impressions)

    base = impressions[["userid", "adgroup_id", "timestamp"]].copy()
    base["_row_position"] = np.arange(row_count, dtype=np.int64)
    ad_lookup = ads[["adgroup_id", "cate_id"]].copy()
    merged = base.merge(ad_lookup, on="adgroup_id", how="left", validate="many_to_one")
    if len(merged) != row_count:
        raise RuntimeError(
            "Hourly feature lookup changed the impression row count. Check lookup key uniqueness."
        )
    merged = merged.sort_values("_row_position", kind="mergesort")
    merged.index = original_index

    timestamps = [validate_timestamp(ts) for ts in impressions["timestamp"].tolist()]
    buckets = [hourly_bucket(ts) for ts in timestamps]
    userids = [None if pd.isna(value) else value for value in merged["userid"].tolist()]
    adgroup_ids = [None if pd.isna(value) else value for value in merged["adgroup_id"].tolist()]
    cate_ids = merged["cate_id"].fillna(MISSING_CATE_DEFAULT).astype("int64").tolist()

    arrays: dict[str, np.ndarray] = {}
    for name in HOURLY_FEATURE_COLUMNS:
        if name in RECENCY_COLUMNS:
            arrays[name] = np.full(row_count, np.nan, dtype=np.float64)
        else:
            arrays[name] = np.zeros(row_count, dtype=np.int64)

    positions_by_bucket: defaultdict[int, list[int]] = defaultdict(list)
    for position, bucket in enumerate(buckets):
        positions_by_bucket[bucket].append(position)

    ordered_buckets = sorted(positions_by_bucket)
    summaries = {
        bucket: _summarize_bucket(
            positions_by_bucket[bucket],
            timestamps,
            userids,
            adgroup_ids,
            cate_ids,
        )
        for bucket in ordered_buckets
    }

    last_user_ts: dict[object, int] = {}
    last_ad_ts: dict[object, int] = {}

    for bucket in ordered_buckets:
        positions = positions_by_bucket[bucket]
        current_users = {userids[p] for p in positions if userids[p] is not None}
        current_ads = {adgroup_ids[p] for p in positions if adgroup_ids[p] is not None}
        current_cates = {cate_ids[p] for p in positions}

        prior_summaries = [summaries.get(bucket - step * HOUR_SECONDS) for step in range(1, 25)]
        prior_1h = prior_summaries[0]
        stats_1h = _history_stats(
            [prior_1h] if prior_1h is not None else [],
            current_users,
            current_ads,
            current_cates,
        )
        stats_24h = _history_stats(
            prior_summaries,
            current_users,
            current_ads,
            current_cates,
        )
        user_counts_1h, ad_counts_1h, cate_counts_1h, ad_users_1h, user_ads_1h = stats_1h
        (
            user_counts_24h,
            ad_counts_24h,
            cate_counts_24h,
            ad_users_24h,
            user_ads_24h,
        ) = stats_24h

        for position in positions:
            userid = userids[position]
            adgroup_id = adgroup_ids[position]
            cate_id = cate_ids[position]

            if userid is not None:
                arrays["user_imp_hourly_1h"][position] = user_counts_1h[userid]
                arrays["user_imp_hourly_24h"][position] = user_counts_24h[userid]
                arrays["user_unique_ads_hourly_1h"][position] = len(user_ads_1h[userid])
                arrays["user_unique_ads_hourly_24h"][position] = len(user_ads_24h[userid])
                if userid in last_user_ts:
                    arrays["user_seconds_since_last_hourly"][position] = float(
                        bucket - last_user_ts[userid]
                    )

            if adgroup_id is not None:
                arrays["ad_imp_hourly_1h"][position] = ad_counts_1h[adgroup_id]
                arrays["ad_imp_hourly_24h"][position] = ad_counts_24h[adgroup_id]
                arrays["ad_unique_users_hourly_1h"][position] = len(ad_users_1h[adgroup_id])
                arrays["ad_unique_users_hourly_24h"][position] = len(ad_users_24h[adgroup_id])
                if adgroup_id in last_ad_ts:
                    arrays["ad_seconds_since_last_hourly"][position] = float(
                        bucket - last_ad_ts[adgroup_id]
                    )

            arrays["cate_imp_hourly_1h"][position] = cate_counts_1h[cate_id]
            arrays["cate_imp_hourly_24h"][position] = cate_counts_24h[cate_id]

        summary = summaries[bucket]
        for userid, ts in summary.user_last_ts.items():
            if userid not in last_user_ts or ts > last_user_ts[userid]:
                last_user_ts[userid] = ts
        for adgroup_id, ts in summary.ad_last_ts.items():
            if adgroup_id not in last_ad_ts or ts > last_ad_ts[adgroup_id]:
                last_ad_ts[adgroup_id] = ts

    result = pd.DataFrame(
        {name: arrays[name] for name in HOURLY_FEATURE_COLUMNS},
        index=original_index,
    )
    return result.loc[:, list(HOURLY_FEATURE_COLUMNS)]
