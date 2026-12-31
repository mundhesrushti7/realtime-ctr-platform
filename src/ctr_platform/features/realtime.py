"""Real-time rolling exposure feature engineering for Level 2.

Builds the 34 approved Group C features from one impression table and the
ad metadata lookup:

- user, ad, and category impression counts for rolling windows of 10, 60,
  300, and 3600 seconds
- user, ad, and category exposure rates for the same windows
- distinct users per ad and distinct ads per user for the same windows
- user and ad recency based on all prior history

For an impression at timestamp ``t``, each window of width ``W`` uses the
half-open interval ``[t - W, t)``. Events at ``t - W`` are included. Events at
``t`` and future events are excluded. Rows that share one timestamp calculate
features from the same prior state, and the whole timestamp group is added to
history only after all its rows are calculated. No click label is used.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ctr_platform.features.schema import GROUP_C, feature_names, feature_spec
from ctr_platform.features.time_utils import REALTIME_WINDOWS, validate_timestamp

REALTIME_FEATURE_COLUMNS: tuple[str, ...] = feature_names(GROUP_C)

IMPRESSION_REQUIRED_COLUMNS: tuple[str, ...] = ("userid", "adgroup_id", "timestamp")
USER_REQUIRED_COLUMNS: tuple[str, ...] = ("userid",)
AD_REQUIRED_COLUMNS: tuple[str, ...] = ("adgroup_id", "cate_id")

MISSING_CATE_DEFAULT = -1

_Event = tuple[int, object | None, object | None, int]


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


def _decrement(counter: Counter, key: object) -> None:
    """Decrease one counter entry and remove it when it reaches zero."""
    remaining = counter[key] - 1
    if remaining == 0:
        del counter[key]
    else:
        counter[key] = remaining


def _empty_feature_arrays(row_count: int) -> dict[str, np.ndarray]:
    """Create schema-typed output arrays with schema defaults."""
    arrays: dict[str, np.ndarray] = {}
    for name in REALTIME_FEATURE_COLUMNS:
        spec = feature_spec(name)
        dtype = np.dtype(spec.dtype)
        if spec.default is None:
            arrays[name] = np.full(row_count, np.nan, dtype=dtype)
        else:
            arrays[name] = np.zeros(row_count, dtype=dtype)
    return arrays


@dataclass
class _WindowState:
    """Sliding-window counters for one real-time window width."""

    width: int
    events: deque[_Event] = field(default_factory=deque)
    user_counts: Counter = field(default_factory=Counter)
    ad_counts: Counter = field(default_factory=Counter)
    cate_counts: Counter = field(default_factory=Counter)
    ad_user_counts: Counter = field(default_factory=Counter)
    user_ad_counts: Counter = field(default_factory=Counter)
    ad_unique_users: Counter = field(default_factory=Counter)
    user_unique_ads: Counter = field(default_factory=Counter)

    def add_event(self, event: _Event) -> None:
        """Add one event to the window state."""
        _, userid, adgroup_id, cate_id = event
        self.events.append(event)
        self.cate_counts[cate_id] += 1

        if userid is not None:
            self.user_counts[userid] += 1
        if adgroup_id is not None:
            self.ad_counts[adgroup_id] += 1

        if userid is not None and adgroup_id is not None:
            ad_user_key = (adgroup_id, userid)
            self.ad_user_counts[ad_user_key] += 1
            if self.ad_user_counts[ad_user_key] == 1:
                self.ad_unique_users[adgroup_id] += 1

            user_ad_key = (userid, adgroup_id)
            self.user_ad_counts[user_ad_key] += 1
            if self.user_ad_counts[user_ad_key] == 1:
                self.user_unique_ads[userid] += 1

    def expire(self, cutoff: int) -> None:
        """Remove events with timestamp strictly less than the cutoff."""
        while self.events and self.events[0][0] < cutoff:
            self._remove_event(self.events.popleft())

    def _remove_event(self, event: _Event) -> None:
        """Remove one expired event from all counters."""
        _, userid, adgroup_id, cate_id = event
        _decrement(self.cate_counts, cate_id)

        if userid is not None:
            _decrement(self.user_counts, userid)
        if adgroup_id is not None:
            _decrement(self.ad_counts, adgroup_id)

        if userid is not None and adgroup_id is not None:
            ad_user_key = (adgroup_id, userid)
            _decrement(self.ad_user_counts, ad_user_key)
            if ad_user_key not in self.ad_user_counts:
                _decrement(self.ad_unique_users, adgroup_id)

            user_ad_key = (userid, adgroup_id)
            _decrement(self.user_ad_counts, user_ad_key)
            if user_ad_key not in self.user_ad_counts:
                _decrement(self.user_unique_ads, userid)


def build_realtime_features(
    impressions: pd.DataFrame,
    users: pd.DataFrame,
    ads: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 34 Group C real-time exposure features.

    Args:
        impressions: Impression rows with ``userid``, ``adgroup_id``, and
            ``timestamp``. Other columns, such as click labels, are ignored.
        users: User profile lookup keyed by unique, non-null ``userid``. Only
            key validation is needed because real-time features use the
            impression-level ``userid`` directly.
        ads: Ad metadata lookup keyed by unique, non-null ``adgroup_id`` and
            containing ``cate_id``.

    Returns:
        DataFrame with exactly the 34 schema-defined Group C feature columns.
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
            "Real-time feature lookup changed the impression row count. "
            "Check lookup key uniqueness."
        )
    merged = merged.sort_values("_row_position", kind="mergesort")
    merged.index = original_index

    timestamps = [validate_timestamp(ts) for ts in impressions["timestamp"].tolist()]
    userids = [None if pd.isna(value) else value for value in merged["userid"].tolist()]
    adgroup_ids = [None if pd.isna(value) else value for value in merged["adgroup_id"].tolist()]
    cate_ids = merged["cate_id"].fillna(MISSING_CATE_DEFAULT).astype("int64").tolist()

    arrays = _empty_feature_arrays(row_count)

    positions_by_timestamp: defaultdict[int, list[int]] = defaultdict(list)
    for position, ts in enumerate(timestamps):
        positions_by_timestamp[ts].append(position)

    states = {suffix: _WindowState(width) for suffix, width in REALTIME_WINDOWS.items()}
    last_user_ts: dict[object, int] = {}
    last_ad_ts: dict[object, int] = {}

    for timestamp in sorted(positions_by_timestamp):
        positions = positions_by_timestamp[timestamp]

        # Expire old events first. An event at exactly t - W stays in the window.
        for state in states.values():
            state.expire(timestamp - state.width)

        # Calculate all rows at this timestamp before adding any of them.
        for position in positions:
            userid = userids[position]
            adgroup_id = adgroup_ids[position]
            cate_id = cate_ids[position]

            for suffix, state in states.items():
                user_count = state.user_counts.get(userid, 0) if userid is not None else 0
                ad_count = state.ad_counts.get(adgroup_id, 0) if adgroup_id is not None else 0
                cate_count = state.cate_counts.get(cate_id, 0)

                ad_unique_users = (
                    state.ad_unique_users.get(adgroup_id, 0) if adgroup_id is not None else 0
                )
                user_unique_ads = state.user_unique_ads.get(userid, 0) if userid is not None else 0

                arrays[f"user_imp_rt_{suffix}"][position] = user_count
                arrays[f"user_imp_rate_rt_{suffix}"][position] = user_count / state.width
                arrays[f"ad_imp_rt_{suffix}"][position] = ad_count
                arrays[f"ad_imp_rate_rt_{suffix}"][position] = ad_count / state.width
                arrays[f"cate_imp_rt_{suffix}"][position] = cate_count
                arrays[f"cate_imp_rate_rt_{suffix}"][position] = cate_count / state.width
                arrays[f"ad_unique_users_rt_{suffix}"][position] = ad_unique_users
                arrays[f"user_unique_ads_rt_{suffix}"][position] = user_unique_ads

            if userid is not None and userid in last_user_ts:
                arrays["user_seconds_since_last_impression"][position] = float(
                    timestamp - last_user_ts[userid]
                )
            if adgroup_id is not None and adgroup_id in last_ad_ts:
                arrays["ad_seconds_since_last_impression"][position] = float(
                    timestamp - last_ad_ts[adgroup_id]
                )

        # Add the whole timestamp group to history after all its rows are done.
        for position in positions:
            userid = userids[position]
            adgroup_id = adgroup_ids[position]
            event = (timestamp, userid, adgroup_id, cate_ids[position])
            for state in states.values():
                state.add_event(event)
            if userid is not None:
                last_user_ts[userid] = timestamp
            if adgroup_id is not None:
                last_ad_ts[adgroup_id] = timestamp

    return pd.DataFrame(
        {name: arrays[name] for name in REALTIME_FEATURE_COLUMNS},
        index=original_index,
    ).loc[:, list(REALTIME_FEATURE_COLUMNS)]
