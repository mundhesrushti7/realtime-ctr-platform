"""Temporal exposure-count calculation for Stage 2.5 synthetic generation.

For an entity ``e`` and window width ``W``, the historical exposure count is:

``C_e(t, W) = count(key_i = e and t - W <= timestamp_i < t)``

The temporal effect is:

``Delta = -BETA_USER * ln(1 + C_user(t, W_USER))
          + BETA_AD * ln(1 + C_ad(t, W_AD))
          - BETA_CATE * ln(1 + C_cate(t, W_CATE))``

Counts use historical impression exposures only. Click labels and other
click-derived columns are never read. Rows that share a timestamp calculate
from the same prior state, and the whole timestamp group is added to history
only after every row at that timestamp is calculated.
"""

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ctr_platform.features.time_utils import validate_timestamp

W_USER = 300
W_AD = 60
W_CATE = 300

BETA_USER = 0.25
BETA_AD = 0.15
BETA_CATE = 0.10

IMPRESSION_REQUIRED_COLUMNS: tuple[str, ...] = ("userid", "adgroup_id", "timestamp")
AD_REQUIRED_COLUMNS: tuple[str, ...] = ("adgroup_id", "cate_id")

_Event = tuple[int, object | None, object | None, int]


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...], table_name: str) -> None:
    """Raise a clear error when a required column is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _require_non_null(df: pd.DataFrame, column: str, table_name: str) -> None:
    """Reject null values in a required column."""
    if df[column].isna().any():
        raise ValueError(f"Null {column} values in {table_name}")


def _require_unique_keys(df: pd.DataFrame, key: str, table_name: str) -> None:
    """Reject null or duplicate lookup keys before merging."""
    _require_non_null(df, key, table_name)
    if df[key].duplicated().any():
        raise ValueError(f"Duplicate {key} values in {table_name}")


def _decrement(counter: Counter, key: object) -> None:
    """Decrease one counter entry and remove it when it reaches zero."""
    remaining = counter[key] - 1
    if remaining == 0:
        del counter[key]
    else:
        counter[key] = remaining


@dataclass
class _WindowState:
    """Sliding-window exposure counters for one temporal window width."""

    width: int
    events: deque[_Event] = field(default_factory=deque)
    user_counts: Counter = field(default_factory=Counter)
    ad_counts: Counter = field(default_factory=Counter)
    cate_counts: Counter = field(default_factory=Counter)

    def add_event(self, event: _Event) -> None:
        """Add one historical exposure to the window state."""
        _, userid, adgroup_id, cate_id = event
        self.events.append(event)
        self.cate_counts[cate_id] += 1
        if userid is not None:
            self.user_counts[userid] += 1
        if adgroup_id is not None:
            self.ad_counts[adgroup_id] += 1

    def expire(self, cutoff: int) -> None:
        """Remove events with timestamp strictly less than the cutoff."""
        while self.events and self.events[0][0] < cutoff:
            self._remove_event(self.events.popleft())

    def _remove_event(self, event: _Event) -> None:
        """Remove one expired exposure from all counters."""
        _, userid, adgroup_id, cate_id = event
        _decrement(self.cate_counts, cate_id)
        if userid is not None:
            _decrement(self.user_counts, userid)
        if adgroup_id is not None:
            _decrement(self.ad_counts, adgroup_id)


def compute_temporal_delta(impressions: pd.DataFrame, ads: pd.DataFrame) -> np.ndarray:
    """Compute the finalized temporal logit effect for each impression.

    Args:
        impressions: Impression rows with ``userid``, ``adgroup_id``, and
            ``timestamp``. Other columns, including click labels, are ignored.
        ads: Ad metadata lookup keyed by unique, non-null ``adgroup_id`` and
            containing ``cate_id``.

    Returns:
        One-dimensional ``float64`` array with one Delta value per impression,
        aligned to the original input row order.

    Raises:
        ValueError: If required columns are missing, impression identifiers are
            null, impression ``adgroup_id`` values are absent from the ad
            lookup, ad keys or category IDs are null, ad keys are duplicate,
            or an impression timestamp is negative.
        TypeError: If an impression timestamp is not an integer.
    """
    _require_columns(impressions, IMPRESSION_REQUIRED_COLUMNS, "impressions")
    _require_columns(ads, AD_REQUIRED_COLUMNS, "ad metadata lookup")
    _require_unique_keys(ads, "adgroup_id", "ad metadata lookup")
    _require_non_null(ads, "cate_id", "ad metadata lookup")

    row_count = len(impressions)
    if row_count == 0:
        return np.empty(0, dtype=np.float64)

    _require_non_null(impressions, "userid", "impressions")
    _require_non_null(impressions, "adgroup_id", "impressions")

    unknown = (
        impressions.loc[~impressions["adgroup_id"].isin(ads["adgroup_id"]), "adgroup_id"]
        .unique()
        .tolist()
    )
    if unknown:
        raise ValueError(
            f"Unknown adgroup_id values in impressions (not in ad metadata lookup): {unknown}"
        )

    base = impressions[["userid", "adgroup_id", "timestamp"]].copy()
    base["_row_position"] = np.arange(row_count, dtype=np.int64)
    ad_lookup = ads[["adgroup_id", "cate_id"]].copy()
    merged = base.merge(ad_lookup, on="adgroup_id", how="left", validate="many_to_one")
    if len(merged) != row_count:
        raise RuntimeError(
            "Temporal lookup changed the impression row count. Check lookup key uniqueness."
        )
    merged = merged.sort_values("_row_position", kind="mergesort")

    timestamps = [validate_timestamp(ts) for ts in impressions["timestamp"].tolist()]
    userids = merged["userid"].tolist()
    adgroup_ids = merged["adgroup_id"].tolist()
    cate_ids = merged["cate_id"].tolist()

    positions_by_timestamp: defaultdict[int, list[int]] = defaultdict(list)
    for position, ts in enumerate(timestamps):
        positions_by_timestamp[ts].append(position)

    states = {
        "user": _WindowState(W_USER),
        "ad": _WindowState(W_AD),
        "cate": _WindowState(W_CATE),
    }
    delta = np.zeros(row_count, dtype=np.float64)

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

            user_count = states["user"].user_counts.get(userid, 0) if userid is not None else 0
            ad_count = states["ad"].ad_counts.get(adgroup_id, 0) if adgroup_id is not None else 0
            cate_count = states["cate"].cate_counts.get(cate_id, 0)

            delta[position] = (
                -BETA_USER * math.log1p(user_count)
                + BETA_AD * math.log1p(ad_count)
                - BETA_CATE * math.log1p(cate_count)
            )

        # Add the whole timestamp group to history after all its rows are done.
        for position in positions:
            event = (timestamp, userids[position], adgroup_ids[position], cate_ids[position])
            for state in states.values():
                state.add_event(event)

    return delta
