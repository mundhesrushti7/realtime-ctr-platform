# Level 2 — Feature Engineering Contracts (Stage 2.0)

This document defines the Stage 2.0 contracts: feature schema, time utilities,
and chronological splits. It also documents the Stage 2.1 static features.
Hourly features, real-time features, the unified builder, and the temporal
generator are implemented in later stages.

## 1. Feature schema contract

The schema in `src/ctr_platform/features/schema.py` defines exactly **65 features**:

| Group | Meaning | Count |
|---|---|---|
| Group A (`A_static`) | Static request-time features | 19 |
| Group B (`B_hourly`) | Hourly snapshot features | 12 |
| Group C (`C_realtime`) | Rolling real-time features | 34 |
| **Total** | | **65** |

Every feature has metadata: name, group, data type, unit, window, entity and key,
default value, and definition.

### Group A — Static (19)

- 8 user profile features: `user_age_level`, `user_pvalue_level`,
  `user_shopping_level`, `user_final_gender_code`, `user_occupation`,
  `user_new_user_class_level`, `user_cms_segid`, `user_cms_group_id`.
- 4 ad metadata features: `ad_cate_id`, `ad_campaign_id`, `ad_customer`, `ad_brand`.
- 2 price features: `ad_price`, `ad_log_price`.
- 3 time features: `time_hour_of_day`, `time_day_of_week`, `time_is_weekend` (UTC).
- 2 missing-data flags: `user_profile_missing`, `ad_meta_missing`.

Defaults for missing data:
- When the user profile lookup fails, all user profile fields use `-1`, and
  `user_profile_missing = 1`.
- Missing ad metadata: `ad_price = -1`, `ad_log_price = -1`,
  `ad_meta_missing = 1`, and ad id fields use `-1`.
- Never evaluate `ln(1 + ad_price)` when price is missing.
- `ad_price` unit is **dataset-native synthetic price units**, not currency.
- `ad_log_price` is dimensionless: natural log of 1 plus the dataset-native
  synthetic price value.

Time features always exist because they depend only on the impression timestamp.

### Group B — Hourly snapshots (12)

`B(t) = floor(t / 3600) * 3600`.

- `last_1h = [B(t) - 3600, B(t))`
- `last_24h = [B(t) - 86400, B(t))`

Features: 3 entities (`user`, `ad`, `cate`; keys `userid`, `adgroup_id`,
`cate_id`) × 2 windows = 6 impression count features; 2 unique-count types
(`ad_unique_users_hourly_*`, `user_unique_ads_hourly_*`) × 2 windows = 4;
2 recency features (`user_seconds_since_last_hourly`,
`ad_seconds_since_last_hourly`) measured relative to `B(t)`. Total = 12.

All rows in one hour share one snapshot.
- Snapshot cutoff lag: `B(t)` is 0 to less than 3600 seconds before `t`.
- Oldest included event: for `last_1h`, almost 7200 seconds before `t`; for
  `last_24h`, almost 90000 seconds before `t`.

### Group C — Real-time rolling windows (34)

Windows `W ∈ {10, 60, 300, 3600}` seconds; interval `[t - W, t)`. Events with
timestamp equal to `t` are excluded. Entity keys are `userid`, `adgroup_id`,
`cate_id`.

Features:
- `{entity}_imp_rt_{W}`: 3 entities × 4 windows = 12.
- `{entity}_imp_rate_rt_{W}`: 3 entities × 4 windows = 12 (count / W, events per second).
- `ad_unique_users_rt_{W}`: 4.
- `user_unique_ads_rt_{W}`: 4.
- `user_seconds_since_last_impression`, `ad_seconds_since_last_impression`: 2.

Total = 34. Category unique counts are excluded.

### Defaults

- Impression counts, unique counts, and hourly counts: `0`.
- Rates: `0.0`.
- Recency features: `null` when no prior event exists.
- All counts and unique counts use only impression exposure events. No click
  label is used in any feature.

## 2. Time utilities

`src/ctr_platform/features/time_utils.py` provides:
- `hourly_bucket(t)` = `B(t)`.
- `hourly_window_bounds(t, W)` for `W = 3600` or `86400`.
- `realtime_window_bounds(t, W)` for `W ∈ {10, 60, 300, 3600}`.
- `in_half_open_interval(value, start, end)`.
- UTC calendar helpers: `hour_of_day_utc`, `day_of_week_utc`, `is_weekend_utc`.

All timestamps are integer Unix seconds. Calendar values use UTC. All intervals
are half-open: start included, end excluded.

## 3. Chronological splits

UTC Unix seconds, half-open intervals, no random splitting:

| Split | Dates | Interval |
|---|---|---|
| train | May 6–10, 2017 | `[1494028800, 1494460800)` |
| validation | May 11, 2017 | `[1494460800, 1494547200)` |
| test | May 12–13, 2017 | `[1494547200, 1494720000)` |

Rules:
- Split start is included; split end is excluded.
- Every valid timestamp belongs to exactly one split.
- Timestamps outside `[1494028800, 1494720000)` raise `ValueError`.
- Invalid rows are never silently discarded.
- Assignment is deterministic and keeps input order.

## 4. Stage 2.1 static feature implementation

`src/ctr_platform/features/static.py` provides:
- `STATIC_FEATURE_COLUMNS`: the 19 Group A feature names in schema order.
- `build_static_features(impressions, users, ads)`: returns the 19 static
  features for every input impression.

Inputs:
- `impressions` needs `userid`, `adgroup_id`, and `timestamp`. Click labels
  and other columns are ignored.
- `users` is keyed by unique `userid` and uses the source columns `age_level`,
  `pvalue_level`, `shopping_level`, `final_gender_code`, `occupation`,
  `new_user_class_level`, `cms_segid`, and `cms_group_id`.
- `ads` is keyed by unique `adgroup_id` and uses `cate_id`, `campaign_id`,
  `customer`, `brand`, and `price`.

Behavior:
- Output row count, row order, and index match the input impressions.
- Rows with missing metadata are kept, not dropped.
- Lookup keys must be unique. Duplicate keys raise `ValueError` before merge.
- Merges use a left join with `validate="many_to_one"`.
- Missing user lookup: the eight user profile fields are `-1`, and
  `user_profile_missing = 1`.
- Missing ad lookup: the four ad metadata fields, `ad_price`, and `ad_log_price`
  are `-1`, and `ad_meta_missing = 1`.
- Present ad metadata with a null or sentinel price (`price < 0`): price and log
  price use `-1`, the ad metadata stays present, and `ad_meta_missing = 0`.
- `ad_log_price = ln(1 + ad_price)` only for valid present prices. The
  logarithm is never evaluated for missing or sentinel prices.
- UTC time features use the Stage 2.0 time utilities.
- Output dtypes match `schema.py`: `int64` for profile and ad metadata fields,
  `float64` for price fields, and `int8` for time and missing-indicator fields.
