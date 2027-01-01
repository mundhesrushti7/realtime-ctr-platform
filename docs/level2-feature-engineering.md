# Level 2 — Feature Engineering Contracts (Stage 2.0)

This document defines the Stage 2.0 contracts: feature schema, time utilities,
and chronological splits. This document also documents the Stage 2.1 static
features, Stage 2.2 hourly features, Stage 2.3 real-time features, and the
Stage 2.4 unified feature builder. Stage 2.5 adds an optional temporal-enabled
synthetic data generator variant; see
`docs/stage-2.5-temporal-effects-specification.md`. The Level 2 feature schema
and builder contracts in this document do not change.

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

## 5. Stage 2.2 hourly feature implementation

`src/ctr_platform/features/hourly.py` provides:
- `HOURLY_FEATURE_COLUMNS`: the 12 Group B feature names in schema order.
- `build_hourly_features(impressions, users, ads)`: returns the 12 hourly
  features for every input impression.

### Bucket and window formulas

For each impression timestamp `t`, define the current hour bucket:

- `B(t) = floor(t / 3600) * 3600`
- 1-hour window: `[B(t) - 3600, B(t))`
- 24-hour window: `[B(t) - 86400, B(t))`

Both windows are half-open: the start boundary is included, and the end
boundary `B(t)` is excluded. The 24-hour window therefore includes the event at
`B(t) - 86400` and excludes the event at `B(t)`.

### Current-hour exclusion and cutoff lag

The builder uses only impressions with timestamp strictly less than `B(t)`.
Events in the current hour, including the current impression, other rows in
the same hour, and events with the same timestamp, never contribute to any
feature for a row in that hour. All rows in one hour share one snapshot built
from completed earlier hours. This prevents same-hour leakage and makes every
row in a bucket independent of row order and of other rows in the same bucket.

The hourly cutoff lag is `t - B(t)`. It is always from `0` to less than `3600`
seconds. The oldest event in the 1-hour window can be almost `7200` seconds
before `t`. The oldest event in the 24-hour window can be almost `90000` seconds
before `t`. For example, when `t` is one second before the end of an hour, an
event near the start of the previous hour is nearly two hours old.

### Inputs and lookup behavior

- `impressions` needs `userid`, `adgroup_id`, and `timestamp`. Click labels and
  other columns are ignored.
- `users` needs a unique, non-null `userid` key. Hourly features use the
  impression-level `userid` directly, so a user missing from the profile table
  still keeps their impression history.
- `ads` needs a unique, non-null `adgroup_id` key and `cate_id`. Missing ad
  metadata or a null `cate_id` uses the Stage 2.1 sentinel `-1` as the category
  key, so category counts stay consistent with `ad_cate_id = -1`.
- Null or duplicate lookup keys raise `ValueError` before the merge. Lookup
  keys are checked for nulls first, then duplicates.
- Null impression `userid` or `adgroup_id` keys do not match any entity history
  and do not add to entity histories. Such rows use count defaults `0` and
  recency default `null`. Category still uses the `-1` lookup fallback.

### Features and defaults

- `{entity}_imp_hourly_{1h,24h}` counts impressions for `userid`,
  `adgroup_id`, and `cate_id` in each window.
- `ad_unique_users_hourly_{1h,24h}` counts distinct non-null `userid` values
  per ad in each window.
- `user_unique_ads_hourly_{1h,24h}` counts distinct non-null `adgroup_id`
  values per user in each window.
- `user_seconds_since_last_hourly` is `B(t)` minus the latest prior user
  impression timestamp with timestamp `< B(t)`. `ad_seconds_since_last_hourly`
  uses the same rule for the ad. These recency features are not limited to the
  24-hour window. They are `null` when no prior event exists.
- Count and unique-count defaults are `0` (`int64`). Recency defaults are
  `null` (`float64`).

### Output and determinism

The function preserves input row count, row order, and index. It does not
mutate the input frames. It is deterministic, rejects invalid timestamps, and
never uses click labels or other click-derived information. Output dtypes
match `schema.py`.

## 6. Stage 2.3 real-time feature implementation

`src/ctr_platform/features/realtime.py` provides:
- `REALTIME_FEATURE_COLUMNS`: the 34 Group C feature names in schema order.
- `build_realtime_features(impressions, users, ads)`: returns the 34 real-time
  features for every input impression.

### Windows and interval semantics

The four rolling windows have widths `W ∈ {10, 60, 300, 3600}` seconds.
For an impression at timestamp `t`, a window of width `W` covers the
half-open interval `[t - W, t)`.

- An event at exactly `t - W` is included.
- An event before `t - W` is excluded.
- The current event at `t` is excluded.
- All events with timestamp greater than `t` are excluded.

### Timestamp-group processing

Rows are grouped by their exact timestamp and processed in ascending timestamp
order. For each timestamp group `t`:

1. Expire events that are older than `t - W` from each window state.
2. Calculate features for every row at `t` from the same prior state.
3. After all rows at `t` are calculated, add the whole timestamp group to
   history.

This makes all rows at one timestamp see the same prior state. Current
impressions never influence their own features, and same-timestamp impressions
never influence one another. Unsorted input is handled internally without
changing the output row order or index.

### Feature definitions

- `{entity}_imp_rt_{W}` counts impression events for the `user`, `ad`, or
  `cate` entity in `[t - W, t)`. The keys are `userid`, `adgroup_id`, and
  `cate_id`.
- `{entity}_imp_rate_rt_{W}` is the matching count divided by `W` in seconds.
  Its unit is events per second.
- `ad_unique_users_rt_{W}` counts distinct non-null `userid` values exposed to
  the ad in `[t - W, t)`. Repeated exposures by the same user to the same ad
  count once.
- `user_unique_ads_rt_{W}` counts distinct non-null `adgroup_id` values seen
  by the user in `[t - W, t)`. Repeated exposures to the same ad count once.
- `user_seconds_since_last_impression` is `t` minus the latest prior user
  impression timestamp with timestamp `< t`. `ad_seconds_since_last_impression`
  uses the same rule for the ad. Recency uses all prior history, not only the
  3600-second window. It is `null` when no prior event exists.

### Missing metadata and keys

- `impressions` needs `userid`, `adgroup_id`, and `timestamp`. Click labels
  and other columns are ignored.
- `users` needs a unique, non-null `userid` key. Real-time features use the
  impression-level `userid` directly, so a user missing from the profile table
  still keeps their impression history.
- `ads` needs a unique, non-null `adgroup_id` key and `cate_id`. Missing ad
  metadata or a null `cate_id` uses the sentinel `-1` as the category key.
  All missing categories share this one unknown-category bucket.
- Null or duplicate lookup keys raise `ValueError` before the merge. Lookup
  keys are checked for nulls first, then duplicates.
- Null impression `userid` or `adgroup_id` keys do not match or contribute to
  keyed history. Such rows use count defaults `0` and recency default `null`
  for the null key. Unique counts exclude null keys.

### Output, defaults, and determinism

The function preserves input row count, row order, and index. It handles empty
input and unsorted input. It does not mutate the input frames. It is
deterministic and rejects invalid timestamps. Output columns are exactly the
34 Group C columns in schema order, with dtypes and defaults from `schema.py`.
Counts, rates, and unique counts use only impression exposure events. No
click label or other click-derived information is used in any feature.

### Complexity and performance

The builder groups rows by timestamp and processes each timestamp once. Each
event enters and leaves each of the four window states once. Expiring old
events uses deques. The main costs are sorting the timestamps `O(N log N)` and
linear work per event `O(N)` over the four fixed windows. Memory is `O(N)` in
the worst case. The implementation avoids rescanning the full history for each
impression.

## 7. Stage 2.4 unified feature builder

`src/ctr_platform/features/builder.py` provides:
- `ALL_FEATURE_COLUMNS`: all 65 feature names in `feature_names()` order.
- `build_all_features(impressions, users, ads)`: returns all 65 Level 2
  features for every input impression.

### Inputs

`build_all_features` takes the same three inputs as each individual builder:
- `impressions`: impression rows with `userid`, `adgroup_id`, and `timestamp`.
  Click labels and other columns are ignored.
- `users`: user profile lookup keyed by unique, non-null `userid`.
- `ads`: ad metadata lookup keyed by unique, non-null `adgroup_id`.

### Orchestration order

The unified builder does not compute features. It calls the existing builders
with the original input frames in this order:
1. `build_static_features(impressions, users, ads)` — Group A, 19 columns.
2. `build_hourly_features(impressions, users, ads)` — Group B, 12 columns.
3. `build_realtime_features(impressions, users, ads)` — Group C, 34 columns.

### Output contract

The result is one DataFrame with exactly 65 columns and one row per input
impression:
- Exactly 65 columns with unique names.
- Columns in exact `feature_names()` order: Group A (19), then Group B
  (12), then Group C (34).
- Every column has its schema-defined dtype from `feature_spec(name).dtype`.
- Input row count, row order, and index are preserved. This includes
  non-default, unsorted, and duplicate index labels, and unsorted timestamps.
- Empty input returns zero rows with all 65 typed columns.

### Builder contract checks

Before combination, each builder output is checked for:
- row count equal to the input impression count,
- index equal to `impressions.index`,
- columns equal to the matching schema group in exact order,
- each column dtype equal to `feature_spec(name).dtype`.

An output contract violation raises `RuntimeError`. Existing `ValueError` and
`TypeError` input-validation errors from the builders propagate unchanged.
The unified builder adds no extra input validation. It intentionally performs defensive output-contract checks on each builder output and on the combined frame.

### Positional combination

The three verified outputs are combined by column arrays with the original
`impressions.index`, not by pandas index alignment. Index alignment raises on
duplicate labels and can reorder rows when the index is unsorted. Positional
combination keeps one row per impression in input order. Unexpected columns,
duplicates, renames, or reordering are never hidden; they fail the contract
check.

### Inherited guarantees

All existing point-in-time guarantees carry over unchanged:
- Hourly windows `[B(t) - 3600, B(t))` and `[B(t) - 86400, B(t))` exclude
  the current hour and every event at or after `B(t)`.
- Real-time windows `[t - W, t)` for W in {10, 60, 300, 3600} exclude the
  current event at `t` and all future events.
- Rows that share a timestamp see the same prior state and never count each
  other in real-time features.
- Changing or adding future events never changes earlier rows.
- Click labels (`clk`, `nonclk`) are never used. Adding, removing, or flipping
  them does not change any feature.

### Missing metadata behavior

- A missing user profile keeps the impression row. User profile features use
  `-1` and `user_profile_missing = 1`. Hourly and real-time user history still
  uses the impression-level `userid`.
- A missing ad metadata row keeps the impression row. Ad id fields, `ad_price`,
  and `ad_log_price` use `-1`, and `ad_meta_missing = 1`.
- A missing ad or a null `cate_id` maps to the shared category key `-1`, so
  category counts stay consistent with `ad_cate_id = -1`.
- Null or duplicate lookup keys raise `ValueError` before the merge.

### Test coverage

`tests/features/test_builder.py` covers: 65 columns, exact schema order, group
sizes 19/12/34, row-count preservation, non-default and unsorted indexes,
duplicate index labels, unsorted timestamps, duplicate timestamps and
same-timestamp mutual exclusion, future-event mutation invariance,
current-event exclusion, missing user metadata, missing ad metadata and
unknown category behavior, empty input, agreement with the three individual
builders, builder call order with the original inputs, click-label invariance,
no input mutation, deterministic repeated calls, invalid input error
propagation, and `RuntimeError` on builder contract violations. All tests use
full lookup fixtures with every column required by the static builder.

## 8. Static and temporal-enabled synthetic data variants

The generator has two variants:
- Static baseline (default): `data/raw/synthetic/`; no temporal click effect.
- Temporal-enabled (`--enable-temporal-effects` or
  `enable_temporal_effects=True`): `data/raw/synthetic_temporal/` by CLI
default; adds a historical exposure delta to click logits only.

Both variants produce the same raw schema and the same feature inputs. The
Level 2 feature builders read `userid`, `adgroup_id`, and `timestamp` and
ignore click labels, so their contracts apply unchanged to both variants. The
temporal-enabled generator does not add temporal feature columns to the raw
data. See `docs/stage-2.5-temporal-effects-specification.md` for the temporal
formula, constants, windows, output rules, and tests.
