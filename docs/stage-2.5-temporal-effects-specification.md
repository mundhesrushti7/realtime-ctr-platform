# Stage 2.5 — Temporal Effects Specification

**Version**: 1.0
**Date**: January 1, 2027
**Status**: Implemented specification
**Scope**: Optional temporal-enabled click-probability generation for the synthetic CTR dataset

## 1. Purpose and Scope

Stage 2.5 adds an optional temporal effect to synthetic click-probability
generation. The effect uses only historical impression exposures. It does not
add temporal feature columns to the generated CSV files.

The static synthetic dataset remains the default. Stage 2.5 adds a second,
temporal-enabled variant with the same schema, the same files, and the same
recorded non-label data for a given seed. Only the click labels can differ.

Stage 2.5 does not change:

- the three output filenames,
- the output schema,
- the static click-probability formula or constants,
- the existing random draw order for non-label columns,
- the calibration and clipping code order,
- the feature engineering contracts in `docs/level2-feature-engineering.md`.

## 2. Static Baseline and Temporal-Enabled Variant

| Aspect | Static baseline (default) | Temporal-enabled variant |
|---|---|---|
| Generator option | `enable_temporal_effects=False` | `enable_temporal_effects=True` |
| CLI flag | Not provided | `--enable-temporal-effects` |
| Temporal delta | Not computed | `compute_temporal_delta()` is called |
| Click logits | Static logits | Static logits plus temporal delta |
| Output columns | `userid`, `timestamp`, `adgroup_id`, `clk`, `nonclk` | Same |
| Output files | `raw_sample.csv`, `user_profile.csv`, `ad_feature.csv` | Same |
| CLI default directory | `data/raw/synthetic/` | `data/raw/synthetic_temporal/` |

The static baseline is the Stage 1.2 dataset and formula described in
`docs/synthetic-dataset-specification.md`. Its fixed-seed regression tests and
file hashes remain unchanged.

The temporal-enabled variant changes click probabilities only. Users, ads,
timestamps, and all non-label impression columns stay the same as the static
variant for the same configuration and seed. Because click labels are binary
samples from the changed probabilities, some labels can still stay the same or
change, and the observed click count can stay the same even when individual
labels change.

## 3. Temporal Delta Formula and Constants

The calculation is implemented in
`src/ctr_platform/data/temporal.py` by `compute_temporal_delta(impressions, ads)`.

For entity `e` and window width `W`, the historical exposure count is:

```text
C_e(t, W) = count(key_i = e and t - W <= timestamp_i < t)
```

The temporal logit delta is:

```text
Delta = -BETA_USER * ln(1 + C_user(t, W_USER))
        + BETA_AD * ln(1 + C_ad(t, W_AD))
        - BETA_CATE * ln(1 + C_cate(t, W_CATE))
```

Approved constants:

| Constant | Value | Meaning |
|---|---:|---|
| `W_USER` | 300 seconds | User exposure window |
| `W_AD` | 60 seconds | Ad exposure window |
| `W_CATE` | 300 seconds | Category exposure window |
| `BETA_USER` | 0.25 | Negative user-exposure weight |
| `BETA_AD` | 0.15 | Positive ad-exposure weight |
| `BETA_CATE` | 0.10 | Negative category-exposure weight |

The delta is returned as a one-dimensional `float64` array aligned to the
original impression row order. An empty input returns an empty `float64` array.

## 4. Historical Exposure Counting and Time Windows

`compute_temporal_delta()` counts prior impression exposure events for three
entities:

- User: `userid`
- Ad: `adgroup_id`
- Category: `cate_id`, joined from the ad metadata lookup for each
  impression's `adgroup_id`

Each entity uses its own window width. All windows are half-open `[t - W, t)`:

- An event at exactly `t - W` is included.
- An event before `t - W` is excluded.
- An event at exactly `t` is not historical and is excluded.
- An event after `t` is excluded.

Only impression exposures are counted. Counts are not restricted to a single
user-ad pair or to a single category for the user and ad windows. For example,
a prior user exposure on another ad still counts for `C_user`, and a prior
exposure on another ad in the same category still counts for `C_cate`.

The implementation processes timestamp groups in ascending order. For each
timestamp `t`, it:

1. expires events with timestamp strictly less than `t - W` from each window,
2. calculates the delta for every row at `t` from the same prior state,
3. adds the whole timestamp group to history after all rows at `t` are done.

The output keeps the original input row order. Unsorted input is processed
internally without changing output order.

## 5. Same-Timestamp and Future-Event Isolation

Rows with the same timestamp never see one another. Every row at timestamp `t`
uses only events with timestamp `< t`. The whole timestamp group is added to
history only after all rows at `t` are calculated.

Future events do not change the delta for earlier rows. Adding or changing
events with timestamp greater than `t` leaves every delta value at or before
`t` unchanged. These behaviors are covered by unit tests in
`tests/data/test_temporal.py`.

## 6. No Click-Label Leakage

The temporal calculation reads only:

- `userid`, `adgroup_id`, and `timestamp` from impressions,
- `adgroup_id` and `cate_id` from the ad metadata lookup.

It ignores `clk`, `nonclk`, and all other columns. In the generator, the delta
is computed after the user and ad feature merges and before click labels are
created. The click-label columns do not exist in the impression frame at that
point.

Tests verify that adding, removing, or changing `clk` and `nonclk` values does
not change the delta, and that the generator passes no click-label columns to
`compute_temporal_delta()`.

## 7. Generator Integration and Logit Order

In `SyntheticCTRDatasetGenerator._generate_impressions()`:

1. Sample users, ads, and timestamps.
2. Build the impression frame and merge user and ad features.
3. If `enable_temporal_effects` is true, call
   `compute_temporal_delta(impression_df, ads)`. Otherwise set the delta to
   `None` and do not call the temporal calculation.
4. Pass the optional delta to `_compute_click_probabilities()`.

`_compute_click_probabilities()` uses this exact order:

```text
static_logits = _compute_static_logits(df)
logits = static_logits + temporal_delta   # only when delta is present
logits += rng.normal(0, 0.5, size=len(df))
probabilities = _logits_to_probabilities(logits)
```

The delta is therefore added after all static feature effects and before
random noise and sigmoid conversion.

The optional delta is validated when present. It must be:

- one-dimensional,
- the same length as the impression frame,
- a real numeric array (integer or floating dtype),
- finite (no NaN and no positive or negative infinity).

Invalid input raises a clear `ValueError` before probability calculation.

## 8. Default-Off Behavior

Temporal effects are disabled by default:

- `SyntheticCTRDatasetGenerator(enable_temporal_effects=False)`
- `generate_synthetic_dataset(..., enable_temporal_effects=False)`
- CLI without `--enable-temporal-effects`

When disabled, the generator does not call `compute_temporal_delta()`, does not
pass a delta, and keeps the static calculation unchanged. The static
fixed-seed output files remain byte-identical to the pre-Stage 2.5 baseline.

## 9. Python API

Constructor option:

```python
from ctr_platform.data.synthetic_generator import SyntheticCTRDatasetGenerator

generator = SyntheticCTRDatasetGenerator(
    n_impressions=100_000,
    n_users=10_000,
    n_ads=5_000,
    target_ctr=0.05,
    random_seed=42,
    enable_temporal_effects=True,
)
generator.generate("data/raw/synthetic_temporal")
```

Convenience function option:

```python
from ctr_platform.data.synthetic_generator import generate_synthetic_dataset

generate_synthetic_dataset(
    output_dir="data/raw/synthetic_temporal",
    enable_temporal_effects=True,
)
```

`enable_temporal_effects` is the last constructor parameter, after
`random_seed`. Existing positional constructor calls keep the same meaning and
default to `False`.

The Python API requires `output_dir`. The default output directories described
below are CLI behavior.

## 10. CLI and Output Directories

The CLI script is `scripts/generate_synthetic_dataset.py`.

- Add `--enable-temporal-effects` with `store_true`.
- The flag defaults to false.
- The flag is passed to `generate_synthetic_dataset()`.
- The configuration output prints `Temporal effects: enabled` or
  `Temporal effects: disabled`.
- The output line prints the selected output directory.

Default directories when `--output` is omitted:

| Mode | Default output directory |
|---|---|
| Static (flag omitted) | `data/raw/synthetic/` |
| Temporal-enabled (`--enable-temporal-effects`) | `data/raw/synthetic_temporal/` |

When `--output DIR` is provided, the CLI uses `DIR` for both static and
temporal modes. An explicit output overrides either default.

The CLI uses a guard that rejects a temporal default path if it resolves to the
static default path. This prevents the temporal default path from accidentally
overwriting the static dataset. A test also confirms that temporal default
generation leaves an existing static dataset file untouched.

Both variants write the same filenames:

- `raw_sample.csv`
- `user_profile.csv`
- `ad_feature.csv`

No manifest or metadata file is written.

## 11. Reproducibility Guarantees

Tested reproducibility behavior:

- Static baseline outputs remain byte-identical to the pre-Stage 2.5 baseline
  for the fixed regression configuration (`n_impressions=1000`, `n_users=100`,
  `n_ads=50`, `target_ctr=0.05`, `random_seed=42`).
- Temporal-enabled generation with the same configuration and seed produces
  identical `raw_sample.csv`, `user_profile.csv`, and `ad_feature.csv` files.
  This is tested for a 1,000-row configuration with seed `12345`.
- Temporal-enabled generation uses the same non-label columns as the static
  baseline for the same seed. Enabling temporal effects does not change the RNG
  call order.
- `compute_temporal_delta()` uses no random number generator.

These guarantees are verified for the tested configurations. They do not claim
byte-identical temporal output hashes for every dataset size or seed.

## 12. Calibration, Clipping, and Current Limitations

The existing calibration path is unchanged:

1. Convert logits to probabilities with the sigmoid.
2. Clip probabilities to `[0.001, 0.5]` before calibration.
3. If the current mean is greater than `0.001`, multiply all probabilities by
   `target_ctr / current_mean`.
4. When scaling runs, clip the calibrated probabilities to `[0.001, 0.99]`.

Because the delta is added before noise and probability conversion, it changes
the relative click probabilities. Global empirical calibration then rescales
the probabilities so their mean targets `target_ctr` while preserving relative
ranking. Clipping can limit extreme values before calibration and after
scaling.

Limitations and non-guarantees:

- Calibration is one global scale factor. It does not guarantee calibration
  within each user, ad, category, or temporal-history group.
- The observed CTR, the fraction of `clk == 1`, differs from `target_ctr` by
  binomial sampling noise.
- A different set of click probabilities can produce the same number of
  clicks. Individual labels can change even when the observed click count does
  not.
- The temporal effect uses prior exposure counts only. It does not use click
  feedback, user learning, fatigue, seasonality, campaign changes, or other
  time-varying behavior.
- No separate temporal-enabled calibration test is present. The temporal
  variant reuses the existing calibration and clipping path; current automated
  tests check integration, ordering, reproducibility, label non-leakage, and
  non-label invariance.

## 13. Current Test Coverage

Test counts below were verified by test collection on January 1, 2027.

### 13.1 Temporal Calculation Tests

`tests/data/test_temporal.py` contains 25 collected tests covering:

- exact approved constants,
- hand-calculated delta values,
- independent user, ad, and category counts,
- lower window boundaries at `t - W` and `t - W - 1`,
- exclusion of events before each window,
- same-timestamp isolation,
- future-event invariance,
- preservation of input row order,
- empty input,
- click-label independence,
- ad-to-category mapping through `cate_id`,
- validation of missing columns, null and duplicate ad keys, unknown ads, null
  category IDs, null impression identifiers, and invalid timestamps.

### 13.2 Generator Integration Tests

`tests/data/test_synthetic_generator.py` contains 55 collected tests. The Stage
2.5 additions include:

- 4 API tests for default-off behavior, option storage, positional argument
  compatibility, and convenience-function forwarding,
- 13 temporal integration tests covering delta use, skipped calculation when
  disabled, addition before noise and sigmoid, shorter and longer delta length
  rejection, one-dimensional shape validation, numeric validation, finite-value
  validation, same-seed reproducibility, deterministic click-label changes with
  identical non-label columns, RNG order preservation, and no click-label input
  to temporal calculation,
- 4 static regression tests for pre-refactoring logits, probabilities,
  calibration/clipping order, and fixed-seed file hashes.

The deterministic label-change test uses the fixed configuration
`n_impressions=1000`, `n_users=100`, `n_ads=50`, `random_seed=42`. It confirms
that exactly 2 click labels differ between the static and temporal-enabled
runs while all non-label impression columns remain identical. The RNG-order
test confirms that user profiles and ad features are also identical.

### 13.3 CLI Tests

`tests/test_generate_synthetic_dataset_cli.py` contains 7 collected tests
covering:

- flag default false and disabled output message,
- flag enabled and enabled output message,
- static default output directory,
- temporal default output directory,
- explicit output override for both modes,
- unchanged existing CLI defaults without the new flag,
- temporal default generation not overwriting the static dataset directory.

### 13.4 Related Baseline Tests

`tests/test_synthetic_generator.py` contains 14 baseline tests for timestamp
boundaries, CTR calibration, data structure, reproducibility, and basic data
quality. The full test suite collected 258 tests on January 1, 2027.

## 14. References

- Static dataset specification:
  `docs/synthetic-dataset-specification.md`
- Feature engineering contracts:
  `docs/level2-feature-engineering.md`
- Generator:
  `src/ctr_platform/data/synthetic_generator.py`
- Temporal calculation:
  `src/ctr_platform/data/temporal.py`
- CLI:
  `scripts/generate_synthetic_dataset.py`
- Tests:
  - `tests/data/test_temporal.py`
  - `tests/data/test_synthetic_generator.py`
  - `tests/test_generate_synthetic_dataset_cli.py`
  - `tests/test_synthetic_generator.py`
