# Synthetic CTR Dataset Specification

**Purpose**: Controlled, reproducible dataset for development and testing
**Version**: 1.2 (Stage 2.5 documentation update)
**Date**: January 1, 2027
**Status**: Historical Stage 1.2 static baseline specification — updated for Stage 2.5 references

> **Document status**: This document describes the Stage 1.2 static synthetic CTR
> dataset and the default baseline generator behavior in
> `src/ctr_platform/data/synthetic_generator.py`. The static generator behavior,
> schema, and the 100K development dataset remain unchanged. Stage 1.2D added
> tests for timestamp boundaries and CTR calibration; it did not add CTR
> calibration to the generator (calibration was already in commit `d794074`).
> Stage 2.5 temporal click-probability generation is now implemented as an
> optional, default-off variant. It does not change this static baseline. See
> `docs/stage-2.5-temporal-effects-specification.md` for the temporal-enabled
> variant, its formula, CLI flag, output directory, and tests.

**Key facts for the current 100K baseline dataset** (verified from
`data/raw/synthetic/` on December 31, 2026):

- 100,000 impression rows with columns `userid`, `timestamp`, `adgroup_id`,
  `clk`, `nonclk` (there is no `impression_id` column).
- Timestamps range from `1494028810` to `1494719979` (May 6–13, 2017 UTC).
- Observed CTR is 4,897 / 100,000 = 0.04897 (4.897%). The mean predicted
  probability equals the target CTR of 5% (up to floating-point rounding).
- Exact duplicate rows are possible. The current 100K baseline contains 77 exact
  duplicate rows (all five columns identical).

---

## 1. Overview

The synthetic CTR dataset is designed to support research on temporal feature
engineering for click prediction. It provides a controlled environment for:

1. **Pipeline Development**: Build and test data processing, feature
   engineering, and model training code
2. **Temporal Feature Validation**: Verify point-in-time feature calculation
   correctness
3. **Reproducibility**: Enable identical results across runs with fixed random
   seeds
4. **Fast Iteration**: Small dataset size for rapid prototyping

**Key Characteristic**: The dataset is intentionally **non-trivial**. Click
prediction cannot be solved with simple rules, ensuring models must learn
meaningful patterns.

**What the Generator Produces**:

- Raw impression-level data with timestamps, user IDs, ad IDs, and click labels
- User profile and ad feature lookup tables
- Data structure suitable for temporal feature computation

**What the Generator Does NOT Produce**:

- Temporal aggregation feature columns (10s/1m/5m/1h counts, CTRs, recency)
- These features are computed by the **feature engineering pipeline**
- The generator provides the raw data foundation with correct temporal
  properties in both static and temporal-enabled variants

**Static and Temporal-Enabled Variants**:

- The default static baseline uses the click model in Section 4.4 and does not
  compute a temporal delta.
- The optional temporal-enabled variant adds a historical exposure delta to
  click logits before noise and probability conversion. It keeps the same files
  and schema and does not add feature columns. See
  `docs/stage-2.5-temporal-effects-specification.md`.

---

## 2. Dataset Sizes

### Phase 1: Development Dataset

| Metric | Value |
|--------|-------|
| Impressions | 100,000 |
| Unique Users | 10,000 |
| Unique Ads | 5,000 |
| Target CTR | 5% |
| Time Period | 8 days |
| Date Range | May 6–13, 2017 (end boundary May 14 00:00:00 UTC, exclusive) |

### Phase 2: Full Dataset (Planned)

| Metric | Value |
|--------|-------|
| Impressions | 1,000,000 |
| Unique Users | 50,000 |
| Unique Ads | 20,000 |
| Target CTR | 5% |
| Time Period | 8 days |
| Date Range | May 6–13, 2017 (end boundary May 14 00:00:00 UTC, exclusive) |

---

## 3. Schema and Files

### 3.1 raw_sample.csv

**Description**: Individual impression events (one row per impression)

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `userid` | int64 | 1 to N_users | Unique user identifier |
| `timestamp` | int64 | Unix seconds | Impression time (seconds since epoch) |
| `adgroup_id` | int64 | 1 to N_ads | Unique ad identifier |
| `clk` | int64 | 0 or 1 | Click label (1 = clicked, 0 = not clicked) |
| `nonclk` | int64 | 0 or 1 | Non-click label (1 = not clicked, 0 = clicked) |

**Key Properties**:

- **Sorted by timestamp**: Rows are chronologically ordered (ascending)
- **Mutually exclusive labels**: `clk + nonclk = 1` for every row
- **Duplicates are possible**: There is no guarantee against exact duplicate
  rows. Different impressions can share the same user, ad, second-level
  timestamp, and click labels. The 100K baseline dataset contains 77 exact
  duplicate rows.
- **No impression identifier**: `raw_sample.csv` has no `impression_id` column.
  Impression order is identified by row position after sorting by timestamp.
- **Referential integrity**: All `userid` values exist in `user_profile.csv`,
  all `adgroup_id` values exist in `ad_feature.csv`

**Missing Values**: None allowed

### 3.2 user_profile.csv

**Description**: User demographic and profile data

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `userid` | int64 | 1 to N_users | Unique user identifier (primary key) |
| `cms_segid` | int64 | 1 to 99 | CMS marketing segment ID |
| `cms_group_id` | int64 | 1 to 19 | CMS group ID |
| `final_gender_code` | int64 | 0, 1, 2 | Gender (0=female, 1=male, 2=unknown) |
| `age_level` | int64 | 1 to 10 | Age level (1=youngest, 10=oldest) |
| `pvalue_level` | int64 | 1 to 3 | Purchase value level (1=low, 3=high) |
| `shopping_level` | int64 | 1 to 3 | Shopping activity level (1=low, 3=high) |
| `occupation` | int64 | 0, 1 | Occupation (0=not working, 1=working) |
| `new_user_class_level` | int64 | 1, 2 | User status (1=new, 2=existing) |

**Key Properties**:

- **No duplicates**: Each `userid` appears exactly once
- **Complete profiles**: No missing values

**Statistical Distributions**:

- Age: Skewed towards middle ages (30–50 range)
- Gender: Balanced (47% female, 47% male, 6% unknown)
- Purchase value: Right-skewed (50% low, 35% medium, 15% high)
- Shopping level: Correlated with purchase value
- New users: 15% (remaining 85% are existing)

### 3.3 ad_feature.csv

**Description**: Ad attributes and metadata

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `adgroup_id` | int64 | 1 to N_ads | Unique ad identifier (primary key) |
| `cate_id` | int64 | 1 to N_categories | Product category ID |
| `campaign_id` | int64 | 1 to N_campaigns | Campaign ID |
| `customer` | int64 | 1 to N_customers | Advertiser/customer ID |
| `brand` | int64 | 1 to N_brands | Brand ID |
| `price` | int64 | 10 to 10,000 | Product price (integer currency units) |

**Key Properties**:

- **No duplicates**: Each `adgroup_id` appears exactly once
- **Independent ID sampling**: Customer, campaign, category, and brand IDs are
  sampled independently for each ad. The IDs are not constrained to form a
  strict customer → campaign → adgroup hierarchy.
- **Complete attributes**: No missing values

**Statistical Distributions** (Phase 1: 5,000 ads; reference values for the
committed seed-42 baseline):

- Price: Log-normal, drawn as `exp(N(4.0, 1.5))` and clipped to `[10, 10000]`,
  then cast to integer. The baseline median is 52 (observed range 10–10,000).
- Categories: 50 possible IDs (`n_ads // 100`); the baseline uses all 50.
- Campaigns: up to 1,000 IDs (`n_ads // 5`); 995 distinct in the baseline.
- Customers: up to 500 IDs (`n_ads // 10`); 500 distinct in the baseline.
- Brands: up to 2,500 IDs (`n_ads // 2`); 2,160 distinct in the baseline.

---

## 4. Data Generation Methodology

### 4.1 User Sampling (Power-Law Distribution)

Users are sampled with **Zipf distribution** (α=1.5):

- A few users are very active (thousands of impressions)
- Most users are casual (tens of impressions)
- Realistic modeling of user heterogeneity

**Mathematical Model**:

```text
P(user_i) ∝ 1 / rank(i)^α
```

### 4.2 Ad Sampling (Power-Law Distribution)

Ads are sampled with **Zipf distribution** (α=1.2):

- A few ads are very popular (thousands of impressions)
- Most ads are rare (few impressions)
- Realistic modeling of ad popularity skew

### 4.3 Timestamp Generation (Temporal Patterns)

Timestamps are generated over 8 days with:

**Daily Patterns**:

- More activity during daytime hours (8am–11pm)
- Lower activity at night (12am–7am)

**Hourly Weights** (normalized to sum to 1):

- 00:00–05:59: 0.2–0.4 (night)
- 06:00–11:59: 0.6–1.0 (morning peak)
- 12:00–17:59: 0.85–0.95 (afternoon)
- 18:00–23:59: 0.6–1.0 (evening peak)

**Sampling Method**: Direct weighted sampling, not rejection sampling. For each
impression the generator:

1. Samples an hour from the 24 normalized hour weights with
   `rng.choice(24, p=hour_probs)`.
2. Samples a day uniformly from 0 to 7 with `rng.integers(0, 8)`.
3. Samples minute and second uniformly with `rng.integers(0, 60)`.
4. Computes `offset = day * 86400 + hour * 3600 + minute * 60 + second` and
   applies `offset = min(offset, total_seconds - 1)`.
5. Sorts all offsets and adds the start timestamp `1494028800`
   (May 6, 2017 00:00:00 UTC).

The `min(offset, total_seconds - 1)` clip is redundant because the maximum
possible offset is already `total_seconds - 1` (day 7, 23:59:59). All
timestamps are in `[1494028800, 1494720000)`.

### 4.4 Click Label Generation (Probabilistic Model)

Click probability is computed using **logistic regression** with multiple
features:

**Base Model**:

```text
P(click) = sigmoid(logit)
logit = base_logit + Σ feature_effects + noise
base_logit = log(target_ctr / (1 - target_ctr))
```

**Feature Effects** (additive in logit space):

1. **Age Effect** (quadratic):
   - Middle ages (30–50) click more
   - Very young/old click less
   - Effect: `-0.1 * (age_level - 5.5)^2 + 0.5`, weighted by 0.3
2. **Shopping Level** (linear):
   - High shoppers click more
   - Effect: `(shopping_level - 2) * 0.4`
3. **Purchase Value** (linear):
   - High-value customers click more
   - Effect: `(pvalue_level - 2) * 0.3`
4. **Price Effect** (log-normalized):
   - Cheaper items click more
   - Effect: `-(log(price + 1) - 5.0) * 0.2`
5. **Category Effect** (random):
   - Some categories inherently more clickable
   - Effect: `N(0, 0.3)` per category (fixed per category)
6. **Brand Effect** (random):
   - Some brands more attractive
   - Effect: `N(0, 0.2)` per brand (fixed per brand)
7. **Random Noise** (irreducible):
   - `N(0, 0.5)` per impression
   - Ensures a non-trivial prediction task

**Probability Calculation and Clipping** (in this exact order):

1. Convert logits to probabilities with the sigmoid:
   `probs = 1 / (1 + np.exp(-logits))`.
2. Clip to `[0.001, 0.5]` before calibration.
3. Empirical calibration: compute `current_mean = probs.mean()`; if
   `current_mean > 0.001`, multiply all probabilities by
   `scale_factor = target_ctr / current_mean`.
4. Clip the calibrated probabilities to `[0.001, 0.99]`.

Calibration preserves relative ranking and rescales the mean predicted
probability toward `target_ctr`. Calibration was present in the original
committed generator (`d794074`). The Stage 2.5 integration kept the calibration
math and order of operations unchanged; it also keeps the calibration code in
`_logits_to_probabilities`.

**Temporal-Enabled Variant**: The formula above describes the default static
baseline. When `enable_temporal_effects=True`, the generator computes a
historical exposure delta and adds it to the static logits before random noise
and sigmoid conversion. The static feature effects, noise, calibration, and
clipping order stay the same. See
`docs/stage-2.5-temporal-effects-specification.md` for the exact formula,
constants, validation, and integration order.

**Result**: Click labels are probabilistic (not deterministic), requiring
machine learning models to identify patterns. The mean predicted probability is
calibrated to the target. The observed CTR (the fraction of `clk == 1`) differs
from the target by binomial sampling noise; for 100,000 impressions at 5%,
the baseline observed CTR is 4.897%.

---

## 5. Temporal Correctness Guarantees

The dataset structure **enables** point-in-time feature calculations for
temporal research. The generator creates raw data with correct temporal
properties; the **feature engineering pipeline** (Stage 1.3+) will compute the
actual temporal features.

### 5.1 What the Generator Implements

**Chronological Ordering**:

- All rows in `raw_sample.csv` are sorted by `timestamp` (ascending)
- Sequential processing enables efficient temporal feature computation

**Timestamp Boundaries**:

- All timestamps are within [May 6 00:00:00, May 14 00:00:00) UTC
- Unix time range: [1494028800, 1494720000)
- Verified by automated tests

**Data Structure**:

- There is no `impression_id` column; an impression is identified by its row
  position in timestamp order. Self-exclusion is done by window condition
  (`timestamp < t`), not by an ID field.
- Timestamps enable lookback window queries
- User/ad IDs enable entity-level aggregations

### 5.2 What the Feature Pipeline Will Implement (Future)

**Historical Feature Windows**:

- Last 10 seconds: `[t - 10, t)`
- Last 1 minute: `[t - 60, t)`
- Last 5 minutes: `[t - 300, t)`
- Last 1 hour: `[t - 3600, t)`

**Example Temporal Features** (not in raw data):

- User click count in last 1 minute
- User CTR in last 5 minutes
- Ad impression count in last 10 seconds
- Time since last user click
- Time since last ad impression

**Guarantee**: For any impression at time `t`, historical features will use
only impressions with `timestamp < t` (strictly before).

**Exclusion Rule**: The current impression (at time `t`) is **never** included
in its own features.

**Example**:

```python
# For impression at t=1000, user=123
# Historical impressions: timestamps in [990, 1000)
# - Includes: t=990, t=995, t=999
# - Excludes: t=1000 (current impression)
```

### 5.3 Stage 2.5 Temporal-Enabled Click Probabilities

The optional Stage 2.5 variant uses the same raw impression schema and adds a
temporal effect to click-probability generation only. It counts historical
impression exposures for user, ad, and category in half-open windows ending at
the current timestamp. The calculation reads no click labels, excludes
same-timestamp and future impressions, and adds the result to static logits
before noise and sigmoid conversion. It does not add temporal feature columns
to `raw_sample.csv`. See
`docs/stage-2.5-temporal-effects-specification.md`.

### 5.4 Label Availability

**Primary Experiments**:

- Use **impression-based features only** (counts, recency based on impressions)
- Do NOT use click-derived features (click counts, click recency)
- Reason: Click event arrival times are unknown in production

**Secondary Experiments**:

- May use click-derived features with explicit assumptions
- Must document label availability policy

**Conversion Labels**:

- Not included in synthetic dataset (Phase 1)
- Future phases may add retrospective conversion labels

---

## 6. Reproducibility

### 6.1 Random Seed

**Default Seed**: 42

**Guarantee**: Identical configurations and seeds produce **bit-identical**
outputs.

**Verification**:

```python
# Run 1
gen1 = SyntheticCTRDatasetGenerator(
    n_impressions=100_000,
    n_users=10_000,
    n_ads=5_000,
    random_seed=42,
)
gen1.generate("output1/")

# Run 2 (same seed)
gen2 = SyntheticCTRDatasetGenerator(
    n_impressions=100_000,
    n_users=10_000,
    n_ads=5_000,
    random_seed=42,
)
gen2.generate("output2/")
# output1/ == output2/ (all files identical)
```

Fixed-seed hash regression tests in `tests/data/test_synthetic_generator.py`
protect the static baseline. Temporal-enabled generation is also tested for
same-seed reproducibility, non-label invariance, and RNG order preservation;
see `docs/stage-2.5-temporal-effects-specification.md` for exact tested
configurations and limits.

### 6.2 Configuration Options

All generation parameters are configurable:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_impressions` | int | 100,000 | Number of impressions |
| `n_users` | int | 10,000 | Number of unique users |
| `n_ads` | int | 5,000 | Number of unique ads |
| `target_ctr` | float | 0.05 | Target CTR (0.0–1.0) |
| `random_seed` | int | 42 | Random seed |
| `enable_temporal_effects` | bool | False | Add the optional temporal logit delta |

**Validation**: Constructor validates all parameters and raises `ValueError` for
invalid inputs.

---

## 7. Known Limitations

### 7.1 Synthetic Data Limitations

**Critical Disclaimer**: Synthetic data does **not** represent real-world user
behavior.

**Specific Limitations**:

1. **Simplified User Behavior**:
   - Real users have complex, evolving preferences
   - Synthetic users follow fixed probabilistic rules
   - No learning, fatigue, or context switching
2. **No Temporal Evolution in the Static Baseline**:
   - This limitation describes the static baseline only.
   - Static-baseline user preferences and ad performance are constant over
     8 days.
   - The optional Stage 2.5 temporal-enabled variant adds a historical exposure
     effect to click logits, but it still does not model trends, seasonality,
     campaign optimization, learning, fatigue, or rich preference evolution.
3. **Statistical Simplifications**:
   - Power-law distributions are approximations
   - Feature effects are linear/quadratic (real effects complex)
   - No interaction effects between features
4. **Missing Real-World Phenomena**:
   - No bots, fraud, or adversarial behavior
   - No technical issues (latency, errors)
   - No budget constraints or bidding dynamics
5. **Generalization**:
   - Models trained on synthetic data may not generalize to real data
   - Use Criteo Attribution Dataset (Phase 2) for external validation

### 7.2 Schema Simplifications

Compared to production systems:

**Missing Fields**:

- Ad creative attributes (title, description, image URL)
- User session context (device, browser, location)
- Real-time signals (time since last action, page context)

**Simplified Fields**:

- CMS segments (synthetic, not real marketing segments)
- Prices (integer-only, no currency or decimal precision)

### 7.3 Temporal Limitations

**No Click Event Timestamps**:

- Dataset includes click labels (0/1) but not click arrival times
- Cannot model click event processing latency
- PRIMARY experiments must exclude click-derived features

**No Conversion Events**:

- Phase 1 dataset has no post-click conversions
- Cannot model attribution or conversion prediction

---

## 8. Usage Instructions

### 8.1 Generate Development Dataset (100K)

**Using CLI Script**:

```bash
# Default configuration
python scripts/generate_synthetic_dataset.py

# Custom seed
python scripts/generate_synthetic_dataset.py --seed 123

# Custom output directory
python scripts/generate_synthetic_dataset.py --output data/raw/synthetic_v2

# Temporal-enabled variant (default output: data/raw/synthetic_temporal/)
python scripts/generate_synthetic_dataset.py --enable-temporal-effects
```

**Using Python API**:

```python
from ctr_platform.data.synthetic_generator import generate_synthetic_dataset

generate_synthetic_dataset(
    output_dir="data/raw/synthetic",
    n_impressions=100_000,
    n_users=10_000,
    n_ads=5_000,
    target_ctr=0.05,
    random_seed=42,
)
```

### 8.2 Generate Full Dataset (1M)

**Using CLI Script**:

```bash
python scripts/generate_synthetic_dataset.py --size full
```

**Using Python API**:

```python
generate_synthetic_dataset(
    output_dir="data/raw/synthetic_full",
    n_impressions=1_000_000,
    n_users=50_000,
    n_ads=20_000,
    target_ctr=0.05,
    random_seed=42,
)
```

### 8.3 Custom Configurations

```bash
# 50K impressions, 5K users, 2.5K ads, 10% CTR
python scripts/generate_synthetic_dataset.py \
    --impressions 50000 \
    --users 5000 \
    --ads 2500 \
    --ctr 0.10 \
    --seed 999
```

### 8.4 CLI Options and Output Defaults

The CLI accepts `--size dev|full|custom`, plus `--impressions`, `--users`,
`--ads`, `--ctr`, `--seed`, `--output`, and `--enable-temporal-effects`.

Output defaults:

- Static baseline without `--output`: `data/raw/synthetic/`
- Temporal-enabled without `--output`: `data/raw/synthetic_temporal/`
- Explicit `--output DIR`: always uses `DIR`, regardless of the temporal flag.
- Both modes write `raw_sample.csv`, `user_profile.csv`, and `ad_feature.csv`.

- Default `--size dev`: 100,000 impressions, 10,000 users, 5,000 ads.
- `--size full`: 1,000,000 impressions, 50,000 users, 20,000 ads.
- `--impressions N` overrides the size preset. If `--users` or `--ads` are not
  given, they default to `N // 10` and `N // 20`.
- `--users` and `--ads` are only applied when `--impressions` is given. With
  the `dev` or `full` preset, the preset user and ad counts are used.
- `--size custom` without `--impressions` exits with an error:
  `Must specify --size or --impressions`. Use `--impressions` (with optional
  `--size custom`) to request a custom size.

---

## 9. Testing and Validation

### 9.1 Automated Test Suite

**Locations and current test counts** (verified by test collection on
January 1, 2027):

- `tests/data/test_synthetic_generator.py`: 55 tests (34 baseline tests, 4 Stage
  2.5 API tests, 13 temporal integration tests, and 4 static regression tests)
- `tests/data/test_temporal.py`: 25 tests for the temporal delta calculation
- `tests/test_generate_synthetic_dataset_cli.py`: 7 CLI tests
- `tests/test_synthetic_generator.py`: 14 tests added in Stage 1.2D
  (timestamp boundaries, CTR calibration, data structure, reproducibility)
- `tests/test_basic.py`: 3 tests
- Full test collection in the current worktree: 258 tests

See `docs/stage-2.5-temporal-effects-specification.md` for the detailed Stage
2.5 test coverage list.

**Coverage areas** (in `tests/data/test_synthetic_generator.py`):

1. Schema validation (columns, types)
2. Referential integrity (user/ad foreign keys)
3. No duplicate impressions in the small 1,000-row sample (exact duplicates are
   still possible in larger samples)
4. Timestamp validity and ordering
5. Binary and mutually exclusive labels
6. CTR within expected range
7. Reproducibility (same seed → same output)
8. Different seeds → different outputs
9. Temporal window boundaries
10. Exclusion of current impression
11. Statistical sanity (power-law distributions)
12. Configuration validation

**Run Tests**:

```bash
# Fast unit tests
pytest tests/data/test_synthetic_generator.py -m unit

# All tests including slow integration tests
pytest tests/data/test_synthetic_generator.py

# Specific test
pytest tests/data/test_synthetic_generator.py::test_reproducibility_same_seed
```

### 9.2 Expected Test Results

**All Unit Tests**: Should pass

**Integration Tests**: May be slow (~30–60 seconds for 100K dataset)

**Coverage**: No measured line-coverage percentage is recorded for the
generator. An earlier claim of >95% coverage was not supported by a measured
report and was removed.

---

## 10. File Specifications

### 10.1 File Sizes (Approximate)

**Development Dataset (100K impressions)** (observed for the committed seed-42
baseline):

- `raw_sample.csv`: ~2.0 MB
- `user_profile.csv`: ~228 KB
- `ad_feature.csv`: ~118 KB
- **Total**: ~2.4 MB

**Full Dataset (1M impressions)**:

- Not generated during the audit; file sizes are UNVERIFIED and will vary with
  configuration and seed.

### 10.2 CSV Format

- **Delimiter**: Comma (`,`)
- **Header**: Yes (first row contains column names)
- **Quote Character**: Double quote (`"`) for fields containing commas
- **Line Terminator**: CRLF (`\r\n`) on Windows, LF (`\n`) on Unix
- **Encoding**: UTF-8

---

## 11. Comparison with Real Datasets

### 11.1 vs Tianchi Dataset #56

| Aspect | Tianchi #56 | Synthetic |
|--------|-------------|-----------|
| **Size** | 26.6M impressions | 100K (dev) / 1M (full) |
| **Source** | Real Taobao users | Generated |
| **License** | Restricted | Unrestricted |
| **User Features** | 9 demographics | 9 demographics (matched) |
| **Ad Features** | 6 attributes | 6 attributes (matched) |
| **Timestamps** | Unix seconds | Unix seconds (matched) |
| **Reproducibility** | Fixed | Configurable seed |
| **CTR** | ~8% | Configurable (default 5%) |

### 11.2 vs Criteo Attribution Dataset

| Aspect | Criteo | Synthetic |
|--------|--------|-----------|
| **Size** | 16.5M impressions | 100K (dev) / 1M (full) |
| **Source** | Real Criteo traffic | Generated |
| **License** | CC BY-NC-SA 4.0 | Unrestricted |
| **User Features** | UID only (anonymized) | 9 demographics |
| **Ad Features** | Campaign + 9 categories | 6 attributes |
| **Timestamps** | Relative seconds | Unix seconds |
| **Click Labels** | Retrospective | Retrospective |

---

## 12. Next Steps

**Phase 1 (Stage 1.2 baseline)**:

- ✅ Generate 100K development dataset
- ✅ Validate with comprehensive test suite
- ⬜ Exploratory Data Analysis (EDA)
- ⬜ Temporal feature engineering
- ⬜ Baseline model training

**Phase 2 (Planned)**:

- ⬜ Generate 1M full dataset
- ⬜ Advanced feature engineering
- ⬜ Model comparison experiments
- ⬜ Validation on Criteo dataset

**Phase 3 (Future)**:

- ⬜ Add conversion labels (synthetic)
- ⬜ Multi-touch attribution simulation
- ⬜ Real-time streaming simulation

---

## 13. References

**Documentation**:

- Project README: `README.md`
- Criteo Dataset Feasibility: `docs/criteo-dataset-feasibility.md`
- Alternative Dataset Research: `docs/alternative-dataset-research.md`
- Stage 2.5 Temporal Effects Specification:
  `docs/stage-2.5-temporal-effects-specification.md`
- Level 2 Feature Engineering Contracts:
  `docs/level2-feature-engineering.md`

**Code**:

- Generator: `src/ctr_platform/data/synthetic_generator.py`
- Temporal Calculation: `src/ctr_platform/data/temporal.py`
- CLI Script: `scripts/generate_synthetic_dataset.py`
- Tests: `tests/data/test_synthetic_generator.py`,
  `tests/data/test_temporal.py`,
  `tests/test_generate_synthetic_dataset_cli.py`,
  `tests/test_synthetic_generator.py`

**Research Question**:

> "Do features updated within seconds predict clicks better than static or
> hourly features?"

---

**Document Version**: 1.2
**Last Updated**: January 1, 2027
**Status**: Historical Stage 1.2 static baseline specification (updated for
Stage 2.5 references; static baseline unchanged)
