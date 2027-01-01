# Stage 1.2D Technical Audit - Corrections Report

**Date**: December 30, 2026 (historical report)
**Documentation corrected**: December 31, 2026
**Scope**: Timestamp boundaries, CTR calibration verification, documentation clarification, test coverage
**Status**: CORRECTED — awaiting independent re-review (not yet approved)

> **Correction notice (December 31, 2026)**: An independent read-only audit found
> factual errors in the original version of this report. This version corrects
> them. The main correction is that CTR calibration was **already present** in
> the original committed generator (`d794074`). Stage 1.2D verified and
> preserved it; Stage 1.2D did not introduce it. Historical claims that cannot
> be verified from Git or from the current files are marked **UNVERIFIED**.

---

## Executive Summary

This report documents the investigation and verification of 3 issues identified
in the Stage 1.2D technical audit:

1. **Timestamp Boundary Violations** - Current generator enforces the valid
   range. The claim about an old dataset is historical and UNVERIFIED.
2. **CTR Calibration** - Calibration already existed in commit `d794074`. It was
   verified and preserved. Reproduced calibration results are provided below.
3. **Documentation Overstating Implementation** - Clarified generator vs.
   pipeline responsibilities. Further corrections were applied on
   December 31, 2026.

---

## Issue 1: Timestamp Boundary Violations

### Reported Problem (historical)

The original report claimed that a pre-existing CSV had first timestamp
`1494009002` (May 5, 18:30:02 UTC), 19,798 seconds before May 6, 00:00:00 UTC.

**Status: UNVERIFIED.** `data/raw/` is ignored by Git (`.gitignore` includes
`/data/`). Git has no record of the old CSV, and the old file is no longer
present. The value `1494009002` cannot be reproduced from repository history.

### Reported Root Cause (historical)

The original report said the old CSV came from "old buggy code before a
timestamp fix was implemented".

**Status: UNVERIFIED.** Git history contains only one commit for
`src/ctr_platform/data/synthetic_generator.py`: `d794074`
(`feat(data): add calibrated synthetic CTR dataset generator`). There is no
earlier generator version or timestamp-fix commit in Git. The claim about an
earlier buggy implementation cannot be established from this repository.

### Current Implementation (verified)

`SyntheticCTRDatasetGenerator._generate_timestamps()` in
`src/ctr_platform/data/synthetic_generator.py` (starts at line 285) hard-codes:

- Start: `1494028800` (May 6, 2017 00:00:00 UTC)
- End: `1494720000` (May 14, 2017 00:00:00 UTC, exclusive)

It samples an hour from normalized weights, a day in `[0, 8)`, and minute and
second in `[0, 60)`. It computes
`offset = day * 86400 + hour * 3600 + minute * 60 + second`, then applies
`min(offset, total_seconds - 1)`, sorts the offsets, and adds the start
timestamp. The maximum offset is already `total_seconds - 1`, so the `min` clip
is redundant and no timestamp can reach the end boundary. The code is unchanged
between `d794074` and the current worktree.

### Investigation Scripts (historical)

The original report listed `test_timestamp_issue.py` and
`test_timestamp_full.py` as investigation scripts. These scripts are not in the
repository now. Their outputs (for example, first timestamp `1494029555`) are
historical snapshots and are **UNVERIFIED**.

### Current Verification (reproduced December 31, 2026)

From the on-disk `data/raw/synthetic/raw_sample.csv`:

- Rows: 100,000
- First timestamp: `1494028810` (May 6, 2017 00:00:10 UTC)
- Last timestamp: `1494719979` (May 13, 2017 23:59:39 UTC)
- Timestamp violations outside `[1494028800, 1494720000)`: **0**

Boundary tests were added in `tests/test_synthetic_generator.py`
(`TestTimestampBoundaries`, 3 tests). No generator code change was needed for
timestamp boundaries.

---

## Issue 2: CTR Calibration

### Reported Problem (historical)

The original report claimed that a target CTR of 5.0% produced an actual CTR of
6.84% (ratio 1.37x), with ratios of 1.26–1.35x across seeds.

**Status: UNVERIFIED.** The old dataset that produced 6.84% is not in Git and is
no longer present. These values cannot be reproduced from the current code or
the current dataset. They must not be presented as current results.

### Corrected Root Cause and History

The original report said Stage 1.2D added a calibration step and that the
original generator had no calibration. That is incorrect.

Git commit `d794074` already contained calibration inside
`_compute_click_probabilities()` (lines 427–446 of that commit):

```python
# Convert logits to probabilities
probs = 1 / (1 + np.exp(-logits))

# Clip to reasonable range before calibration
probs = np.clip(probs, 0.001, 0.5)

# Empirical calibration: adjust probabilities to hit target CTR
# This preserves relative ranking while fixing systematic bias
# The cumulative effect of multiple positive features shifts
# the distribution upward, so we calibrate to match target mean
current_mean = probs.mean()
if current_mean > 0.001:  # Avoid division by zero
    # Scale probabilities proportionally to match target
    # This preserves heterogeneity while fixing calibration
    scale_factor = self.target_ctr / current_mean
    probs = probs * scale_factor

    # Re-clip after scaling to ensure valid probabilities
    probs = np.clip(probs, 0.001, 0.99)

return probs
```

The condition `abs(current_mean - self.target_ctr) > 0.01` shown in the original
report **never existed** in the code. It has been removed.

`git log` shows that only `d794074` has ever modified
`synthetic_generator.py`, and `git diff d794074 HEAD` for the generator is
empty. So the committed baseline and `HEAD` have identical calibration logic.

### Current Worktree (uncommitted Stage 2.5 Step 2 refactor)

The current worktree splits the original method without changing behavior:

- `_compute_static_logits(df)` (line 370): base logit and feature effects,
  consuming category and brand RNG draws in the original order.
- `_logits_to_probabilities(logits)` (line 418): sigmoid (line 431), pre-clip
  `[0.001, 0.5]` (line 434), calibration (`current_mean` line 440,
  `if current_mean > 0.001` line 441, `scale_factor` line 444,
  `probs * scale_factor` line 445), final clip `[0.001, 0.99]` (line 448).
- `_compute_click_probabilities(df)` (line 452): calls static logits, adds
  `rng.normal(0, 0.5, size=len(df))`, then calls
  `_logits_to_probabilities`.

**Calibration was verified and preserved. It was not added in Stage 1.2D.**

### Reproduced Verification (December 31, 2026)

Definitions used in all tables below:

- **Expected CTR**: mean predicted click probability (`probs.mean()`). The
  calibration rescales this to equal `target_ctr` (up to floating-point
  rounding).
- **Observed CTR**: fraction of generated impressions with `clk == 1`
  (binomial draws using the predicted probabilities).
- **Ratio**: observed CTR divided by target CTR.

The original report's tables (seeds 4.98%/4.92%/5.03%/4.96%/4.89%; targets
2.95%/4.90%/7.92%/9.85%; baseline 4.90%) did not state reproducible parameters
and did not match the current code. They have been replaced by the following
values, which were reproduced from the current code (same static behavior as
`d794074`).

**Baseline accuracy** (100,000 impressions, 10,000 users, 5,000 ads, target 5%,
seed 42):

- Expected CTR (mean predicted probability): 0.05 (displayed as
  `0.050000000000000`)
- Observed CTR: 4,897 / 100,000 = 0.04897 (4.897%)
- Ratio: 0.9794x

**Multiple seeds** (50,000 impressions, 5,000 users, 2,500 ads, target 5%):

| Seed | Expected CTR | Observed CTR | Ratio |
|------|--------------|--------------|-------|
| 1 | 5.00% | 5.146% (2,573 / 50,000) | 1.0292x |
| 2 | 5.00% | 4.824% (2,412 / 50,000) | 0.9648x |
| 3 | 5.00% | 5.070% (2,535 / 50,000) | 1.0140x |
| 4 | 5.00% | 5.064% (2,532 / 50,000) | 1.0128x |
| 5 | 5.00% | 4.736% (2,368 / 50,000) | 0.9472x |

Average observed-to-target ratio: **0.9936x**. Range: 0.9472x–1.0292x.

**Different targets** (50,000 impressions, 5,000 users, 2,500 ads, seed 42):

| Target | Expected CTR | Observed CTR | Ratio |
|--------|--------------|--------------|-------|
| 3% | 3.00% | 3.052% (1,526 / 50,000) | 1.0173x |
| 5% | 5.00% | 5.022% (2,511 / 50,000) | 1.0044x |
| 8% | 8.00% | 7.878% (3,939 / 50,000) | 0.9848x |
| 10% | 10.00% | 9.992% (4,996 / 50,000) | 0.9992x |

Average observed-to-target ratio: **1.0014x**. Range: 0.9848x–1.0173x.

**Heterogeneity** (100,000 impressions, 10,000 users, 5,000 ads, target 5%,
seed 42):

The original report's "ad-level CTR standard deviation: 0.0124" had no stated
definition and was not reproducible, so it was removed. Reproduced values with
explicit definitions:

- Ads present: 4,081 of the 5,000 configured ads
- Standard deviation of observed ad-level CTR (`clk` mean per `adgroup_id`):
  0.15924. This is noisy because many ads have few impressions.
- Standard deviation of ad-level mean predicted probability (per
  `adgroup_id`): 0.03415.

The test `test_ctr_preserves_heterogeneity` in
`tests/test_synthetic_generator.py` asserts that observed ad-level CTR standard
deviation is greater than 0.01 for this configuration.

---

## Issue 3: Documentation Overstating Implementation

### Problem

The specification suggested the generator **implements** temporal features
(10s/1m/5m/1h click counts, CTRs, recency). The generator creates only raw data
with timestamps. Temporal features belong to the feature engineering pipeline in
later stages.

### Resolution

`docs/synthetic-dataset-specification.md` now clearly separates:

- **What the Generator Produces**: raw impression data, user/ad lookup tables,
  and a data structure suitable for temporal feature computation
- **What the Generator Does NOT Produce**: temporal aggregation features, which
  the feature engineering pipeline will compute later

Additional corrections applied to the specification on December 31, 2026:

- Timestamp generation: direct weighted hour sampling plus uniform
  day/minute/second sampling, not rejection sampling
- Price effect: `log(price + 1)`
- Probability pipeline: sigmoid, clip `[0.001, 0.5]`, calibration, clip
  `[0.001, 0.99]`
- Removed the nonexistent `impression_id` column
- Removed the unconditional no-duplicate guarantee; exact duplicate rows are
  possible (77 in the current 100K baseline)
- Corrected brand-count and price descriptions
- Corrected test locations and counts; removed the unsupported >95% coverage
  claim
- Corrected CLI `--size custom` and `--impressions` behavior
- Marked the document as a historical Stage 1.2 specification and restored
  proper Markdown formatting

---

## Test Coverage Additions

`tests/test_synthetic_generator.py` contains 14 Stage 1.2D tests (committed in
`d794074`):

- `TestTimestampBoundaries` (3 tests): boundary enforcement (10K), large sample
  (100K, seed 123), multiple seeds (1, 42, 123, 999)
- `TestCTRCalibration` (4 tests): accuracy (100K), multiple seeds (1–5, 50K),
  target scaling (3%, 5%, 8%, 10%), heterogeneity (100K)
- `TestDataStructureSupportForTemporalFeatures` (2 tests): timestamp column and
  chronological ordering
- `TestReproducibility` (2 tests): same seed identical, different seeds
  different
- `TestBasicDataQuality` (3 tests): no missing values, row counts, binary clicks

**Test counts (verified by collection on December 31, 2026)**:

| File | Tests |
|------|-------|
| `tests/test_synthetic_generator.py` | 14 |
| `tests/data/test_synthetic_generator.py` | 38 (34 from `d794074` + 4 uncommitted Stage 2.5 Step 2 tests) |
| `tests/test_basic.py` | 3 |
| `tests/data/test_temporal.py` | 25 (uncommitted Stage 2.5 Step 1) |
| Other test files (`tests/features/`, `tests/data/test_validation.py`) | 154 |
| Full collection | 234 |

The original report's "51/51 tests" was a historical count from December 30,
2026, before later stages added tests. It is not the current test count.

**Environment**:

- Current (verified December 31, 2026): Python 3.12.16, pytest 9.2.0,
  Ruff 0.17.8. `pyproject.toml` requires `>=3.12,<3.13`.
- Historical outputs in this report and in the evidence report show Python
  3.14.3 and pytest 9.1.1. Those outputs are historical snapshots and are
  **UNVERIFIED**; Python 3.14.3 is outside the current `requires-python` range.

---

## Decision Summary

1. **Timestamp boundaries**: current generator enforces
   `[1494028800, 1494720000)`; tests verify it. Old-dataset claims are
   historical and UNVERIFIED.
2. **CTR calibration**: already existed in `d794074`; verified and preserved.
   No calibration code was added by Stage 1.2D.
3. **Documentation scope**: corrected in the specification; additional
   documentation corrections applied December 31, 2026.
4. **Tests**: 14 Stage 1.2D tests are in `tests/test_synthetic_generator.py`;
   test counts above reflect current collection.

---

## Files Modified (corrected history)

- `src/ctr_platform/data/synthetic_generator.py`: only commit `d794074` touched
  this file. Stage 1.2D did not add calibration to it. The current worktree has
  an uncommitted Stage 2.5 Step 2 refactor (no behavior change).
- `docs/synthetic-dataset-specification.md`: committed at `d794074` (one
  physical line). Corrected and formatted on December 31, 2026 (uncommitted).
- `tests/test_synthetic_generator.py`: 14 tests, committed at `d794074`.
- `tests/data/test_synthetic_generator.py`: 34 tests at `d794074`; 4
  uncommitted Stage 2.5 Step 2 tests added in the worktree.
- `data/raw/synthetic/*.csv`: regenerated dataset claim is historical and
  **UNVERIFIED** because `data/raw/` is gitignored and has no Git history. The
  current on-disk dataset matches the expected counts, timestamps, and seed-42
  behavior.

---

## Regenerated Dataset Statistics (current on-disk, verified December 31, 2026)

**Configuration**: 100,000 impressions, 10,000 users, 5,000 ads, target CTR
5.0%, seed 42.

| Metric | Value |
|--------|-------|
| Rows | 100,000 |
| First timestamp | 1494028810 (May 6 00:00:10 UTC) |
| Last timestamp | 1494719979 (May 13 23:59:39 UTC) |
| Timestamp violations | 0 |
| Observed CTR | 4,897 / 100,000 = 4.897% |
| Observed-to-target ratio | 0.9794x |
| Expected CTR (mean predicted probability) | 5.00% |
| Exact duplicate rows | 77 |

**Files**: `data/raw/synthetic/raw_sample.csv` (100,000 rows),
`user_profile.csv` (10,000 rows), `ad_feature.csv` (5,000 rows).

---

## Temporary Files (historical)

`test_timestamp_issue.py`, `test_timestamp_full.py`, and
`test_ctr_calibration.py` were listed as temporary investigation scripts. They
are not present in the repository now. No root-level `test_*.py` or
`verify_*.py` files exist in the current worktree. Outputs attributed to those
scripts are historical snapshots and are **UNVERIFIED**.

---

## Lessons Learned

- **Timestamp boundaries**: test boundary conditions. The current generator and
  tests enforce `[1494028800, 1494720000)`.
- **Calibration**: the scaling approach was already part of the committed
  generator. Verify claims against Git history before saying a change was made.
- **Observed vs expected CTR**: the calibrated mean probability matches the
  target. The observed click fraction varies with binomial sampling noise. Report
  them separately.
- **Documentation**: separate what the generator does from what the feature
  pipeline will do.

---

## Next Steps (Out of Scope)

1. Commit documentation changes (not done in this task)
2. Featured temporal work for Stage 2.5 (separate, not part of Stage 1.2D)
3. Exploratory Data Analysis (EDA)
4. Baseline model training

---

## Conclusion

- Timestamp boundaries are enforced by the current generator and tests.
- CTR calibration existed in `d794074`; it was verified and preserved.
- The specification and reports were corrected on December 31, 2026.

**Remaining UNVERIFIED claims**: the old CSV first timestamp `1494009002`, the
old 6.84% CTR, the 51-test Python 3.14.3 run, old temporary-script outputs, and
the removed 0.0124 heterogeneity value. None of these are used as current
evidence.

**Status**: Documentation corrected; awaiting independent re-review. Do not
treat this report as approved.

---

**Report Generated**: December 30, 2026
**Documentation Corrected**: December 31, 2026
**Version**: 1.1 - Corrected
