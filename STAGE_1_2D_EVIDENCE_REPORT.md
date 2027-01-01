# Stage 1.2D Corrections - Evidence Report for Independent Review

**Date**: December 30, 2026 (historical report)
**Documentation corrected**: December 31, 2026
**Review Type**: Read-only evidence collection
**Status**: CORRECTED — awaiting independent re-review (not yet approved)

> **Correction notice (December 31, 2026)**: An independent read-only audit found
> factual errors in the original version of this report. The main correction is
> that CTR calibration was **already present** in commit `d794074` and was
> verified and preserved by Stage 1.2D. It was not newly added. Console outputs
> and script results that can no longer be produced are marked **HISTORICAL
> SNAPSHOT**; claims that cannot be verified are marked **UNVERIFIED**.

---

## Executive Summary

This report collects evidence for the Stage 1.2D corrections:

- **Issue 1**: Timestamp boundaries - current generator and tests enforce
  `[1494028800, 1494720000)`; the old-CSV story is historical and UNVERIFIED.
- **Issue 2**: CTR calibration - calibration already existed in `d794074`; it
  was verified and preserved. Reproduced observed CTR results are included.
- **Issue 3**: Documentation clarity - generator scope documented; further
  corrections applied December 31, 2026.
- **Tests**: 14 Stage 1.2D tests in `tests/test_synthetic_generator.py`; 34
  baseline tests in `tests/data/test_synthetic_generator.py` at `d794074` (38 in
  the current worktree with 4 uncommitted Stage 2.5 Step 2 tests); 234 tests
  collected in total in the current worktree.
- **Stage 2.5 separation**: Stage 2.5 temporal click-probability work is
  separate. It is not part of this evidence. The uncommitted Stage 2.5 Step 2
  split is a behavior-preserving refactor of the static generator.

---

## 1. Corrections Report

See `STAGE_1_2D_CORRECTIONS_REPORT.md` for the corrected report.

Summary:

- **Issue 1**: Timestamp boundary violations - current code enforces the range;
  0 violations in the on-disk dataset. Old CSV claims are historical/UNVERIFIED.
- **Issue 2**: CTR calibration - pre-existing in `d794074`, verified and
  preserved. Baseline observed CTR 4.897% vs 5.0% target (ratio 0.9794x);
  expected (mean predicted) CTR is 5.00%.
- **Issue 3**: Documentation clarity - generator scope documented.
- **Tests**: current worktree collects 234 tests; Stage 1.2D added 14 tests.
- **Quality**: current Ruff check passes and format check reports 35 files
  already formatted (verified December 31, 2026).

---

## 2. `_generate_timestamps()` Implementation

**Location**: `src/ctr_platform/data/synthetic_generator.py` lines 285–368
(unchanged from commit `d794074`, lines 285–368)

```python
def _generate_timestamps(self) -> np.ndarray:
    """Generate timestamps over 8 days with temporal patterns.

    Creates timestamps with:
    - Daily patterns (more activity during day hours)
    - Hourly patterns (some hours more active)
    - Random jitter (not perfectly uniform)

    Returns:
        Array of Unix timestamps (seconds since epoch, UTC)
    """
    # 8 days starting from 2017-05-06 00:00:00 UTC (matching Tianchi schema)
    # Using UTC to avoid timezone issues
    start_timestamp = 1494028800  # May 6, 2017 00:00:00 UTC
    end_timestamp = 1494720000  # May 14, 2017 00:00:00 UTC (8 days later)

    total_seconds = end_timestamp - start_timestamp

    # Generate timestamps with temporal patterns using inverse transform sampling
    # This ensures all timestamps are within the valid range
    timestamps = []

    # Create hourly weights (24 hours)
    hour_weights = np.array(
        [
            0.3,
            0.2,
            0.2,
            0.2,
            0.3,
            0.4,  # 0-5am (low)
            0.6,
            0.8,
            0.9,
            0.95,
            1.0,
            1.0,  # 6-11am (rising)
            0.95,
            0.9,
            0.95,
            0.95,
            0.9,
            0.85,  # 12-5pm (high)
            0.9,
            0.95,
            1.0,
            0.95,
            0.8,
            0.6,  # 6-11pm (evening peak)
        ]
    )

    # Normalize to probabilities
    hour_probs = hour_weights / hour_weights.sum()

    # Generate timestamps by sampling hours then uniform within hours
    for _ in range(self.n_impressions):
        # Sample hour according to activity pattern
        hour = self.rng.choice(24, p=hour_probs)

        # Sample day uniformly
        day = self.rng.integers(0, 8)  # 8 days

        # Sample minute and second uniformly within the hour
        minute = self.rng.integers(0, 60)
        second = self.rng.integers(0, 60)

        # Calculate offset in seconds
        offset = day * 86400 + hour * 3600 + minute * 60 + second

        # Clip to valid range
        offset = min(offset, total_seconds - 1)

        timestamps.append(offset)

    timestamps = np.array(timestamps)

    # Sort timestamps (required for temporal features)
    timestamps = np.sort(timestamps)

    # Convert to Unix timestamps (UTC)
    unix_timestamps = start_timestamp + timestamps

    return unix_timestamps.astype(int)
```

**Key Implementation Details**:

1. Hard-coded boundaries: `[1494028800, 1494720000)` (May 6–14, 2017 UTC).
2. Method is direct weighted sampling: an hour is drawn from normalized hour
   weights, then day, minute, and second are drawn uniformly. It is not
   rejection sampling.
3. `offset = min(offset, total_seconds - 1)` is redundant because the maximum
   possible offset is already `total_seconds - 1` (day 7, 23:59:59).
4. All timestamps are within `[1494028800, 1494720000)`.

---

## 3. Click-Probability Implementation

### 3.1 Historical Implementation (`d794074`, lines 370–446)

In commit `d794074`, `_compute_click_probabilities()` contained the static
logits, noise, sigmoid, clipping, and calibration inline:

- Convert logits to probabilities: line 427
- Pre-calibration clip `[0.001, 0.5]`: line 430
- `current_mean = probs.mean()`: line 436
- `if current_mean > 0.001:`: line 437
- `scale_factor = self.target_ctr / current_mean`: line 440
- `probs = probs * scale_factor`: line 441
- Final clip `[0.001, 0.99]`: line 444

**Calibration already existed in the committed baseline. It was not newly added
by Stage 1.2D.** The original evidence report's statement that calibration was
newly added is corrected here.

### 3.2 Current Worktree (`HEAD` plus uncommitted Stage 2.5 Step 2 split)

Current line references:

| Method | Start line | Purpose |
|--------|-----------|---------|
| `_compute_static_logits` | 370 | Base logit plus feature effects; consumes category and brand RNG draws in original order |
| `_logits_to_probabilities` | 418 | Sigmoid, pre-clip, calibration, final clip |
| `_compute_click_probabilities` | 452 | Calls static logits, adds noise `N(0, 0.5)`, then converts |

Current `_logits_to_probabilities()` (lines 418–450), which holds the
calibration logic unchanged in math and order:

```python
def _logits_to_probabilities(self, logits: np.ndarray) -> np.ndarray:
    """Convert logits to calibrated click probabilities.

    Applies sigmoid, pre-calibration clipping, empirical calibration, and
    the final clip in the existing order.

    Args:
        logits: Array of click logits

    Returns:
        Array of click probabilities (0.0-1.0)
    """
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

Current `_compute_click_probabilities()` (lines 452–477):

```python
logits = self._compute_static_logits(df)

# Add random noise (irreducible uncertainty)
logits += self.rng.normal(0, 0.5, size=len(df))

return self._logits_to_probabilities(logits)
```

The uncommitted Stage 2.5 Step 2 tests in
`tests/data/test_synthetic_generator.py` verify that the static logits,
probabilities, clipping/calibration order, and fixed-seed file hashes match the
pre-refactor code.

**Expected vs observed CTR**:

- **Expected CTR** is the mean predicted probability (`probs.mean()`). After
  calibration it equals `target_ctr` up to floating-point rounding.
- **Observed CTR** is the fraction of impressions with `clk == 1`. It is a
  binomial draw from the probabilities and differs from the target by sampling
  noise.

For 100,000 impressions at target 5%, the expected CTR is 0.05 and the observed
CTR is 4,897 / 100,000 = 0.04897.

---

## 4. Stage 1.2D Tests - Timestamp Boundaries (3 tests)

**Location**: `tests/test_synthetic_generator.py` lines 36–102 (committed at
`d794074`)

```python
class TestTimestampBoundaries:
    """Test that all generated timestamps are within the specified range."""

    @pytest.mark.unit
    def test_timestamp_boundaries_enforced(self, temp_output_dir):
        """Verify all timestamps are within [start_time, end_time)."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=10000,
            n_users=1000,
            n_ads=500,
            random_seed=42,
        )

        # Expected boundaries: May 6, 2017 00:00:00 to May 14, 2017 00:00:00
        start_time = 1494028800  # May 6, 2017 00:00:00 UTC
        end_time = 1494720000  # May 14, 2017 00:00:00 UTC

        # Check all timestamps are within bounds
        assert df["timestamp"].min() >= start_time, (
            f"Minimum timestamp {df['timestamp'].min()} is before start {start_time}"
        )
        assert df["timestamp"].max() < end_time, (
            f"Maximum timestamp {df['timestamp'].max()} is at or after end {end_time}"
        )

        # Verify no violations
        violations = ((df["timestamp"] < start_time) | (df["timestamp"] >= end_time)).sum()
        assert violations == 0, f"Found {violations} timestamps outside valid range"

    @pytest.mark.unit
    def test_timestamp_boundaries_large_sample(self, temp_output_dir):
        """Verify timestamp boundaries with larger sample size."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=100000,
            n_users=10000,
            n_ads=5000,
            random_seed=123,
        )

        start_time = 1494028800
        end_time = 1494720000

        assert df["timestamp"].min() >= start_time
        assert df["timestamp"].max() < end_time

        violations = ((df["timestamp"] < start_time) | (df["timestamp"] >= end_time)).sum()
        assert violations == 0, f"Found {violations} violations in 100K sample"

    @pytest.mark.unit
    def test_timestamp_boundaries_multiple_seeds(self, temp_output_dir):
        """Verify timestamp boundaries are consistent across different seeds."""
        start_time = 1494028800
        end_time = 1494720000

        for seed in [1, 42, 123, 999]:
            df = _generate_and_load(
                temp_output_dir,
                n_impressions=5000,
                n_users=500,
                n_ads=250,
                random_seed=seed,
            )

            assert df["timestamp"].min() >= start_time, f"Seed {seed}: min timestamp violation"
            assert df["timestamp"].max() < end_time, f"Seed {seed}: max timestamp violation"
```

---

## 5. Stage 1.2D Tests - CTR Calibration (4 tests)

**Location**: `tests/test_synthetic_generator.py` lines 105–197 (committed at
`d794074`)

```python
class TestCTRCalibration:
    """Test that CTR calibration produces accurate click-through rates."""

    @pytest.mark.unit
    def test_ctr_calibration_accuracy(self, temp_output_dir):
        """Verify CTR matches target within tight tolerance."""
        target_ctr = 0.05
        tolerance = 0.005  # ±0.5 percentage points

        df = _generate_and_load(
            temp_output_dir,
            n_impressions=100000,
            n_users=10000,
            n_ads=5000,
            target_ctr=target_ctr,
            random_seed=42,
        )

        actual_ctr = df["clk"].mean()
        ratio = actual_ctr / target_ctr

        assert abs(actual_ctr - target_ctr) < tolerance, (
            f"CTR {actual_ctr:.4f} deviates from target {target_ctr} by more than {tolerance}"
        )
        assert 0.95 <= ratio <= 1.05, f"CTR ratio {ratio:.4f} outside acceptable range [0.95, 1.05]"

    @pytest.mark.unit
    def test_ctr_calibration_multiple_seeds(self, temp_output_dir):
        """Verify CTR calibration is consistent across different seeds."""
        target_ctr = 0.05
        tolerance = 0.005

        for seed in [1, 2, 3, 4, 5]:
            df = _generate_and_load(
                temp_output_dir,
                n_impressions=50000,
                n_users=5000,
                n_ads=2500,
                target_ctr=target_ctr,
                random_seed=seed,
            )

            actual_ctr = df["clk"].mean()
            assert abs(actual_ctr - target_ctr) < tolerance, (
                f"Seed {seed}: CTR {actual_ctr:.4f} deviates from target {target_ctr}"
            )

    @pytest.mark.unit
    def test_ctr_scales_with_target(self, temp_output_dir):
        """Verify CTR calibration works for different target values."""
        targets = [0.03, 0.05, 0.08, 0.10]
        tolerance = 0.005

        for target_ctr in targets:
            df = _generate_and_load(
                temp_output_dir,
                n_impressions=50000,
                n_users=5000,
                n_ads=2500,
                target_ctr=target_ctr,
                random_seed=42,
            )

            actual_ctr = df["clk"].mean()
            ratio = actual_ctr / target_ctr

            assert abs(actual_ctr - target_ctr) < tolerance, (
                f"Target {target_ctr}: CTR {actual_ctr:.4f} deviates by more than {tolerance}"
            )
            assert 0.95 <= ratio <= 1.05, (
                f"Target {target_ctr}: ratio {ratio:.4f} outside [0.95, 1.05]"
            )

    @pytest.mark.unit
    def test_ctr_preserves_heterogeneity(self, temp_output_dir):
        """Verify calibration preserves feature-based CTR variation."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=100000,
            n_users=10000,
            n_ads=5000,
            target_ctr=0.05,
            random_seed=42,
        )

        # Group by ad_id and check CTR variance
        ad_ctrs = df.groupby("adgroup_id")["clk"].mean()

        # There should be meaningful variation across ads
        assert ad_ctrs.std() > 0.01, "CTR calibration appears to have flattened feature effects"

        # But overall mean should still match target
        assert abs(df["clk"].mean() - 0.05) < 0.005
```

These tests check **observed** CTR (`df["clk"].mean()`). Calibration sets the
**expected** CTR (mean predicted probability) to the target. The observed CTR
moves around the target by binomial sampling noise, so the tests use a
tolerance.

---

## 6. Dataset Timestamps

**Historical snapshot (December 30, 2026)**: The script `verify_dataset.py` is
no longer present in the repository. Its reported output was:

```text
Dataset Statistics:
  Rows: 100,000
  First timestamp: 1494028810
    -> UTC: 2017-05-06 00:00:10
  Last timestamp: 1494719979
    -> UTC: 2017-05-13 23:59:39

Boundary Verification:
  Expected range: [1494028800, 1494720000)
  Violations: 0
  Status: PASS

CTR Statistics:
  Actual CTR: 0.0490
  Target CTR: 0.0500
  Ratio: 0.9794x
```

**Reproduced directly from the on-disk CSV (December 31, 2026)**:

- Rows: 100,000
- First timestamp: `1494028810` = May 6, 2017 00:00:10 UTC (within bounds)
- Last timestamp: `1494719979` = May 13, 2017 23:59:39 UTC (before end boundary)
- Violations: 0 of 100,000
- Observed CTR: 4,897 / 100,000 = 0.04897 (4.897%)
- Target CTR: 0.05 (expected CTR is 0.05)
- Observed-to-target ratio: 0.9794x
- Exact duplicate rows: 77
- Columns: `userid`, `timestamp`, `adgroup_id`, `clk`, `nonclk` (no
  `impression_id`)

---

## 7. Observed CTR Values - Multiple Seeds and Targets

**Historical command**: `verify_ctr_calibration.py` is no longer present in the
repository. The tables below were reproduced from the current code on
December 31, 2026 with the stated parameters. The code's static click
probability behavior is unchanged from `d794074`.

**Metric definitions**:

- **Expected CTR**: mean predicted click probability. It equals the target
  (up to floating-point rounding).
- **Observed CTR**: fraction of impressions with `clk == 1`.
- **Ratio**: observed CTR divided by target CTR.

### Test 1: Multiple Seeds (target=5%, n=50,000, users=5,000, ads=2,500)

| Seed | Expected CTR | Observed CTR | Percentage | Ratio |
|------|--------------|--------------|-----------|-------|
| 1 | 5.00% | 0.05146 (2,573 / 50,000) | 5.146% | 1.0292x |
| 2 | 5.00% | 0.04824 (2,412 / 50,000) | 4.824% | 0.9648x |
| 3 | 5.00% | 0.05070 (2,535 / 50,000) | 5.070% | 1.0140x |
| 4 | 5.00% | 0.05064 (2,532 / 50,000) | 5.064% | 1.0128x |
| 5 | 5.00% | 0.04736 (2,368 / 50,000) | 4.736% | 0.9472x |

**Summary**:

- Average ratio: **0.9936x**
- Min ratio: 0.9472x
- Max ratio: 1.0292x
- All within ±5% tolerance

The original report listed slightly different rows (4.98%, 4.92%, 5.03%,
4.96%, 4.89%) without stating sample sizes. Those values were not reproducible
and have been replaced by the reproduced values above.

### Test 2: Different Target CTRs (seed=42, n=50,000, users=5,000, ads=2,500)

| Target | Expected CTR | Observed CTR | Percentage | Ratio |
|--------|--------------|--------------|-----------|-------|
| 3% | 3.00% | 0.03052 (1,526 / 50,000) | 3.052% | 1.0173x |
| 5% | 5.00% | 0.05022 (2,511 / 50,000) | 5.022% | 1.0044x |
| 8% | 8.00% | 0.07878 (3,939 / 50,000) | 7.878% | 0.9848x |
| 10% | 10.00% | 0.09992 (4,996 / 50,000) | 9.992% | 0.9992x |

**Summary**:

- Average ratio: **1.0014x**
- Min ratio: 0.9848x
- Max ratio: 1.0173x
- All within ±5% tolerance

The original report listed slightly different rows (2.95%, 4.90%, 7.92%,
9.85%). Those values were not reproducible and have been replaced by the
reproduced values above.

### Heterogeneity (100,000 impressions, 10,000 users, 5,000 ads, target 5%, seed 42)

- Ads present: 4,081
- Standard deviation of observed ad-level CTR (`clk` mean per `adgroup_id`):
  0.15924
- Standard deviation of ad-level mean predicted probability (per
  `adgroup_id`): 0.03415

The earlier value "ad-level CTR standard deviation: 0.0124" had no stated
definition and is removed.

---

## 8. Test Suite Snapshot - `tests/data/`

**Historical snapshot (December 30, 2026)**: Run recorded as Python 3.14.3,
pytest 9.1.1, 34 tests in `tests/data/test_synthetic_generator.py` collected
and passed. That environment is **UNVERIFIED** and differs from the current
environment (Python 3.12.16, pytest 9.2.0; `pyproject.toml` requires
`>=3.12,<3.13`).

**Current collection (December 31, 2026)**:

- `tests/data/test_synthetic_generator.py`: 38 tests (34 baseline from
  `d794074` + 4 uncommitted Stage 2.5 Step 2 regression tests)
- `tests/test_synthetic_generator.py`: 14 tests
- `tests/test_basic.py`: 3 tests
- `tests/data/test_temporal.py`: 25 tests (uncommitted Stage 2.5 Step 1)
- Full collection: 234 tests

The full suite was not re-run during this documentation correction; only test
collection was verified. The historical "51 passed" result is a December 30
snapshot and is not a current test count.

---

## 9. Full Test Suite Snapshot (Historical)

**Historical snapshot (December 30, 2026)**: Run recorded as 51 passed on
Python 3.14.3, pytest 9.1.1: 34 tests in `tests/data/`, 3 in
`tests/test_basic.py`, and 14 in `tests/test_synthetic_generator.py`.

This is a historical snapshot and is **UNVERIFIED** in the current environment.
Current full collection is 234 tests because later stages added validation,
feature, and temporal test files.

---

## 10. Ruff Linter

**Historical snapshot (December 30, 2026)**: "All checks passed!" on the core
code.

**Verified December 31, 2026**:

- Command: `uv run ruff check src/ tests/ scripts/`
- Result: `All checks passed!` (exit 0)

---

## 11. Ruff Format Check

**Historical snapshot (December 30, 2026)**: "15 files already formatted".

**Verified December 31, 2026**:

- Command: `uv run ruff format --check src/ tests/ scripts/`
- Result: `35 files already formatted` (exit 0)

---

## 12. Temporary Files Status

**Historical snapshot (December 30, 2026)**: The evidence report referenced
`verify_ctr_calibration.py`, `verify_dataset.py`, and `verify_file_counts.py`,
and listed `test_timestamp_issue.py`, `test_timestamp_full.py`, and
`test_ctr_calibration.py` as removed.

**Current status (December 31, 2026)**: No root-level `*.py` files exist. None
of these verification or investigation scripts are present. Their outputs are
historical snapshots and are **UNVERIFIED**.

---

## 13. Dataset File Counts

**Historical command**: `verify_file_counts.py` is no longer present.

**Verified from the on-disk CSVs (December 31, 2026)**:

| File | Expected | Actual |
|------|----------|--------|
| `data/raw/synthetic/raw_sample.csv` | 100,000 | 100,000 |
| `data/raw/synthetic/user_profile.csv` | 10,000 | 10,000 |
| `data/raw/synthetic/ad_feature.csv` | 5,000 | 5,000 |

---

## 14. Summary of Corrections

### Issue 1: Timestamp Boundary Violations

- **Historical claim**: old CSV started at `1494009002`, from "buggy code".
  **UNVERIFIED** (dataset is gitignored; no earlier generator exists in Git).
- **Current state**: generator enforces `[1494028800, 1494720000)`. On-disk
  dataset has first `1494028810`, last `1494719979`, 0 violations.
- **Tests**: 3 timestamp boundary tests in
  `tests/test_synthetic_generator.py`.

### Issue 2: CTR Calibration

- **Corrected history**: calibration already existed in `d794074`. Stage 1.2D
  verified and preserved it.
- **Removed**: the nonexistent condition `abs(current_mean - self.target_ctr) >
  0.01` and the unverified 6.84% / 1.37x old-CSV claim.
- **Current evidence**: expected CTR equals target; observed CTR values are in
  Section 7. Baseline observed CTR is 4.897% at target 5% (ratio 0.9794x).
- **Tests**: 4 CTR calibration tests in `tests/test_synthetic_generator.py`.

### Issue 3: Documentation

- **Specification**: corrected timestamp method, price formula, probability
  pipeline, removed `impression_id` and duplicate guarantee, corrected
  distributions, tests, and CLI notes; formatted as Markdown.
- **Reports**: corrected calibration history, experiment tables, environment,
  test counts, and stale line/method names.

---

## 15. Conclusion

- **Timestamp boundaries**: enforced by current generator and tests.
- **CTR calibration**: pre-existing in `d794074`; verified and preserved.
- **Documentation**: specification and both reports corrected on
  December 31, 2026.

**Remaining UNVERIFIED claims**:

- Old CSV first timestamp `1494009002`
- Old dataset observed CTR 6.84% (ratio 1.37x)
- Historical investigation script outputs (for example timestamp `1494029555`)
- Historical 51-test Python 3.14.3 / pytest 9.1.1 run
- Removed ad-level CTR standard deviation 0.0124

**Stage 2.5 separation**: Stage 2.5 temporal click-probability generation is
separate from this Stage 1.2D evidence. The uncommitted Stage 2.5 Step 2 split
in `synthetic_generator.py` preserves the static baseline behavior; temporal
dataset variants and manifests are out of scope here.

**Status**: Documentation corrected; awaiting independent re-review. Not yet
approved.

---

**Evidence Report Generated**: December 30, 2026
**Documentation Corrected**: December 31, 2026
**Version**: 1.1 - Corrected
