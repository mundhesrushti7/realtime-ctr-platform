# Synthetic Dataset Validation Report

**Stage:** 1.3 - Dataset Validation
**Dataset:** 100K Synthetic CTR Data
**Validation Date:** 2026-12-30
**Status:** ✓ PASSED

## Executive Summary

The 100K synthetic CTR dataset has been validated across three categories:
1. **Structural Integrity** (MUST PASS): All 10 checks passed ✓
2. **Design Consistency**: All design expectations verified ✓
3. **Exploratory Measurements**: Descriptive statistics computed

**Recommendation:** Dataset is READY for feature engineering and modeling.

---

## Dataset Overview

| Component | Rows | Description |
|-----------|------|-------------|
| Impressions | 100,000 | Ad impressions with timestamps, clicks, user/ad IDs |
| Users | 10,000 | User demographic and behavioral features |
| Ads | 5,000 | Ad group attributes (category, price, campaign) |

**Temporal Coverage:** 8 days (691,169 seconds)
**Timestamp Range:** 1494028810 to 1494719979 (Unix epoch)

---

## Category 1: Structural Validation (MUST PASS)

All structural integrity checks **PASSED** ✓

### Schema Validation
- ✓ `raw_sample.csv`: 5 columns with correct data types (int64)
- ✓ `user_profile.csv`: 9 columns with correct data types (int64)
- ✓ `ad_feature.csv`: 6 columns with correct data types (int64)

### Data Integrity
- ✓ **No missing values** in any dataset
- ✓ **Primary keys unique**: `userid` (10,000 unique), `adgroup_id` (5,000 unique)
- ✓ **Foreign keys valid**: All impression `userid` values exist in `user_profile.csv`, all `adgroup_id` values exist in `ad_feature.csv`

### Label Validation
- ✓ **Labels binary**: `clk`, `nonclk` ∈ {0, 1}
- ✓ **Labels mutually exclusive**: `clk + nonclk = 1` for all 100,000 impressions

### Temporal Validation
- ✓ **Timestamps valid integers**: All 100,000 timestamps are valid Unix epoch integers
- ✓ **Timestamps sorted**: Impressions ordered chronologically (required for temporal feature engineering)

---

## Category 2: Design Consistency Diagnostics

### CTR Calibration

**Overall CTR:** 4.90% (4,897 clicks / 100,000 impressions)
**95% Wilson CI:** [4.76%, 5.03%]
**Design Target:** 5.00%
**Result:** Target within confidence interval ✓

**Daily CTR Range:** 4.55% to 5.13% (consistent across 8 days)
**Hourly CTR Range:** 3.72% to 5.40% (expected variation within day)

**Interpretation:** The dataset's overall CTR is statistically consistent with the 5% design target. No evidence of temporal CTR drift.

### Temporal Patterns

**Day Coverage:** 8 of 8 days (expected)
**Hour Coverage:** 24 of 24 hours (expected)

**Daily Distribution Chi-Square Test:**
- χ² = 7.27, df = 7, p = 0.4016
- **Interpretation:** No significant deviation from uniform day sampling (p > 0.05). Days are equally represented.

**Hourly Distribution Chi-Square Test:**
- χ² = 12.68, df = 23, p = 0.9586
- **Interpretation:** No significant deviation from designed hourly weights (p > 0.05). Hourly traffic pattern matches the probabilistic design.

**Daily Impression Counts:**
| Day | Impressions | CTR |
|-----|-------------|-----|
| 1 | 12,541 | 4.66% |
| 2 | 12,496 | 5.17% |
| 3 | 12,498 | 4.54% |
| 4 | 12,721 | 4.98% |
| 5 | 12,484 | 4.65% |
| 6 | 12,491 | 5.08% |
| 7 | 12,303 | 5.13% |
| 8 | 12,466 | 4.97% |

### Feature-CTR Relationships

#### Shopping Level (User Feature)

**Design Expectation:** Monotonic increasing relationship, coefficient +0.4

| Shopping Level | CTR | Impressions |
|----------------|-----|-------------|
| 1 | 2.50% | 24,403 |
| 2 | 4.61% | 57,741 |
| 3 | 9.12% | 17,856 |

**Pattern Verification:** CTR(3) > CTR(2) > CTR(1) ✓
**Interpretation:** The monotonic increasing pattern is confirmed. Higher shopping levels correspond to higher click-through rates as designed.

#### Price-CTR Association (Ad Feature)

**Design Expectation:** Negative association, coefficient -0.2 on log(price)

**Unit of Analysis:** Ad level (n = 4,081 ads)
**Impressions per Ad:** mean = 24.5, median = 3.0
**Spearman ρ(price, ad CTR):** -0.0911 (p < 0.0001)
**Direction:** Negative ✓

**Interpretation:** The Spearman ρ = -0.09 indicates a weak negative monotonic association between price and ad-level CTR. The nominal p-value is small, but it should be interpreted cautiously because repeated observations and clustering may affect the test's uncertainty properties. The direction of the association is consistent with the generator's intended negative price effect.

---

## Category 3: Exploratory Descriptive Measurements

These measurements describe the dataset's distributional properties without imposing pass/fail thresholds.

### User Activity Concentration

**Gini Coefficient:** 0.9591 (very high inequality)
**Top 1% of users:** 84.41% of impressions
**Top 5% of users:** 93.56% of impressions
**Top 10% of users:** 95.77% of impressions
**HHI (Herfindahl-Hirschman Index):** 0.179582

**Power-Law Fit (OLS, descriptive):**
- Estimated exponent: α̂ = 1.27
- Design exponent: α = 1.50
- R² = 0.9615
- Users with impressions > 0: 2,294 of 10,000 (22.94%)
- Users with impressions = 0: 0

**Interpretation:** User activity is highly concentrated, with a small fraction of users receiving the vast majority of impressions. The power-law model fits the observed rank-frequency data well (R² = 0.96). The generator was configured with exponent α = 1.50 for user activity sampling. The OLS descriptive estimate α̂ = 1.27 describes the observed log-rank vs log-count relationship but is not directly interchangeable with the generator's configured parameter. This estimate reflects the realized distribution after impression generation, temporal windowing, and OLS fitting, and does not establish that the generator's configuration is incorrect.

### Ad Activity Concentration

**Gini Coefficient:** 0.8960 (high inequality)
**Top 1% of ads:** 68.47% of impressions
**Top 5% of ads:** 82.70% of impressions
**Top 10% of ads:** 87.56% of impressions
**HHI:** 0.063232

**Power-Law Fit (OLS, descriptive):**
- Estimated exponent: α̂ = 1.23
- Design exponent: α = 1.20
- R² = 0.9848
- Ads with impressions > 0: 4,081 of 5,000 (81.62%)
- Ads with impressions = 0: 0

**Interpretation:** Ad activity is concentrated, though less extreme than user activity. The power-law model fits the observed rank-frequency data very well (R² = 0.98). The generator was configured with exponent α = 1.20 for ad popularity sampling. The OLS descriptive estimate α̂ = 1.23 is close to this configured value. Most ads (82%) received at least one impression during the 8-day period.

---

## Validation Methodology

### Three-Category Framework

1. **Structural Validation (MUST PASS):** Schema, referential integrity, label correctness, temporal ordering. These checks must pass for the dataset to be usable.

2. **Design Consistency Diagnostics:** Verification that generated data matches the design specification (CTR target, feature coefficients, temporal patterns). Uses statistical tests (chi-square, Wilson CI, Spearman correlation) to compare actual vs. expected.

3. **Exploratory Descriptive Measurements:** Distributional properties (concentration, power-law) without arbitrary thresholds. These describe the dataset's characteristics for transparency and future reference.

### Statistical Methods

- **Wilson Confidence Interval:** Exact binomial confidence interval for CTR (more accurate than normal approximation for proportions)
- **Chi-Square Goodness-of-Fit:** Test whether observed temporal distributions match expected frequencies
- **Spearman Rank Correlation:** Non-parametric test for monotonic association between price and CTR
- **OLS Power-Law Fit:** Descriptive linear regression on log-transformed rank-frequency data
- **Gini Coefficient:** Measure of inequality in activity distribution (0 = perfect equality, 1 = maximum inequality)
- **HHI (Herfindahl-Hirschman Index):** Market concentration metric, sum of squared shares

**Statistical Independence Caveat:** The 100,000 impressions include repeated observations from the same users and ads (high concentration: top 1% of users account for 84% of impressions). Standard confidence intervals and statistical test p-values assume independent observations. With repeated measurements and clustering by user/ad, these intervals and p-values may not have their nominal uncertainty properties. The validation results should be interpreted as design consistency checks rather than precise population inference.

### Edge Cases Handled

- **Empty datasets:** Validation functions raise `ValueError` with clear messages
- **Constant values:** Spearman correlation returns `rho = None` for constant price or CTR
- **Insufficient ads:** Price-CTR association requires ≥ 2 ads (1 ad → `rho = None`)
- **Merge validation:** `pandas.merge(..., validate="many_to_one")` enforces referential integrity
- **JSON-safe output:** Undefined statistics (std for n=1, correlation for constant input) represented as `None`
- **Gini arithmetic:** Correct formula applied: [0,0,10] → Gini = 0.6667, [0,0,0,10] → Gini = 0.75

---

## Verification Commands

```bash
# Install development dependencies (includes scipy)
uv sync --extra dev

# Run validation test suite (42 tests)
uv run pytest tests/data/test_validation.py -v

# Run full project test suite (93 tests)
uv run pytest -v

# Validate the 100K synthetic dataset
uv run python scripts/validate_synthetic_dataset.py data/raw/synthetic/ --output validation_results.json

# Check code quality
uv run ruff check .
uv run ruff format --check .
```

---

## Files Created

| File | Description |
|------|-------------|
| `src/ctr_platform/data/validation.py` | Validation functions (Gini, Wilson CI, feature-CTR, price-CTR, structural checks, temporal metrics, power-law fit) |
| `scripts/validate_synthetic_dataset.py` | CLI script to run full validation and generate report |
| `tests/data/test_validation.py` | 42 deterministic unit tests covering edge cases |
| `validation_results.json` | Complete validation results with all computed metrics |
| `docs/synthetic-dataset-validation.md` | This report |

---

## Dependencies Added

- **scipy >= 1.11.0** (added to `[project.optional-dependencies.dev]` in `pyproject.toml`)
  - Used for: `chi2.cdf()` (chi-square p-values), `norm.ppf()` (Wilson CI z-scores), `spearmanr()` (rank correlation)
  - Justification: These statistical tests are standard for validation and not available in numpy/pandas

---

## Conclusion

The 100K synthetic CTR dataset passes all structural integrity checks and matches all design consistency expectations. The dataset exhibits realistic properties:
- High user activity concentration (Gini = 0.96)
- Moderate ad popularity concentration (Gini = 0.90)
- Stable 5% CTR across time
- Confirmed shopping level and price feature relationships

**Status:** VALIDATED ✓
**Next Stage:** 1.4 - Feature Engineering

---

## Appendix: Configuration

The validation script uses the following configuration constants (from `src/ctr_platform/data/validation.py`):

```python
DEFAULT_CONFIG = {
    "target_ctr": 0.05,
    "start_timestamp": 1494028800,
    "end_timestamp": 1494720000,
    "hour_probs": [
        0.0168,
        0.0106,
        0.0098,
        0.0100,
        0.0162,
        0.0225,
        0.0352,
        0.0455,
        0.0530,
        0.0547,
        0.0590,
        0.0540,
        0.0530,
        0.0520,
        0.0510,
        0.0485,
        0.0472,
        0.0515,
        0.0535,
        0.0470,
        0.0450,
        0.0420,
        0.0410,
        0.0410,
    ],
}
```

These values match the synthetic data generator configuration in Stage 1.1-1.2.
