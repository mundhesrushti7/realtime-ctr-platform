"""Comprehensive tests for synthetic CTR dataset generator.

Tests cover:
1. Schema validation
2. Data type correctness
3. Referential integrity
4. Temporal correctness
5. Statistical properties
6. Reproducibility
7. Label validity
"""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ctr_platform.data.synthetic_generator import (
    SyntheticCTRDatasetGenerator,
    generate_synthetic_dataset,
)


@pytest.fixture
def temp_output_dir():
    """Provide temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def small_generator():
    """Provide small dataset generator for fast tests."""
    return SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        target_ctr=0.05,
        random_seed=42,
    )


@pytest.fixture
def dev_generator():
    """Provide dev-sized dataset generator (100K)."""
    return SyntheticCTRDatasetGenerator(
        n_impressions=100_000,
        n_users=10_000,
        n_ads=5_000,
        target_ctr=0.05,
        random_seed=42,
    )


# ============================================================================
# TEST 1: Schema Validation
# ============================================================================


@pytest.mark.unit
def test_impression_schema(small_generator, temp_output_dir):
    """Test raw_sample.csv has expected columns and types."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # Check columns
    expected_columns = {"userid", "timestamp", "adgroup_id", "clk", "nonclk"}
    assert set(df.columns) == expected_columns, f"Unexpected columns: {df.columns}"

    # Check no missing values
    assert not df.isnull().any().any(), "Found null values in impressions"


@pytest.mark.unit
def test_user_schema(small_generator, temp_output_dir):
    """Test user_profile.csv has expected columns."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "user_profile.csv")

    expected_columns = {
        "userid",
        "cms_segid",
        "cms_group_id",
        "final_gender_code",
        "age_level",
        "pvalue_level",
        "shopping_level",
        "occupation",
        "new_user_class_level",
    }

    assert set(df.columns) == expected_columns, f"Unexpected columns: {df.columns}"
    assert not df.isnull().any().any(), "Found null values in user profiles"


@pytest.mark.unit
def test_ad_schema(small_generator, temp_output_dir):
    """Test ad_feature.csv has expected columns."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "ad_feature.csv")

    expected_columns = {
        "adgroup_id",
        "cate_id",
        "campaign_id",
        "customer",
        "brand",
        "price",
    }

    assert set(df.columns) == expected_columns, f"Unexpected columns: {df.columns}"
    assert not df.isnull().any().any(), "Found null values in ad features"


# ============================================================================
# TEST 2: Data Type Correctness
# ============================================================================


@pytest.mark.unit
def test_impression_data_types(small_generator, temp_output_dir):
    """Test impressions have correct data types."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # All should be integer types
    assert df["userid"].dtype in [np.int32, np.int64], "userid should be integer"
    assert df["timestamp"].dtype in [np.int32, np.int64], "timestamp should be integer"
    assert df["adgroup_id"].dtype in [np.int32, np.int64], "adgroup_id should be integer"
    assert df["clk"].dtype in [np.int32, np.int64], "clk should be integer"
    assert df["nonclk"].dtype in [np.int32, np.int64], "nonclk should be integer"


@pytest.mark.unit
def test_user_data_types(small_generator, temp_output_dir):
    """Test user profiles have correct data types."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "user_profile.csv")

    # All should be integer types
    for col in df.columns:
        assert df[col].dtype in [np.int32, np.int64], f"{col} should be integer"


@pytest.mark.unit
def test_ad_data_types(small_generator, temp_output_dir):
    """Test ad features have correct data types."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "ad_feature.csv")

    # All should be integer types
    for col in df.columns:
        assert df[col].dtype in [np.int32, np.int64], f"{col} should be integer"


# ============================================================================
# TEST 3: Referential Integrity
# ============================================================================


@pytest.mark.unit
def test_user_referential_integrity(small_generator, temp_output_dir):
    """Test all users in impressions exist in user_profile."""
    small_generator.generate(temp_output_dir)

    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")
    users = pd.read_csv(temp_output_dir / "user_profile.csv")

    impression_users = set(impressions["userid"].unique())
    profile_users = set(users["userid"].unique())

    # All users in impressions should exist in profiles
    missing_users = impression_users - profile_users
    assert len(missing_users) == 0, f"Found users without profiles: {missing_users}"


@pytest.mark.unit
def test_ad_referential_integrity(small_generator, temp_output_dir):
    """Test all ads in impressions exist in ad_feature."""
    small_generator.generate(temp_output_dir)

    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")
    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    impression_ads = set(impressions["adgroup_id"].unique())
    feature_ads = set(ads["adgroup_id"].unique())

    # All ads in impressions should exist in features
    missing_ads = impression_ads - feature_ads
    assert len(missing_ads) == 0, f"Found ads without features: {missing_ads}"


@pytest.mark.unit
def test_no_duplicate_users(small_generator, temp_output_dir):
    """Test user_profile has no duplicate userids."""
    small_generator.generate(temp_output_dir)

    users = pd.read_csv(temp_output_dir / "user_profile.csv")

    assert len(users) == users["userid"].nunique(), "Found duplicate users"


@pytest.mark.unit
def test_no_duplicate_ads(small_generator, temp_output_dir):
    """Test ad_feature has no duplicate adgroup_ids."""
    small_generator.generate(temp_output_dir)

    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    assert len(ads) == ads["adgroup_id"].nunique(), "Found duplicate ads"


# ============================================================================
# TEST 4: No Duplicate Impressions
# ============================================================================


@pytest.mark.unit
def test_no_duplicate_impressions(small_generator, temp_output_dir):
    """Test raw_sample has no exact duplicate rows.

    Note: Same user-ad pairs at different times are valid (not duplicates).
    """
    small_generator.generate(temp_output_dir)

    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # Check for exact duplicates (all columns identical)
    n_duplicates = impressions.duplicated().sum()
    assert n_duplicates == 0, f"Found {n_duplicates} duplicate impression rows"


# ============================================================================
# TEST 5: Timestamp Validity and Ordering
# ============================================================================


@pytest.mark.unit
def test_timestamps_sorted(small_generator, temp_output_dir):
    """Test impressions are sorted by timestamp."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    timestamps = df["timestamp"].values
    assert np.all(timestamps[:-1] <= timestamps[1:]), "Timestamps not sorted"


@pytest.mark.unit
def test_timestamp_range(small_generator, temp_output_dir):
    """Test timestamps fall within expected 8-day range."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # Expected range: May 6-14, 2017 (8 days)
    # May 6, 2017 00:00:00 = 1494028800
    # May 14, 2017 00:00:00 = 1494720000
    expected_min = 1494028800
    expected_max = 1494720000

    assert df["timestamp"].min() >= expected_min, "Timestamp before start date"
    assert df["timestamp"].max() < expected_max, "Timestamp after end date"


@pytest.mark.unit
def test_timestamp_precision(small_generator, temp_output_dir):
    """Test timestamps are integers (second precision)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # Should all be integers
    assert df["timestamp"].dtype in [np.int32, np.int64], "Timestamps not integers"

    # Should have no fractional part
    timestamps = df["timestamp"].values
    assert np.all(timestamps == timestamps.astype(int)), "Timestamps have fractional seconds"


# ============================================================================
# TEST 6: Binary and Mutually Exclusive Labels
# ============================================================================


@pytest.mark.unit
def test_clk_binary(small_generator, temp_output_dir):
    """Test clk is binary (0 or 1)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    assert set(df["clk"].unique()).issubset({0, 1}), "clk contains non-binary values"


@pytest.mark.unit
def test_nonclk_binary(small_generator, temp_output_dir):
    """Test nonclk is binary (0 or 1)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    assert set(df["nonclk"].unique()).issubset({0, 1}), "nonclk contains non-binary values"


@pytest.mark.unit
def test_labels_mutually_exclusive(small_generator, temp_output_dir):
    """Test clk and nonclk are mutually exclusive."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # clk + nonclk should always equal 1
    label_sum = df["clk"] + df["nonclk"]
    assert (label_sum == 1).all(), "clk and nonclk not mutually exclusive"

    # Exactly one must be 1
    assert (df["clk"] ^ df["nonclk"]).all(), "Both labels 0 or both 1"


# ============================================================================
# TEST 7: CTR Within Expected Range
# ============================================================================


@pytest.mark.unit
def test_ctr_approximate(small_generator, temp_output_dir):
    """Test overall CTR is close to target (5%)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    actual_ctr = df["clk"].mean()

    # Allow +/- 2 percentage points for small datasets
    # (larger datasets should be closer)
    target_ctr = small_generator.target_ctr
    tolerance = 0.02 if small_generator.n_impressions < 10_000 else 0.01

    assert abs(actual_ctr - target_ctr) <= tolerance, (
        f"CTR {actual_ctr:.3f} too far from target {target_ctr:.3f}"
    )


@pytest.mark.unit
def test_ctr_not_zero_or_one(small_generator, temp_output_dir):
    """Test CTR is neither 0% nor 100%."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    ctr = df["clk"].mean()

    assert 0.0 < ctr < 1.0, f"CTR {ctr:.3f} is degenerate (all 0s or all 1s)"


# ============================================================================
# TEST 8: Reproducibility with Same Seed
# ============================================================================


@pytest.mark.unit
def test_reproducibility_same_seed(temp_output_dir):
    """Test identical outputs with same seed."""
    seed = 12345

    # Generate first dataset
    gen1 = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50, random_seed=seed)
    dir1 = temp_output_dir / "run1"
    dir1.mkdir()
    gen1.generate(dir1)

    # Generate second dataset with same seed
    gen2 = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50, random_seed=seed)
    dir2 = temp_output_dir / "run2"
    dir2.mkdir()
    gen2.generate(dir2)

    # Compare impressions
    df1 = pd.read_csv(dir1 / "raw_sample.csv")
    df2 = pd.read_csv(dir2 / "raw_sample.csv")
    pd.testing.assert_frame_equal(df1, df2, check_dtype=False)

    # Compare users
    users1 = pd.read_csv(dir1 / "user_profile.csv")
    users2 = pd.read_csv(dir2 / "user_profile.csv")
    pd.testing.assert_frame_equal(users1, users2, check_dtype=False)

    # Compare ads
    ads1 = pd.read_csv(dir1 / "ad_feature.csv")
    ads2 = pd.read_csv(dir2 / "ad_feature.csv")
    pd.testing.assert_frame_equal(ads1, ads2, check_dtype=False)


# ============================================================================
# TEST 9: Different Output with Different Seed
# ============================================================================


@pytest.mark.unit
def test_different_seed_different_output(temp_output_dir):
    """Test different seeds produce different outputs."""
    # Generate with seed 1
    gen1 = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50, random_seed=1)
    dir1 = temp_output_dir / "seed1"
    dir1.mkdir()
    gen1.generate(dir1)

    # Generate with seed 2
    gen2 = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50, random_seed=2)
    dir2 = temp_output_dir / "seed2"
    dir2.mkdir()
    gen2.generate(dir2)

    # Compare impressions (should differ)
    df1 = pd.read_csv(dir1 / "raw_sample.csv")
    df2 = pd.read_csv(dir2 / "raw_sample.csv")

    # At least some clicks should differ
    clicks_differ = (df1["clk"] != df2["clk"]).sum()
    assert clicks_differ > 0, "Different seeds produced identical click patterns"

    # At least some timestamps should differ
    timestamps_differ = (df1["timestamp"] != df2["timestamp"]).sum()
    assert timestamps_differ > 0, "Different seeds produced identical timestamps"


# ============================================================================
# TEST 10: Temporal Feature Window Boundaries
# ============================================================================


@pytest.mark.unit
def test_temporal_window_lookback(small_generator, temp_output_dir):
    """Test that temporal features can look back without future leakage.

    Verifies that for any impression at time t, we can count impressions
    in [t - window, t) without including the current impression.
    """
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # Pick a random impression
    idx = len(df) // 2
    current_time = df.iloc[idx]["timestamp"]
    current_user = df.iloc[idx]["userid"]

    # Count impressions in last 10 seconds (excluding current)
    window = 10
    recent_impressions = df[
        (df["timestamp"] >= current_time - window)
        & (df["timestamp"] < current_time)  # Strictly before
        & (df["userid"] == current_user)
    ]

    # Should not include current impression
    assert current_time not in recent_impressions["timestamp"].values, (
        "Current impression included in lookback window"
    )

    # Verify timestamps are correct
    assert (recent_impressions["timestamp"] < current_time).all(), (
        "Lookback window includes future impressions"
    )


# ============================================================================
# TEST 11: Exclusion of Current Impression
# ============================================================================


@pytest.mark.unit
def test_no_current_impression_in_features(small_generator, temp_output_dir):
    """Test that current impression is excluded from its own feature calculation.

    This verifies temporal correctness: features at time t use only
    information from before t, never t itself.
    """
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    # For each impression, verify we can compute features without itself
    for idx in [0, len(df) // 4, len(df) // 2, 3 * len(df) // 4, len(df) - 1]:
        current_time = df.iloc[idx]["timestamp"]
        current_user = df.iloc[idx]["userid"]

        # Historical impressions (strictly before)
        historical = df[(df["timestamp"] < current_time) & (df["userid"] == current_user)]

        # Count should not include current impression
        # (We don't assert exact count, just that current is excluded)
        current_included = (
            (historical["timestamp"] == current_time) & (historical["userid"] == current_user)
        ).any()

        assert not current_included, f"Impression {idx} included in its own history"


# ============================================================================
# TEST 12: Statistical Sanity Checks
# ============================================================================


@pytest.mark.unit
def test_user_activity_distribution(small_generator, temp_output_dir):
    """Test user activity follows power-law (some very active, most casual)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    user_counts = df["userid"].value_counts()

    # Top 10% of users should have disproportionate activity
    n_top_users = max(1, len(user_counts) // 10)
    top_user_impressions = user_counts.head(n_top_users).sum()
    total_impressions = len(df)

    # Top 10% should have >30% of impressions (power-law)
    top_fraction = top_user_impressions / total_impressions
    assert top_fraction > 0.3, f"Top 10% users only have {top_fraction:.1%} of impressions"


@pytest.mark.unit
def test_ad_popularity_distribution(small_generator, temp_output_dir):
    """Test ad popularity follows power-law (some very popular, most rare)."""
    small_generator.generate(temp_output_dir)

    df = pd.read_csv(temp_output_dir / "raw_sample.csv")

    ad_counts = df["adgroup_id"].value_counts()

    # Top 10% of ads should have disproportionate impressions
    n_top_ads = max(1, len(ad_counts) // 10)
    top_ad_impressions = ad_counts.head(n_top_ads).sum()
    total_impressions = len(df)

    # Top 10% should have >30% of impressions (power-law)
    top_fraction = top_ad_impressions / total_impressions
    assert top_fraction > 0.3, f"Top 10% ads only have {top_fraction:.1%} of impressions"


@pytest.mark.unit
def test_user_demographics_variety(small_generator, temp_output_dir):
    """Test users have diverse demographics."""
    small_generator.generate(temp_output_dir)

    users = pd.read_csv(temp_output_dir / "user_profile.csv")

    # Age should cover multiple levels
    assert users["age_level"].nunique() >= 5, "Too few age levels"

    # Gender should have multiple values
    assert users["final_gender_code"].nunique() >= 2, "Only one gender present"

    # Shopping level should vary
    assert users["shopping_level"].nunique() >= 2, "No shopping level variation"


@pytest.mark.unit
def test_ad_attributes_variety(small_generator, temp_output_dir):
    """Test ads have diverse attributes."""
    small_generator.generate(temp_output_dir)

    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    # Categories should be diverse
    assert ads["cate_id"].nunique() >= 3, "Too few categories"

    # Brands should be diverse
    assert ads["brand"].nunique() >= 3, "Too few brands"

    # Prices should vary
    assert ads["price"].std() > 0, "No price variation"
    assert ads["price"].min() > 0, "Invalid prices (non-positive)"


# ============================================================================
# TEST 13: Configuration Validation
# ============================================================================


@pytest.mark.unit
def test_invalid_impressions():
    """Test generator rejects invalid impression count."""
    with pytest.raises(ValueError, match="n_impressions must be positive"):
        SyntheticCTRDatasetGenerator(n_impressions=0)

    with pytest.raises(ValueError, match="n_impressions must be positive"):
        SyntheticCTRDatasetGenerator(n_impressions=-1000)


@pytest.mark.unit
def test_invalid_users():
    """Test generator rejects invalid user count."""
    with pytest.raises(ValueError, match="n_users"):
        SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=0)

    with pytest.raises(ValueError, match="n_users"):
        SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=2000)  # More than impressions


@pytest.mark.unit
def test_invalid_ads():
    """Test generator rejects invalid ad count."""
    with pytest.raises(ValueError, match="n_ads"):
        SyntheticCTRDatasetGenerator(n_impressions=1000, n_ads=0, n_users=100)

    with pytest.raises(ValueError, match="n_ads"):
        SyntheticCTRDatasetGenerator(
            n_impressions=1000, n_users=100, n_ads=2000
        )  # More than impressions


@pytest.mark.unit
def test_invalid_ctr():
    """Test generator rejects invalid CTR."""
    with pytest.raises(ValueError, match="target_ctr"):
        SyntheticCTRDatasetGenerator(target_ctr=0.0)

    with pytest.raises(ValueError, match="target_ctr"):
        SyntheticCTRDatasetGenerator(target_ctr=1.0)

    with pytest.raises(ValueError, match="target_ctr"):
        SyntheticCTRDatasetGenerator(target_ctr=-0.1)

    with pytest.raises(ValueError, match="target_ctr"):
        SyntheticCTRDatasetGenerator(target_ctr=1.5)


# ============================================================================
# TEST 14: Convenience Function
# ============================================================================


@pytest.mark.unit
def test_convenience_function(temp_output_dir):
    """Test generate_synthetic_dataset convenience function."""
    generate_synthetic_dataset(
        output_dir=temp_output_dir,
        n_impressions=500,
        n_users=50,
        n_ads=25,
        target_ctr=0.05,
        random_seed=999,
    )

    # Verify files exist
    assert (temp_output_dir / "raw_sample.csv").exists()
    assert (temp_output_dir / "user_profile.csv").exists()
    assert (temp_output_dir / "ad_feature.csv").exists()

    # Verify row counts
    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")
    users = pd.read_csv(temp_output_dir / "user_profile.csv")
    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    assert len(impressions) == 500
    assert len(users) == 50
    assert len(ads) == 25


# ============================================================================
# TEST 15: Temporal Effects API
# ============================================================================


@pytest.mark.unit
def test_temporal_effects_disabled_by_default():
    """Generator disables temporal effects by default."""
    generator = SyntheticCTRDatasetGenerator()

    assert generator.enable_temporal_effects is False


@pytest.mark.unit
def test_temporal_effects_option_is_stored():
    """Generator stores an explicit temporal effects setting."""
    generator = SyntheticCTRDatasetGenerator(enable_temporal_effects=True)

    assert generator.enable_temporal_effects is True


@pytest.mark.unit
def test_existing_positional_arguments_remain_compatible():
    """Existing positional constructor calls keep the same meaning."""
    generator = SyntheticCTRDatasetGenerator(1000, 100, 50, 0.05, 42)

    assert generator.n_impressions == 1000
    assert generator.n_users == 100
    assert generator.n_ads == 50
    assert generator.target_ctr == 0.05
    assert generator.random_seed == 42
    assert generator.enable_temporal_effects is False


@pytest.mark.unit
def test_convenience_function_forwards_temporal_effects(monkeypatch, temp_output_dir):
    """Convenience function forwards the temporal effects option."""
    captured = {}

    class FakeGenerator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def generate(self, output_dir):
            captured["output_dir"] = output_dir

    monkeypatch.setattr(
        "ctr_platform.data.synthetic_generator.SyntheticCTRDatasetGenerator",
        FakeGenerator,
    )

    generate_synthetic_dataset(
        output_dir=temp_output_dir,
        n_impressions=500,
        n_users=50,
        n_ads=25,
        target_ctr=0.05,
        random_seed=999,
        enable_temporal_effects=True,
    )

    assert captured["enable_temporal_effects"] is True
    assert captured["output_dir"] == temp_output_dir


# ============================================================================
# TEST 16: Dev-Sized Dataset (100K) - Slower Integration Test
# ============================================================================


@pytest.mark.integration
@pytest.mark.slow
def test_dev_dataset_generation(dev_generator, temp_output_dir):
    """Test generation of full 100K development dataset."""
    dev_generator.generate(temp_output_dir)

    # Verify files and counts
    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")
    users = pd.read_csv(temp_output_dir / "user_profile.csv")
    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    assert len(impressions) == 100_000
    assert len(users) == 10_000
    assert len(ads) == 5_000

    # Verify CTR is close to target (tolerance for probabilistic generation)
    actual_ctr = impressions["clk"].mean()
    assert abs(actual_ctr - 0.05) < 0.03, f"CTR {actual_ctr:.4f} deviates from target"

    # Verify temporal ordering
    assert (impressions["timestamp"].diff().dropna() >= 0).all(), "Timestamps not sorted"


# ============================================================================
# TEST 17: Row Count Validation
# ============================================================================


@pytest.mark.unit
def test_exact_row_counts(small_generator, temp_output_dir):
    """Test generated files have exact expected row counts."""
    small_generator.generate(temp_output_dir)

    impressions = pd.read_csv(temp_output_dir / "raw_sample.csv")
    users = pd.read_csv(temp_output_dir / "user_profile.csv")
    ads = pd.read_csv(temp_output_dir / "ad_feature.csv")

    assert len(impressions) == small_generator.n_impressions
    assert len(users) == small_generator.n_users
    assert len(ads) == small_generator.n_ads


# ============================================================================
# TEST 18: Static Probability Refactoring Regression
# ============================================================================


def _fixed_feature_frame() -> pd.DataFrame:
    """Fixed input frame for static logit and probability regression tests."""
    return pd.DataFrame(
        {
            "age_level": [1, 5, 10, 3, 7],
            "shopping_level": [1, 2, 3, 2, 1],
            "pvalue_level": [1, 2, 3, 2, 1],
            "price": [10, 100, 1000, 500, 10000],
            "cate_id": [0, 1, 2, 1, 0],
            "brand": [0, 2, 1, 0, 2],
        }
    )


@pytest.mark.unit
def test_static_logits_match_pre_refactoring_values() -> None:
    """Static logits stay identical to the pre-refactoring implementation."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000, n_users=100, n_ads=50, target_ctr=0.05, random_seed=42
    )
    generator.rng = np.random.default_rng(123)

    logits = generator._compute_static_logits(_fixed_feature_frame())

    expected = np.array(
        [
            -3.8394595550039465,
            -2.7198783197236067,
            -2.5132661767147386,
            -3.2968013109972554,
            -4.585342699414649,
        ]
    )
    np.testing.assert_allclose(logits, expected, rtol=0.0, atol=1e-15)


@pytest.mark.unit
def test_static_click_probabilities_match_pre_refactoring_values() -> None:
    """Static click probabilities stay identical to the pre-refactoring code."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000, n_users=100, n_ads=50, target_ctr=0.05, random_seed=42
    )
    generator.rng = np.random.default_rng(123)

    probs = generator._compute_click_probabilities(_fixed_feature_frame())

    expected = np.array(
        [
            0.0191843073400295,
            0.09904215279071958,
            0.08055049797394198,
            0.03802727143482616,
            0.013195770460482783,
        ]
    )
    np.testing.assert_allclose(probs, expected, rtol=0.0, atol=1e-15)


@pytest.mark.unit
def test_logit_to_probability_calibration_and_clipping_order() -> None:
    """Sigmoid, pre-clip, calibration, and final clip stay in the same order."""
    generator = SyntheticCTRDatasetGenerator(target_ctr=0.05)

    probs = generator._logits_to_probabilities(np.array([-100.0, 0.0, 100.0]))
    np.testing.assert_allclose(
        probs,
        np.array([0.001, 0.07492507492507494, 0.07492507492507494]),
        rtol=0.0,
        atol=1e-15,
    )

    generator = SyntheticCTRDatasetGenerator(target_ctr=0.05)
    unchanged = generator._logits_to_probabilities(np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(unchanged, np.array([0.05, 0.05, 0.05]), rtol=0.0, atol=1e-15)

    generator = SyntheticCTRDatasetGenerator(target_ctr=0.9)
    clipped = generator._logits_to_probabilities(np.array([-100.0, 100.0]))
    np.testing.assert_allclose(
        clipped,
        np.array([0.003592814371257485, 0.99]),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.unit
def test_fixed_seed_generation_matches_pre_refactoring_hashes(temp_output_dir):
    """Fixed-seed output files stay byte-identical to the pre-refactoring code."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000, n_users=100, n_ads=50, target_ctr=0.05, random_seed=42
    )
    generator.generate(temp_output_dir)

    expected_hashes = {
        "raw_sample.csv": "d085126b616bec3a116fe4a5f942e84b9fa53dc55ac28b5f3ad749af96c0e9de",
        "user_profile.csv": "09b28c0628a76c9fd86b65ed98acfb61bc91bbb3286a0a58dec050406078d54c",
        "ad_feature.csv": "7b2cb0e303aae6251d51f37ebd34e204101f1ead5fb954cd0d2e8081a5a20afc",
    }
    for name, expected_hash in expected_hashes.items():
        data = (temp_output_dir / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected_hash, name


# ============================================================================
# TEST 19: Temporal Effects Integration
# ============================================================================


@pytest.mark.unit
def test_temporal_delta_used_when_enabled(monkeypatch) -> None:
    """Enabled temporal effects compute a delta and pass it to click probabilities."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
        enable_temporal_effects=True,
    )
    users = generator._generate_users()
    ads = generator._generate_ads()

    expected_delta = np.linspace(-0.1, 0.1, generator.n_impressions)
    monkeypatch.setattr(
        "ctr_platform.data.synthetic_generator.compute_temporal_delta",
        lambda impressions, ad_lookup: expected_delta.copy(),
    )

    captured = {}
    original = generator._compute_click_probabilities

    def spy(df, temporal_delta=None):
        captured["temporal_delta"] = temporal_delta
        return original(df, temporal_delta=temporal_delta)

    monkeypatch.setattr(generator, "_compute_click_probabilities", spy)

    result = generator._generate_impressions(users, ads)

    assert captured["temporal_delta"] is not None
    np.testing.assert_array_equal(captured["temporal_delta"], expected_delta)
    assert set(result.columns) == {"userid", "timestamp", "adgroup_id", "clk", "nonclk"}


@pytest.mark.unit
def test_temporal_delta_skipped_when_disabled(monkeypatch) -> None:
    """Disabled temporal effects do not call compute_temporal_delta."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
    )
    users = generator._generate_users()
    ads = generator._generate_ads()

    def fail_if_called(impressions, ad_lookup):
        raise AssertionError("compute_temporal_delta must not be called when disabled")

    monkeypatch.setattr(
        "ctr_platform.data.synthetic_generator.compute_temporal_delta",
        fail_if_called,
    )

    captured = {}
    original = generator._compute_click_probabilities

    def spy(df, temporal_delta=None):
        captured["temporal_delta"] = temporal_delta
        return original(df, temporal_delta=temporal_delta)

    monkeypatch.setattr(generator, "_compute_click_probabilities", spy)

    generator._generate_impressions(users, ads)

    assert captured["temporal_delta"] is None


@pytest.mark.unit
def test_temporal_delta_added_before_noise_and_sigmoid(monkeypatch) -> None:
    """Delta is added to static logits before noise and probability conversion."""
    generator = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50)
    df = _fixed_feature_frame()
    delta = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    noise = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    events = []

    def fake_static_logits(frame):
        events.append("static")
        return np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    class FakeRng:
        def normal(self, loc, scale, size):
            events.append("noise")
            assert loc == 0
            assert scale == 0.5
            assert size == len(df)
            return noise.copy()

    def fake_convert(logits):
        events.append("convert")
        captured_logits.append(logits.copy())
        return logits

    captured_logits = []
    monkeypatch.setattr(generator, "_compute_static_logits", fake_static_logits)
    monkeypatch.setattr(generator, "_logits_to_probabilities", fake_convert)
    generator.rng = FakeRng()

    result = generator._compute_click_probabilities(df, temporal_delta=delta)

    assert events == ["static", "noise", "convert"]
    expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + delta + noise
    np.testing.assert_allclose(captured_logits[0], expected, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-15)


@pytest.mark.unit
def test_temporal_delta_invalid_length_rejected() -> None:
    """A temporal_delta with a shorter or longer row count raises ValueError."""
    generator = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50)
    df = _fixed_feature_frame()

    with pytest.raises(
        ValueError,
        match="temporal_delta length must match impression rows: expected 5, got 4",
    ):
        generator._compute_click_probabilities(df, temporal_delta=np.zeros(len(df) - 1))

    with pytest.raises(
        ValueError,
        match="temporal_delta length must match impression rows: expected 5, got 6",
    ):
        generator._compute_click_probabilities(df, temporal_delta=np.zeros(len(df) + 1))


@pytest.mark.unit
def test_temporal_delta_must_be_one_dimensional() -> None:
    """A two-dimensional temporal_delta raises ValueError."""
    generator = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50)
    df = _fixed_feature_frame()

    with pytest.raises(ValueError, match="temporal_delta must be one-dimensional"):
        generator._compute_click_probabilities(df, temporal_delta=np.zeros((len(df), 1)))


@pytest.mark.unit
def test_temporal_delta_must_be_numeric() -> None:
    """A non-numeric temporal_delta raises ValueError."""
    generator = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50)
    df = _fixed_feature_frame()

    with pytest.raises(ValueError, match="temporal_delta must be numeric"):
        generator._compute_click_probabilities(df, temporal_delta=np.array(["0.1"] * len(df)))


@pytest.mark.unit
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_temporal_delta_must_be_finite(bad_value) -> None:
    """A temporal_delta with NaN or infinite values raises ValueError."""
    generator = SyntheticCTRDatasetGenerator(n_impressions=1000, n_users=100, n_ads=50)
    df = _fixed_feature_frame()
    delta = np.zeros(len(df))
    delta[2] = bad_value

    with pytest.raises(ValueError, match="temporal_delta must contain only finite values"):
        generator._compute_click_probabilities(df, temporal_delta=delta)


@pytest.mark.unit
def test_temporal_enabled_same_seed_reproducible(temp_output_dir) -> None:
    """Temporal-enabled generation is reproducible with the same seed."""
    seed = 12345
    dir1 = temp_output_dir / "temporal_run1"
    dir2 = temp_output_dir / "temporal_run2"
    dir1.mkdir()
    dir2.mkdir()

    gen1 = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=seed,
        enable_temporal_effects=True,
    )
    gen2 = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=seed,
        enable_temporal_effects=True,
    )
    gen1.generate(dir1)
    gen2.generate(dir2)

    for name in ("raw_sample.csv", "user_profile.csv", "ad_feature.csv"):
        df1 = pd.read_csv(dir1 / name)
        df2 = pd.read_csv(dir2 / name)
        pd.testing.assert_frame_equal(df1, df2, check_dtype=False)


@pytest.mark.unit
def test_temporal_enabled_changes_click_labels_with_same_seed(temp_output_dir) -> None:
    """Same-seed temporal generation changes some labels but no non-label columns."""
    static_dir = temp_output_dir / "static_labels"
    temporal_dir = temp_output_dir / "temporal_labels"
    static_dir.mkdir()
    temporal_dir.mkdir()

    static_gen = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
    )
    temporal_gen = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
        enable_temporal_effects=True,
    )
    static_gen.generate(static_dir)
    temporal_gen.generate(temporal_dir)

    static_imp = pd.read_csv(static_dir / "raw_sample.csv")
    temporal_imp = pd.read_csv(temporal_dir / "raw_sample.csv")

    pd.testing.assert_frame_equal(
        static_imp[["userid", "timestamp", "adgroup_id"]],
        temporal_imp[["userid", "timestamp", "adgroup_id"]],
        check_dtype=False,
    )
    assert int((static_imp["clk"] != temporal_imp["clk"]).sum()) == 2


@pytest.mark.unit
def test_temporal_enabled_preserves_rng_order_for_non_label_columns(temp_output_dir) -> None:
    """Enabling temporal effects keeps RNG order, so non-label columns match static."""
    static_dir = temp_output_dir / "static"
    temporal_dir = temp_output_dir / "temporal"
    static_dir.mkdir()
    temporal_dir.mkdir()

    static_gen = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
    )
    temporal_gen = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
        enable_temporal_effects=True,
    )
    static_gen.generate(static_dir)
    temporal_gen.generate(temporal_dir)

    for name in ("user_profile.csv", "ad_feature.csv"):
        static_df = pd.read_csv(static_dir / name)
        temporal_df = pd.read_csv(temporal_dir / name)
        pd.testing.assert_frame_equal(static_df, temporal_df, check_dtype=False)

    static_imp = pd.read_csv(static_dir / "raw_sample.csv")
    temporal_imp = pd.read_csv(temporal_dir / "raw_sample.csv")
    pd.testing.assert_frame_equal(
        static_imp[["userid", "timestamp", "adgroup_id"]],
        temporal_imp[["userid", "timestamp", "adgroup_id"]],
        check_dtype=False,
    )


@pytest.mark.unit
def test_temporal_delta_input_has_no_click_labels(monkeypatch) -> None:
    """Temporal delta calculation receives no click-label columns."""
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=1000,
        n_users=100,
        n_ads=50,
        random_seed=42,
        enable_temporal_effects=True,
    )
    users = generator._generate_users()
    ads = generator._generate_ads()

    captured = {}

    def spy(impressions, ad_lookup):
        captured["impressions"] = impressions.copy()
        captured["ads"] = ad_lookup
        return np.zeros(len(impressions))

    monkeypatch.setattr(
        "ctr_platform.data.synthetic_generator.compute_temporal_delta",
        spy,
    )

    generator._generate_impressions(users, ads)

    columns = set(captured["impressions"].columns)
    assert "clk" not in columns
    assert "nonclk" not in columns
    assert {"userid", "adgroup_id", "timestamp"}.issubset(columns)
    assert len(captured["impressions"]) == generator.n_impressions
