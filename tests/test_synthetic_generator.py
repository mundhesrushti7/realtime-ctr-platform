"""Tests for the synthetic data generator.

This test suite verifies:
1. Timestamp boundaries are strictly enforced
2. CTR calibration matches target values
3. Data structure and reproducibility
4. Support for temporal feature computation (structure, not implementation)
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ctr_platform.data.synthetic_generator import SyntheticCTRDatasetGenerator


@pytest.fixture
def temp_output_dir():
    """Create a temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


def _generate_and_load(temp_output_dir, **kwargs):
    """Helper to generate data and load raw_sample.csv."""
    generator = SyntheticCTRDatasetGenerator(**kwargs)
    generator.generate(temp_output_dir)
    return pd.read_csv(Path(temp_output_dir) / "raw_sample.csv")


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


class TestDataStructureSupportForTemporalFeatures:
    """Test that generated data structure supports temporal feature computation.

    Note: These tests verify the data has the necessary structure (timestamps,
    impression_id) to support temporal lookback features. The generator does NOT
    compute temporal features itself - that is handled by the feature engineering
    pipeline.
    """

    @pytest.mark.unit
    def test_data_has_timestamp_column(self, temp_output_dir):
        """Verify generated data includes timestamp column."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=1000,
            n_users=100,
            n_ads=50,
            random_seed=42,
        )

        assert "timestamp" in df.columns, "Generated data missing timestamp column"
        assert df["timestamp"].dtype == np.int64, "Timestamp should be int64 (Unix time)"

    @pytest.mark.unit
    def test_timestamps_are_chronologically_sortable(self, temp_output_dir):
        """Verify timestamps enable chronological ordering for lookback windows."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=5000,
            n_users=500,
            n_ads=250,
            random_seed=42,
        )

        # Data should already be sorted by timestamp
        # Verify sorting is stable and meaningful
        assert (
            df["timestamp"].is_monotonic_increasing or (df["timestamp"].diff().dropna() >= 0).all()
        ), "Timestamps should support chronological ordering"


class TestReproducibility:
    """Test that generation is reproducible with the same seed."""

    @pytest.mark.unit
    def test_same_seed_produces_identical_data(self, temp_output_dir):
        """Verify same seed produces identical datasets."""
        seed = 42
        n_impressions = 10000

        # Generate first dataset
        df1 = _generate_and_load(
            temp_output_dir,
            n_impressions=n_impressions,
            n_users=1000,
            n_ads=500,
            random_seed=seed,
        )

        # Generate second dataset with same seed (overwrite temp_output_dir)
        df2 = _generate_and_load(
            temp_output_dir,
            n_impressions=n_impressions,
            n_users=1000,
            n_ads=500,
            random_seed=seed,
        )

        # Verify identical
        pd.testing.assert_frame_equal(df1, df2)

    @pytest.mark.unit
    def test_different_seeds_produce_different_data(self, temp_output_dir):
        """Verify different seeds produce different datasets."""
        n_impressions = 10000

        df1 = _generate_and_load(
            temp_output_dir,
            n_impressions=n_impressions,
            n_users=1000,
            n_ads=500,
            random_seed=42,
        )

        df2 = _generate_and_load(
            temp_output_dir,
            n_impressions=n_impressions,
            n_users=1000,
            n_ads=500,
            random_seed=123,
        )

        # Verify different (at least clicks should differ)
        assert not df1["clk"].equals(df2["clk"]), "Different seeds should produce different data"


class TestBasicDataQuality:
    """Test basic data quality properties."""

    @pytest.mark.unit
    def test_no_missing_values(self, temp_output_dir):
        """Verify generated data has no missing values."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=10000,
            n_users=1000,
            n_ads=500,
            random_seed=42,
        )

        assert df.isnull().sum().sum() == 0, "Generated data should have no missing values"

    @pytest.mark.unit
    def test_correct_sample_size(self, temp_output_dir):
        """Verify generator produces requested number of samples."""
        for n_impressions in [100, 1000, 10000]:
            df = _generate_and_load(
                temp_output_dir,
                n_impressions=n_impressions,
                n_users=min(100, n_impressions),
                n_ads=min(50, n_impressions),
                random_seed=42,
            )

            assert len(df) == n_impressions, f"Expected {n_impressions} samples, got {len(df)}"

    @pytest.mark.unit
    def test_click_values_are_binary(self, temp_output_dir):
        """Verify click column contains only 0 and 1."""
        df = _generate_and_load(
            temp_output_dir,
            n_impressions=10000,
            n_users=1000,
            n_ads=500,
            random_seed=42,
        )

        assert set(df["clk"].unique()).issubset({0, 1}), "Click column should only contain 0 and 1"
        assert df["clk"].dtype in [np.int64, np.int32], "Click column should be integer type"
