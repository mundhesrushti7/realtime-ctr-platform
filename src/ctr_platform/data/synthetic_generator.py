"""Synthetic CTR dataset generator for development and testing.

This module generates realistic synthetic ad impression data with configurable
statistical properties and temporal patterns. The data is designed to support
research on temporal feature engineering for click prediction.

Key Design Principles:
1. Reproducibility: Fixed random seed produces identical outputs
2. Temporal Correctness: Supports point-in-time feature calculations
3. Statistical Realism: Power-law distributions, heterogeneous behavior
4. Research Validity: Click prediction is non-trivial, no perfect rules

Limitations:
- Synthetic data does not represent real-world user behavior
- Statistical patterns are simplified approximations
- Cannot establish real-world model generalization
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ctr_platform.data.temporal import compute_temporal_delta


class SyntheticCTRDatasetGenerator:
    """Generate synthetic CTR dataset with realistic statistical patterns.

    This generator creates three files:
    1. raw_sample.csv: Impression events with timestamps and labels
    2. ad_feature.csv: Ad attributes (category, brand, price, etc.)
    3. user_profile.csv: User demographics and profiles

    The generator produces power-law distributed user activity, skewed ad
    popularity, temporal patterns, and probabilistic click relationships.

    Attributes:
        n_impressions: Total number of impression events
        n_users: Number of unique users
        n_ads: Number of unique ads (adgroups)
        target_ctr: Target overall click-through rate (default 0.05)
        random_seed: Random seed for reproducibility (default 42)
        enable_temporal_effects: Whether to include temporal effects in click
            probabilities (default False)
    """

    def __init__(
        self,
        n_impressions: int = 100_000,
        n_users: int = 10_000,
        n_ads: int = 5_000,
        target_ctr: float = 0.05,
        random_seed: int = 42,
        enable_temporal_effects: bool = False,
    ):
        """Initialize synthetic dataset generator.

        Args:
            n_impressions: Total number of impressions to generate
            n_users: Number of unique users
            n_ads: Number of unique ads (adgroups)
            target_ctr: Target overall CTR (0.0 to 1.0)
            random_seed: Random seed for reproducibility
            enable_temporal_effects: Whether to include temporal effects in click
                probabilities (default False)

        Raises:
            ValueError: If parameters are invalid
        """
        if n_impressions <= 0:
            raise ValueError(f"n_impressions must be positive, got {n_impressions}")
        if n_users <= 0 or n_users > n_impressions:
            raise ValueError(f"n_users must be in (0, {n_impressions}], got {n_users}")
        if n_ads <= 0 or n_ads > n_impressions:
            raise ValueError(f"n_ads must be in (0, {n_impressions}], got {n_ads}")
        if not 0.0 < target_ctr < 1.0:
            raise ValueError(f"target_ctr must be in (0, 1), got {target_ctr}")

        self.n_impressions = n_impressions
        self.n_users = n_users
        self.n_ads = n_ads
        self.target_ctr = target_ctr
        self.random_seed = random_seed
        self.enable_temporal_effects = enable_temporal_effects

        # Initialize random state
        self.rng = np.random.default_rng(random_seed)

    def generate(self, output_dir: Path) -> None:
        """Generate complete synthetic dataset.

        Creates three CSV files in the specified output directory:
        - raw_sample.csv
        - ad_feature.csv
        - user_profile.csv

        Args:
            output_dir: Directory to write generated files

        Raises:
            OSError: If directory creation or file writing fails
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate components
        print(f"Generating {self.n_impressions:,} impressions...")
        print(f"Users: {self.n_users:,}, Ads: {self.n_ads:,}, Target CTR: {self.target_ctr:.1%}")

        users = self._generate_users()
        ads = self._generate_ads()
        impressions = self._generate_impressions(users, ads)

        # Write files
        users_path = output_dir / "user_profile.csv"
        ads_path = output_dir / "ad_feature.csv"
        impressions_path = output_dir / "raw_sample.csv"

        users.to_csv(users_path, index=False)
        ads.to_csv(ads_path, index=False)
        impressions.to_csv(impressions_path, index=False)

        print("\nGenerated files:")
        print(f"  {users_path} ({len(users):,} rows)")
        print(f"  {ads_path} ({len(ads):,} rows)")
        print(f"  {impressions_path} ({len(impressions):,} rows)")
        print(f"\nActual CTR: {impressions['clk'].mean():.4f}")

    def _generate_users(self) -> pd.DataFrame:
        """Generate user profile data.

        Creates diverse user demographics with realistic distributions:
        - Age levels: 1-10 (1=youngest, 10=oldest)
        - Gender: 0 (female), 1 (male), 2 (unknown)
        - Purchase value: 1-3 (1=low, 3=high)
        - Shopping level: 1-3 (1=low, 3=high)
        - Occupation: 0 (not working) or 1 (working)
        - New user: 1 (new) or 2 (existing)
        - CMS segments: Various marketing segments

        Returns:
            DataFrame with user profiles
        """
        user_ids = np.arange(1, self.n_users + 1)

        # Age distribution (skewed towards middle ages)
        age_probs = np.array([0.05, 0.08, 0.12, 0.15, 0.18, 0.18, 0.12, 0.07, 0.03, 0.02])
        ages = self.rng.choice(np.arange(1, 11), size=self.n_users, p=age_probs)

        # Gender distribution (balanced with some unknown)
        genders = self.rng.choice([0, 1, 2], size=self.n_users, p=[0.47, 0.47, 0.06])

        # Purchase value and shopping level (correlated)
        pvalues = self.rng.choice([1, 2, 3], size=self.n_users, p=[0.5, 0.35, 0.15])
        # Shopping level correlated with pvalue
        shopping = np.minimum(
            3, pvalues + self.rng.choice([-1, 0, 1], size=self.n_users, p=[0.2, 0.6, 0.2])
        )
        shopping = np.maximum(1, shopping)

        # Occupation (working vs not)
        occupations = self.rng.choice([0, 1], size=self.n_users, p=[0.3, 0.7])

        # New user status (mostly existing)
        new_user = self.rng.choice([1, 2], size=self.n_users, p=[0.15, 0.85])

        # CMS segments (marketing segments)
        cms_segid = self.rng.integers(1, 100, size=self.n_users)
        cms_group_id = self.rng.integers(1, 20, size=self.n_users)

        return pd.DataFrame(
            {
                "userid": user_ids,
                "cms_segid": cms_segid,
                "cms_group_id": cms_group_id,
                "final_gender_code": genders,
                "age_level": ages,
                "pvalue_level": pvalues,
                "shopping_level": shopping,
                "occupation": occupations,
                "new_user_class_level": new_user,
            }
        )

    def _generate_ads(self) -> pd.DataFrame:
        """Generate ad feature data.

        Creates ad attributes with realistic structure:
        - Categories: ~50 unique categories
        - Campaigns: ~1000 campaigns
        - Customers: ~500 advertisers
        - Brands: ~2000 brands
        - Prices: Log-normal distribution (10 to 10000)

        Returns:
            DataFrame with ad features
        """
        adgroup_ids = np.arange(1, self.n_ads + 1)

        # Hierarchical structure: customer -> campaign -> adgroup
        n_customers = max(1, self.n_ads // 10)  # ~10 adgroups per customer
        n_campaigns = max(1, self.n_ads // 5)  # ~5 adgroups per campaign
        n_categories = max(3, self.n_ads // 100)  # ~100 adgroups per category, min 3
        n_brands = max(3, self.n_ads // 2)  # ~2.5 adgroups per brand, min 3

        customers = self.rng.integers(1, n_customers + 1, size=self.n_ads)
        campaigns = self.rng.integers(1, n_campaigns + 1, size=self.n_ads)
        categories = self.rng.integers(1, n_categories + 1, size=self.n_ads)
        brands = self.rng.integers(1, n_brands + 1, size=self.n_ads)

        # Price: log-normal distribution
        log_prices = self.rng.normal(loc=4.0, scale=1.5, size=self.n_ads)
        prices = np.exp(log_prices)
        prices = np.clip(prices, 10, 10000).astype(int)

        return pd.DataFrame(
            {
                "adgroup_id": adgroup_ids,
                "cate_id": categories,
                "campaign_id": campaigns,
                "customer": customers,
                "brand": brands,
                "price": prices,
            }
        )

    def _generate_impressions(self, users: pd.DataFrame, ads: pd.DataFrame) -> pd.DataFrame:
        """Generate impression events with temporal patterns and click labels.

        Process:
        1. Sample users with power-law distribution (some users very active)
        2. Sample ads with power-law distribution (some ads very popular)
        3. Generate timestamps over 8-day period with daily/hourly patterns
        4. Compute click probabilities based on user and ad features
        5. Generate binary click labels

        Args:
            users: User profile DataFrame
            ads: Ad feature DataFrame

        Returns:
            DataFrame with impression events, sorted by timestamp
        """
        # Sample users with power-law distribution (Zipf)
        # Some users are very active, most are casual
        user_probs = self._zipf_distribution(self.n_users, alpha=1.5)
        sampled_users = self.rng.choice(
            users["userid"].values, size=self.n_impressions, p=user_probs
        )

        # Sample ads with power-law distribution
        # Some ads are very popular, most get few impressions
        ad_probs = self._zipf_distribution(self.n_ads, alpha=1.2)
        sampled_ads = self.rng.choice(ads["adgroup_id"].values, size=self.n_impressions, p=ad_probs)

        # Generate timestamps over 8 days with temporal patterns
        timestamps = self._generate_timestamps()

        # Join user and ad features
        impression_df = pd.DataFrame(
            {
                "userid": sampled_users,
                "adgroup_id": sampled_ads,
                "timestamp": timestamps,
            }
        )

        # Merge features
        impression_df = impression_df.merge(users, on="userid", how="left")
        impression_df = impression_df.merge(ads, on="adgroup_id", how="left")

        # Compute optional temporal effect after feature merges
        temporal_delta = None
        if self.enable_temporal_effects:
            temporal_delta = compute_temporal_delta(impression_df, ads)

        # Generate click labels
        click_probs = self._compute_click_probabilities(
            impression_df, temporal_delta=temporal_delta
        )
        clicks = self.rng.binomial(1, click_probs)

        # Create final impression table
        result = pd.DataFrame(
            {
                "userid": impression_df["userid"],
                "timestamp": impression_df["timestamp"],
                "adgroup_id": impression_df["adgroup_id"],
                "clk": clicks,
                "nonclk": 1 - clicks,  # Mutually exclusive
            }
        )

        # Sort by timestamp (critical for temporal features)
        result = result.sort_values("timestamp").reset_index(drop=True)

        return result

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

    def _compute_static_logits(self, df: pd.DataFrame) -> np.ndarray:
        """Compute static click logits from user and ad features.

        The static logit contains the base logit and the feature contributions.
        It does not include random noise. This method consumes the category and
        brand RNG draws in the existing order.

        Args:
            df: DataFrame with merged user and ad features

        Returns:
            Array of static logits
        """
        n = len(df)

        # Base click probability (adjusted to hit target CTR)
        base_logit = np.log(self.target_ctr / (1 - self.target_ctr))

        # Feature contributions (in logit space)
        logits = np.full(n, base_logit)

        # Age effect (middle ages click more)
        age_effect = -0.1 * (df["age_level"] - 5.5) ** 2 + 0.5
        logits += age_effect * 0.3

        # Shopping level effect (high shoppers click more)
        shopping_effect = (df["shopping_level"] - 2) * 0.4
        logits += shopping_effect

        # Purchase value effect
        pvalue_effect = (df["pvalue_level"] - 2) * 0.3
        logits += pvalue_effect

        # Price effect (log-normalized, cheaper items click more)
        log_price = np.log(df["price"] + 1)
        price_effect = -(log_price - 5.0) * 0.2
        logits += price_effect

        # Category effect (some categories more clickable)
        category_effect = self.rng.normal(0, 0.3, size=df["cate_id"].max() + 1)
        logits += category_effect[df["cate_id"].values]

        # Brand effect (some brands more attractive)
        brand_effect = self.rng.normal(0, 0.2, size=df["brand"].max() + 1)
        logits += brand_effect[df["brand"].values]

        return logits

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

    def _compute_click_probabilities(
        self, df: pd.DataFrame, temporal_delta: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute click probabilities based on user and ad features.

        Click probability is influenced by:
        - User demographics (age, shopping level, pvalue)
        - Ad attributes (category, price)
        - User-ad affinity (some combinations more likely)
        - Optional temporal effect (when temporal_delta is provided)
        - Random noise (not perfectly predictable)

        The model is intentionally probabilistic to avoid trivial solutions.

        A calibration step ensures the mean probability matches the target CTR
        while preserving relative differences between impressions.

        Args:
            df: DataFrame with merged user and ad features
            temporal_delta: Optional temporal logit effect per impression row

        Returns:
            Array of click probabilities (0.0-1.0)

        Raises:
            ValueError: If temporal_delta is not one-dimensional, has an invalid
                length, is not numeric, or contains non-finite values
        """
        delta_array = None
        if temporal_delta is not None:
            delta_array = np.asarray(temporal_delta)
            if delta_array.ndim != 1:
                raise ValueError(
                    f"temporal_delta must be one-dimensional, got shape {delta_array.shape}"
                )
            if len(delta_array) != len(df):
                raise ValueError(
                    "temporal_delta length must match impression rows: "
                    f"expected {len(df)}, got {len(delta_array)}"
                )
            if not (
                np.issubdtype(delta_array.dtype, np.integer)
                or np.issubdtype(delta_array.dtype, np.floating)
            ):
                raise ValueError(f"temporal_delta must be numeric, got dtype {delta_array.dtype}")
            if not np.all(np.isfinite(delta_array)):
                raise ValueError("temporal_delta must contain only finite values")

        logits = self._compute_static_logits(df)

        if delta_array is not None:
            logits = logits + delta_array

        # Add random noise (irreducible uncertainty)
        logits += self.rng.normal(0, 0.5, size=len(df))

        return self._logits_to_probabilities(logits)

    def _zipf_distribution(self, n: int, alpha: float = 1.5) -> np.ndarray:
        """Generate Zipf (power-law) distribution for sampling.

        Used to create realistic skewed distributions where a few items
        are very popular and most items are rare.

        Args:
            n: Number of items
            alpha: Power law exponent (higher = more skewed)

        Returns:
            Array of probabilities summing to 1.0
        """
        ranks = np.arange(1, n + 1)
        weights = 1.0 / (ranks**alpha)
        probs = weights / weights.sum()
        return probs


def generate_synthetic_dataset(
    output_dir: str | Path,
    n_impressions: int = 100_000,
    n_users: int = 10_000,
    n_ads: int = 5_000,
    target_ctr: float = 0.05,
    random_seed: int = 42,
    enable_temporal_effects: bool = False,
) -> None:
    """Generate synthetic CTR dataset (convenience function).

    Args:
        output_dir: Directory to write generated files
        n_impressions: Number of impressions to generate
        n_users: Number of unique users
        n_ads: Number of unique ads
        target_ctr: Target CTR (0.0-1.0)
        random_seed: Random seed for reproducibility
        enable_temporal_effects: Whether to include temporal effects in click
            probabilities (default False)
    """
    generator = SyntheticCTRDatasetGenerator(
        n_impressions=n_impressions,
        n_users=n_users,
        n_ads=n_ads,
        target_ctr=target_ctr,
        random_seed=random_seed,
        enable_temporal_effects=enable_temporal_effects,
    )

    generator.generate(Path(output_dir))
