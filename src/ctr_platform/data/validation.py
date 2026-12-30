"""Validation functions for synthetic CTR dataset.

This module provides structural validation, distributional analysis, and
exploratory statistics for the generated synthetic dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, spearmanr

# Schema definitions (verified from generator output)
SCHEMA_RAW_SAMPLE = {
    "userid": "int64",
    "timestamp": "int64",
    "adgroup_id": "int64",
    "clk": "int64",
    "nonclk": "int64",
}

SCHEMA_USER_PROFILE = {
    "userid": "int64",
    "cms_segid": "int64",
    "cms_group_id": "int64",
    "final_gender_code": "int64",
    "age_level": "int64",
    "pvalue_level": "int64",
    "shopping_level": "int64",
    "occupation": "int64",
    "new_user_class_level": "int64",
}

SCHEMA_AD_FEATURE = {
    "adgroup_id": "int64",
    "cate_id": "int64",
    "campaign_id": "int64",
    "customer": "int64",
    "brand": "int64",
    "price": "int64",
}

# Default configuration for 100K development dataset
DEFAULT_CONFIG = {
    "expected_n_impressions": 100_000,
    "expected_n_users": 10_000,
    "expected_n_ads": 5_000,
    "target_ctr": 0.05,
    "start_timestamp": 1494028800,  # May 6, 2017 00:00:00 UTC
    "end_timestamp": 1494720000,  # May 14, 2017 00:00:00 UTC
    "hour_probs": [
        0.3,
        0.2,
        0.2,
        0.2,
        0.3,
        0.4,  # 00-05
        0.6,
        0.8,
        0.9,
        0.95,
        1.0,
        1.0,  # 06-11
        0.95,
        0.9,
        0.95,
        0.95,
        0.9,
        0.85,  # 12-17
        0.9,
        0.95,
        1.0,
        0.95,
        0.8,
        0.6,  # 18-23
    ],
    "user_zipf_alpha": 1.5,
    "ad_zipf_alpha": 1.2,
}


def load_dataset(data_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all three CSV files from directory.

    Args:
        data_dir: Directory containing raw_sample.csv, user_profile.csv, ad_feature.csv

    Returns:
        (impressions, users, ads) DataFrames

    Raises:
        FileNotFoundError: If any CSV file is missing
        pd.errors.EmptyDataError: If any CSV file is empty
    """
    data_dir = Path(data_dir)

    impressions = pd.read_csv(data_dir / "raw_sample.csv")
    users = pd.read_csv(data_dir / "user_profile.csv")
    ads = pd.read_csv(data_dir / "ad_feature.csv")

    return impressions, users, ads


def validate_schema(df: pd.DataFrame, expected_schema: dict[str, str]) -> bool:
    """Validate DataFrame schema (columns and dtypes).

    Args:
        df: DataFrame to validate
        expected_schema: dict mapping column_name -> dtype_string

    Returns:
        True if schema matches exactly, False otherwise
    """
    # Check columns
    if set(df.columns) != set(expected_schema.keys()):
        return False

    # Check dtypes
    for col, expected_dtype in expected_schema.items():
        if str(df[col].dtype) != expected_dtype:
            return False

    return True


def validate_structure(
    impressions: pd.DataFrame, users: pd.DataFrame, ads: pd.DataFrame
) -> dict[str, bool]:
    """Run structural validation checks (MUST PASS category).

    Returns:
        dict with boolean results for each check
    """
    result = {}

    # Schema validation
    result["schema_impressions_valid"] = validate_schema(impressions, SCHEMA_RAW_SAMPLE)
    result["schema_users_valid"] = validate_schema(users, SCHEMA_USER_PROFILE)
    result["schema_ads_valid"] = validate_schema(ads, SCHEMA_AD_FEATURE)

    # Only proceed with other checks if schemas are valid
    if not all(
        [
            result["schema_impressions_valid"],
            result["schema_users_valid"],
            result["schema_ads_valid"],
        ]
    ):
        # Schema failed, set other checks to False
        result["no_missing_values"] = False
        result["primary_keys_unique"] = False
        result["foreign_keys_valid"] = False
        result["labels_binary"] = False
        result["labels_mutually_exclusive"] = False
        result["timestamps_valid_integers"] = False
        result["timestamps_sorted"] = False
        return result

    # Missing values
    result["no_missing_values"] = (
        not impressions.isnull().any().any()
        and not users.isnull().any().any()
        and not ads.isnull().any().any()
    )

    # Primary keys unique
    result["primary_keys_unique"] = (
        not users["userid"].duplicated().any() and not ads["adgroup_id"].duplicated().any()
    )

    # Foreign keys valid
    users_valid = impressions["userid"].isin(users["userid"]).all()
    ads_valid = impressions["adgroup_id"].isin(ads["adgroup_id"]).all()
    result["foreign_keys_valid"] = users_valid and ads_valid

    # Labels binary
    result["labels_binary"] = set(impressions["clk"].unique()).issubset({0, 1}) and set(
        impressions["nonclk"].unique()
    ).issubset({0, 1})

    # Labels mutually exclusive
    result["labels_mutually_exclusive"] = (impressions["clk"] + impressions["nonclk"] == 1).all()

    # Timestamps
    timestamps_result = validate_timestamps_structural(impressions["timestamp"])
    result["timestamps_valid_integers"] = timestamps_result["timestamps_valid_integers"]
    result["timestamps_sorted"] = timestamps_result["timestamps_sorted"]

    return result


def validate_timestamps_structural(timestamps: pd.Series) -> dict[str, bool]:
    """Structural validation of timestamps (no configuration needed).

    Args:
        timestamps: Timestamp series

    Returns:
        dict with validation results

    Raises:
        ValueError: If timestamps series is empty
    """
    if len(timestamps) == 0:
        raise ValueError(
            "timestamps series is empty; cannot validate ordering or bounds. "
            "This indicates an empty impression dataset."
        )

    # Check dtype
    timestamps_valid = timestamps.dtype == "int64"

    # Check ordering
    timestamps_sorted = timestamps.is_monotonic_increasing

    return {
        "timestamps_non_empty": True,
        "timestamps_valid_integers": timestamps_valid,
        "timestamps_sorted": timestamps_sorted,
    }


def validate_timestamps_design(timestamps: pd.Series, config: dict) -> dict:
    """Design consistency validation of timestamps (requires configuration).

    Args:
        timestamps: Timestamp series
        config: dict with 'start_timestamp' and 'end_timestamp' (optional)

    Returns:
        dict with validation results and actual/expected values
    """
    # Handle empty timestamps (defensive)
    if len(timestamps) == 0:
        return {
            "has_config": config.get("start_timestamp") is not None,
            "start_expected": config.get("start_timestamp"),
            "end_expected": config.get("end_timestamp"),
            "start_actual": None,
            "end_actual": None,
            "duration_actual_seconds": None,
            "within_expected_bounds": None,
        }

    # Compute actual range
    start_actual = int(timestamps.min())
    end_actual = int(timestamps.max())
    duration_actual = end_actual - start_actual

    # Check configuration
    start_expected = config.get("start_timestamp")
    end_expected = config.get("end_timestamp")
    has_config = start_expected is not None and end_expected is not None

    # Check bounds if config provided
    if has_config:
        within_bounds = start_actual >= start_expected and end_actual < end_expected
    else:
        within_bounds = None

    return {
        "has_config": has_config,
        "start_expected": start_expected,
        "end_expected": end_expected,
        "start_actual": start_actual,
        "end_actual": end_actual,
        "duration_actual_seconds": duration_actual,
        "within_expected_bounds": within_bounds,
    }


def wilson_confidence_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportion.

    Args:
        successes: Number of successes [0, n]
        n: Number of trials, must be > 0
        alpha: Significance level (default 0.05 for 95% CI), must be in (0, 1)

    Returns:
        (lower, upper) confidence bounds

    Raises:
        ValueError: If inputs are invalid
    """
    # Input validation
    if not isinstance(successes, (int, np.integer)):
        raise ValueError(f"successes must be integer, got {type(successes)}")
    if not isinstance(n, (int, np.integer)):
        raise ValueError(f"n must be integer, got {type(n)}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, n], got {successes} with n={n}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    # Compute z-score from alpha
    z = norm.ppf(1 - alpha / 2)

    p = successes / n

    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return (lower, upper)


def compute_ctr_metrics(impressions: pd.DataFrame, target_ctr: float | None = None) -> dict:
    """Compute CTR metrics with Wilson confidence intervals.

    Args:
        impressions: Impression DataFrame with 'clk' column
        target_ctr: Target CTR for comparison (optional)

    Returns:
        dict with CTR metrics
    """
    n_total = len(impressions)
    n_clicks = int(impressions["clk"].sum())
    overall_ctr = impressions["clk"].mean()

    # Wilson CI
    ci_lower, ci_upper = wilson_confidence_interval(n_clicks, n_total)

    # Daily CTR
    impressions_copy = impressions.copy()
    impressions_copy["day"] = (
        impressions_copy["timestamp"] - impressions_copy["timestamp"].min()
    ) // 86400
    daily_ctr = impressions_copy.groupby("day")["clk"].mean().tolist()

    # Hourly CTR
    impressions_copy["hour"] = (impressions_copy["timestamp"] % 86400) // 3600
    hourly_ctr = impressions_copy.groupby("hour")["clk"].mean().tolist()

    result = {
        "overall_ctr": float(overall_ctr),
        "overall_ci_wilson": [float(ci_lower), float(ci_upper)],
        "daily_ctr": [float(x) for x in daily_ctr],
        "hourly_ctr": [float(x) for x in hourly_ctr],
    }

    if target_ctr is not None:
        result["target_ctr"] = float(target_ctr)
        result["target_in_ci"] = ci_lower <= target_ctr <= ci_upper

    return result


def gini_coefficient(counts: np.ndarray) -> float:
    """Compute Gini coefficient for activity distribution.

    Args:
        counts: Array of non-negative counts

    Returns:
        Gini coefficient in [0, 1]

    Raises:
        ValueError: If array is empty, contains negative values, or total is zero
    """
    if len(counts) == 0:
        raise ValueError("Cannot compute Gini for empty array")

    if np.any(counts < 0):
        raise ValueError("Counts must be non-negative")

    total = np.sum(counts)
    if total == 0:
        raise ValueError("Cannot compute Gini when total is zero (all counts are zero)")

    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)

    numerator = 2 * np.sum(index * sorted_counts)
    denominator = n * total

    return numerator / denominator - (n + 1) / n


def top_k_share(counts: np.ndarray, k_pct: float) -> float:
    """Compute percentage of total from top k% of entities.

    Args:
        counts: Array of counts
        k_pct: Percentage (0-1) of top entities

    Returns:
        Share of total from top k%
    """
    if len(counts) == 0:
        return 0.0

    sorted_counts = np.sort(counts)[::-1]
    k = max(1, int(len(counts) * k_pct))
    return sorted_counts[:k].sum() / counts.sum()


def hhi(counts: np.ndarray) -> float:
    """Compute Herfindahl-Hirschman Index.

    Args:
        counts: Array of non-negative counts

    Returns:
        HHI in [1/n, 1]

    Raises:
        ValueError: If array is empty, contains negative values, or total is zero
    """
    if len(counts) == 0:
        raise ValueError("Cannot compute HHI for empty array")

    if np.any(counts < 0):
        raise ValueError("Counts must be non-negative")

    total = np.sum(counts)
    if total == 0:
        raise ValueError("Cannot compute HHI when total is zero")

    shares = counts / total
    return float(np.sum(shares**2))


def fit_power_law_ols(counts: np.ndarray) -> dict:
    """Descriptive power-law exponent via OLS on log-log data.

    Args:
        counts: Impression counts per entity

    Returns:
        dict with alpha_hat, r_squared, n_positive, n_zero, note
    """
    positive_counts = counts[counts > 0]
    n_zero = int(np.sum(counts == 0))
    n_positive = len(positive_counts)

    if n_positive < 2:
        return {
            "alpha_hat": None,
            "r_squared": None,
            "n_positive": n_positive,
            "n_zero": n_zero,
            "note": "Insufficient positive counts for fitting",
        }

    # Sort descending
    sorted_counts = np.sort(positive_counts)[::-1]

    # Rank-frequency
    ranks = np.arange(1, n_positive + 1)
    log_rank = np.log(ranks)
    log_count = np.log(sorted_counts)

    # OLS fit
    slope, intercept = np.polyfit(log_rank, log_count, deg=1)
    alpha_hat = -slope

    # R²
    log_count_pred = intercept + slope * log_rank
    ss_res = np.sum((log_count - log_count_pred) ** 2)
    ss_tot = np.sum((log_count - log_count.mean()) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "alpha_hat": float(alpha_hat),
        "r_squared": float(r_squared),
        "n_positive": n_positive,
        "n_zero": n_zero,
        "note": "OLS estimate is descriptive diagnostic only",
    }


def compute_concentration_metrics(impressions: pd.DataFrame) -> dict:
    """Compute user and ad activity concentration metrics.

    Args:
        impressions: Impression DataFrame

    Returns:
        dict with Gini, top-k shares, HHI for users and ads
    """
    # User activity
    user_counts = impressions["userid"].value_counts().values

    # Ad activity
    ad_counts = impressions["adgroup_id"].value_counts().values

    return {
        "user_gini": float(gini_coefficient(user_counts)),
        "user_top1pct": float(top_k_share(user_counts, 0.01)),
        "user_top5pct": float(top_k_share(user_counts, 0.05)),
        "user_top10pct": float(top_k_share(user_counts, 0.10)),
        "user_hhi": float(hhi(user_counts)),
        "ad_gini": float(gini_coefficient(ad_counts)),
        "ad_top1pct": float(top_k_share(ad_counts, 0.01)),
        "ad_top5pct": float(top_k_share(ad_counts, 0.05)),
        "ad_top10pct": float(top_k_share(ad_counts, 0.10)),
        "ad_hhi": float(hhi(ad_counts)),
    }


def chi_square_test(observed: np.ndarray, expected: np.ndarray) -> dict:
    """Chi-square goodness-of-fit test.

    Args:
        observed: Observed counts
        expected: Expected counts

    Returns:
        dict with chi2_stat, df, pvalue
    """
    chi2_stat = np.sum((observed - expected) ** 2 / expected)
    df = len(observed) - 1
    pvalue = chi2.sf(chi2_stat, df)

    return {"chi2_stat": float(chi2_stat), "df": df, "pvalue": float(pvalue)}


def compute_temporal_metrics(
    impressions: pd.DataFrame,
    start_expected: int | None,
    end_expected: int | None,
    hour_probs: list | None,
) -> dict:
    """Compute temporal coverage and distribution metrics.

    Args:
        impressions: Impression DataFrame
        start_expected: Expected start timestamp (optional)
        end_expected: Expected end timestamp (optional)
        hour_probs: Expected hourly probabilities (optional)

    Returns:
        dict with temporal metrics
    """
    timestamps = impressions["timestamp"]

    # Timestamp design validation
    timestamp_design = validate_timestamps_design(
        timestamps, {"start_timestamp": start_expected, "end_timestamp": end_expected}
    )

    # Daily coverage
    impressions_copy = impressions.copy()
    impressions_copy["day"] = (timestamps - timestamps.min()) // 86400
    daily_counts = impressions_copy["day"].value_counts().sort_index()
    days_covered = len(daily_counts)

    # Daily chi-square (uniform distribution)
    n_total = len(impressions)
    expected_per_day = n_total / days_covered
    daily_expected = np.full(days_covered, expected_per_day)
    daily_chi2 = chi_square_test(daily_counts.values, daily_expected)

    # Hourly coverage
    impressions_copy["hour"] = (timestamps % 86400) // 3600
    hourly_counts = impressions_copy["hour"].value_counts().sort_index()
    hours_covered = len(hourly_counts)

    # Hourly chi-square (if hour_probs provided)
    if hour_probs is not None and len(hour_probs) == 24:
        hour_probs_array = np.array(hour_probs)
        hour_probs_norm = hour_probs_array / hour_probs_array.sum()
        hourly_expected = n_total * hour_probs_norm
        hourly_chi2 = chi_square_test(hourly_counts.values, hourly_expected)
    else:
        hourly_chi2 = None

    return {
        **timestamp_design,
        "days_covered": days_covered,
        "hours_covered": hours_covered,
        "daily_counts": daily_counts.tolist(),
        "daily_chi2_stat": daily_chi2["chi2_stat"],
        "daily_chi2_pvalue": daily_chi2["pvalue"],
        "hourly_counts": hourly_counts.tolist(),
        "hourly_chi2_stat": hourly_chi2["chi2_stat"] if hourly_chi2 else None,
        "hourly_chi2_pvalue": hourly_chi2["pvalue"] if hourly_chi2 else None,
    }


def compute_feature_ctr(
    impressions: pd.DataFrame,
    users: pd.DataFrame | None,
    ads: pd.DataFrame | None,
    feature_name: str,
    feature_source: str,
) -> dict:
    """Compute CTR by feature levels with Wilson CIs.

    Args:
        impressions: Impression DataFrame
        users: User profile DataFrame (required if feature_source='user')
        ads: Ad feature DataFrame (required if feature_source='ad')
        feature_name: Column name
        feature_source: 'user' or 'ad'

    Returns:
        dict with CTR by feature level

    Raises:
        ValueError: If inputs are invalid or merge validation fails
    """
    if feature_source not in ["user", "ad"]:
        raise ValueError(f"feature_source must be 'user' or 'ad', got {feature_source}")

    if len(impressions) == 0:
        raise ValueError("impressions DataFrame is empty; cannot compute feature-CTR")

    # Merge with validation
    if feature_source == "user":
        if users is None:
            raise ValueError("users DataFrame required for feature_source='user'")
        if len(users) == 0:
            raise ValueError("users DataFrame is empty; cannot compute feature-CTR")
        if feature_name not in users.columns:
            raise ValueError(f"Column {feature_name} not found in users")

        try:
            merged = impressions.merge(
                users[["userid", feature_name]], on="userid", validate="many_to_one"
            )
        except pd.errors.MergeError as e:
            raise ValueError(
                f"Merge validation failed: userid is not unique in users DataFrame. "
                f"Duplicate keys would multiply impression rows. Original error: {e}"
            ) from e
    else:  # 'ad'
        if ads is None:
            raise ValueError("ads DataFrame required for feature_source='ad'")
        if len(ads) == 0:
            raise ValueError("ads DataFrame is empty; cannot compute feature-CTR")
        if feature_name not in ads.columns:
            raise ValueError(f"Column {feature_name} not found in ads")

        try:
            merged = impressions.merge(
                ads[["adgroup_id", feature_name]], on="adgroup_id", validate="many_to_one"
            )
        except pd.errors.MergeError as e:
            raise ValueError(
                f"Merge validation failed: adgroup_id is not unique in ads DataFrame. "
                f"Duplicate keys would multiply impression rows. Original error: {e}"
            ) from e

    if len(merged) == 0:
        raise ValueError(
            f"Merge result is empty; no impressions matched {feature_source}s in lookup table. "
            f"Check referential integrity."
        )

    # Group by feature
    grouped = merged.groupby(feature_name).agg({"clk": ["sum", "count", "mean"]})
    grouped.columns = ["n_clicks", "n_impressions", "ctr"]
    grouped = grouped.reset_index()

    if len(grouped) == 0:
        return {
            "feature_name": feature_name,
            "feature_source": feature_source,
            "levels": [],
            "ctr": [],
            "n_impressions": [],
            "n_clicks": [],
            "ci_lower": [],
            "ci_upper": [],
        }

    # Compute Wilson CIs
    ci_results = [
        wilson_confidence_interval(int(row["n_clicks"]), int(row["n_impressions"]))
        for _, row in grouped.iterrows()
    ]
    ci_lower_list, ci_upper_list = zip(*ci_results, strict=False)

    return {
        "feature_name": feature_name,
        "feature_source": feature_source,
        "levels": grouped[feature_name].tolist(),
        "ctr": grouped["ctr"].tolist(),
        "n_impressions": grouped["n_impressions"].tolist(),
        "n_clicks": grouped["n_clicks"].tolist(),
        "ci_lower": list(ci_lower_list),
        "ci_upper": list(ci_upper_list),
    }


def compute_price_ctr_association(impressions: pd.DataFrame, ads: pd.DataFrame) -> dict:
    """Compute association between ad price and ad-level empirical CTR.

    Args:
        impressions: Impression DataFrame
        ads: Ad feature DataFrame

    Returns:
        dict with Spearman correlation and statistics

    Raises:
        ValueError: If inputs are invalid or merge validation fails
    """
    if len(impressions) == 0:
        raise ValueError("impressions DataFrame is empty; cannot compute price-CTR association")
    if len(ads) == 0:
        raise ValueError("ads DataFrame is empty; cannot compute price-CTR association")

    # Merge with validation
    try:
        merged = impressions.merge(
            ads[["adgroup_id", "price"]], on="adgroup_id", validate="many_to_one"
        )
    except pd.errors.MergeError as e:
        raise ValueError(
            f"Merge validation failed: adgroup_id is not unique in ads DataFrame. "
            f"Duplicate keys would silently multiply impression rows. Original error: {e}"
        ) from e

    if len(merged) == 0:
        raise ValueError(
            "Merge result is empty; no impressions matched ads in lookup table. "
            "Check referential integrity: all adgroup_id in impressions must exist in ads."
        )

    # Aggregate by ad
    agg_dict = {"clk": ["sum", "count"], "price": "first"}
    ad_stats = merged.groupby("adgroup_id").agg(agg_dict).reset_index()
    ad_stats.columns = ["adgroup_id", "n_clicks", "n_impressions", "price"]
    ad_stats["ctr"] = ad_stats["n_clicks"] / ad_stats["n_impressions"]

    n_ads = len(ad_stats)

    # Check for constant values
    price_constant = ad_stats["price"].nunique() == 1
    ctr_constant = ad_stats["ctr"].nunique() == 1
    insufficient_ads = n_ads < 2

    correlation_undefined = price_constant or ctr_constant or insufficient_ads

    if correlation_undefined:
        rho = None
        pvalue = None

        if insufficient_ads:
            note_detail = f"Only {n_ads} ad(s) with impressions; correlation requires at least 2."
        elif price_constant:
            note_detail = f"All {n_ads} ads have identical price; correlation undefined."
        else:
            note_detail = f"All {n_ads} ads have identical empirical CTR; correlation undefined."
    else:
        rho, pvalue = spearmanr(ad_stats["price"], ad_stats["ctr"])
        rho = float(rho) if np.isfinite(rho) else None
        pvalue = float(pvalue) if np.isfinite(pvalue) else None
        note_detail = (
            f"Spearman correlation computed on {n_ads} ads. Ad empirical CTR "
            "estimates have different precision due to varying impression counts."
        )

    # Impression count statistics
    imp_counts = ad_stats["n_impressions"]

    if n_ads == 0:
        imp_stats = None
        ads_with_few = 0
    elif n_ads == 1:
        imp_stats = {
            "mean": float(imp_counts.iloc[0]),
            "median": float(imp_counts.iloc[0]),
            "min": int(imp_counts.iloc[0]),
            "max": int(imp_counts.iloc[0]),
            "std": None,
        }
        ads_with_few = int(imp_counts.iloc[0] < 10)
    else:
        mean_val = imp_counts.mean()
        median_val = imp_counts.median()
        std_val = imp_counts.std()

        imp_stats = {
            "mean": float(mean_val) if np.isfinite(mean_val) else None,
            "median": float(median_val) if np.isfinite(median_val) else None,
            "min": int(imp_counts.min()),
            "max": int(imp_counts.max()),
            "std": float(std_val) if np.isfinite(std_val) else None,
        }
        ads_with_few = int((imp_counts < 10).sum())

    return {
        "spearman_rho": rho,
        "spearman_pvalue": pvalue,
        "correlation_undefined": correlation_undefined,
        "n_ads": n_ads,
        "impression_counts_per_ad": imp_stats,
        "ads_with_few_impressions": ads_with_few,
        "note": (
            f"{note_detail} This is a descriptive observed association, not a "
            "causal or independently adjusted price effect. The p-value (if defined) "
            "assumes independent observations and does not account for estimation "
            "uncertainty in ad-level CTRs."
        ),
    }
