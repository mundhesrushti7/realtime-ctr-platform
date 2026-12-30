"""Tests for validation module."""

import numpy as np
import pandas as pd
import pytest

from ctr_platform.data.validation import (
    compute_feature_ctr,
    compute_price_ctr_association,
    gini_coefficient,
    hhi,
    top_k_share,
    validate_schema,
    validate_structure,
    validate_timestamps_structural,
    wilson_confidence_interval,
)


# Fixtures
@pytest.fixture
def small_valid_dataset():
    """Minimal valid dataset for testing."""
    users = pd.DataFrame(
        {
            "userid": [1, 2, 3, 4, 5],
            "cms_segid": [10, 20, 30, 40, 50],
            "cms_group_id": [1, 2, 1, 2, 1],
            "final_gender_code": [0, 1, 1, 0, 2],
            "age_level": [3, 5, 7, 4, 6],
            "pvalue_level": [1, 2, 3, 2, 1],
            "shopping_level": [1, 2, 3, 2, 1],
            "occupation": [0, 1, 1, 0, 1],
            "new_user_class_level": [2, 2, 1, 2, 2],
        }
    )

    ads = pd.DataFrame(
        {
            "adgroup_id": [1, 2, 3],
            "cate_id": [10, 20, 10],
            "campaign_id": [100, 200, 100],
            "customer": [1000, 2000, 1000],
            "brand": [5000, 6000, 5000],
            "price": [50, 150, 100],
        }
    )

    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 3, 3, 3, 4, 5, 5, 5],
            "timestamp": [1494028800 + i * 100 for i in range(10)],
            "adgroup_id": [1, 2, 1, 3, 3, 2, 1, 1, 2, 3],
            "clk": [0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
            "nonclk": [1, 0, 1, 1, 0, 1, 1, 1, 0, 1],
        }
    )

    return impressions, users, ads


# Gini coefficient tests
def test_gini_perfect_equality():
    """Gini([1,1,1,1]) == 0.0"""
    assert gini_coefficient(np.array([1, 1, 1, 1])) == 0.0


def test_gini_known_value():
    """Gini([1,2,3]) ≈ 0.2222"""
    assert abs(gini_coefficient(np.array([1, 2, 3])) - 0.2222) < 0.001


def test_gini_high_inequality_3_elements():
    """Gini([0,0,10]) ≈ 0.6667"""
    result = gini_coefficient(np.array([0, 0, 10]))
    assert abs(result - 0.6667) < 0.001


def test_gini_perfect_inequality_4_elements():
    """Gini([0,0,0,10]) = 0.75"""
    result = gini_coefficient(np.array([0, 0, 0, 10]))
    assert abs(result - 0.75) < 0.001


def test_gini_empty_array():
    """Empty array raises ValueError."""
    with pytest.raises(ValueError, match="empty array"):
        gini_coefficient(np.array([]))


def test_gini_negative_values():
    """Negative values raise ValueError."""
    with pytest.raises(ValueError, match="negative"):
        gini_coefficient(np.array([1, -1, 2]))


def test_gini_all_zeros():
    """All zeros raise ValueError."""
    with pytest.raises(ValueError, match="total is zero"):
        gini_coefficient(np.array([0, 0, 0]))


# Top-k share tests
def test_top_k_share():
    """Top 25% of [1,1,1,7] = 70%"""
    assert abs(top_k_share(np.array([1, 1, 1, 7]), 0.25) - 0.70) < 0.01


def test_top_k_share_empty():
    """Empty array returns 0."""
    assert top_k_share(np.array([]), 0.1) == 0.0


# HHI tests
def test_hhi_uniform():
    """HHI for uniform distribution."""
    result = hhi(np.array([1, 1, 1, 1]))
    assert abs(result - 0.25) < 0.001  # 1/4


def test_hhi_empty():
    """Empty array raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        hhi(np.array([]))


def test_hhi_negative():
    """Negative values raise ValueError."""
    with pytest.raises(ValueError, match="negative"):
        hhi(np.array([1, -1, 2]))


def test_hhi_all_zeros():
    """All zeros raise ValueError."""
    with pytest.raises(ValueError, match="total is zero"):
        hhi(np.array([0, 0, 0]))


# Wilson CI tests
def test_wilson_ci():
    """Wilson CI for 50 successes in 1000 trials."""
    lower, upper = wilson_confidence_interval(50, 1000)
    assert 0.03 < lower < 0.05
    assert 0.05 < upper < 0.07


def test_wilson_ci_zero_successes():
    """Zero successes."""
    lower, upper = wilson_confidence_interval(0, 100)
    assert lower < 0.001  # Near zero (floating point)
    assert 0 < upper < 0.05


def test_wilson_ci_all_successes():
    """All successes."""
    lower, upper = wilson_confidence_interval(100, 100)
    assert 0.95 < lower < 1.0
    assert upper == 1.0


def test_wilson_ci_invalid_successes_negative():
    """Negative successes raises ValueError."""
    with pytest.raises(ValueError, match="successes must be in"):
        wilson_confidence_interval(-1, 100)


def test_wilson_ci_invalid_successes_exceeds_n():
    """Successes > n raises ValueError."""
    with pytest.raises(ValueError, match="successes must be in"):
        wilson_confidence_interval(10, 5)


def test_wilson_ci_invalid_n():
    """n <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="n must be positive"):
        wilson_confidence_interval(5, 0)


def test_wilson_ci_invalid_alpha():
    """alpha outside (0,1) raises ValueError."""
    with pytest.raises(ValueError, match="alpha must be in"):
        wilson_confidence_interval(5, 100, alpha=0.0)


# Schema validation tests
def test_validate_schema_pass():
    """Valid schema passes."""
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    df["a"] = df["a"].astype("int64")
    df["b"] = df["b"].astype("int64")
    assert validate_schema(df, {"a": "int64", "b": "int64"})


def test_validate_schema_fail_missing_column():
    """Missing column fails."""
    df = pd.DataFrame({"a": [1, 2]})
    assert not validate_schema(df, {"a": "int64", "b": "int64"})


def test_validate_schema_fail_wrong_dtype():
    """Wrong dtype fails."""
    df = pd.DataFrame({"a": [1.0, 2.0]})
    assert not validate_schema(df, {"a": "int64"})


# Structural validation tests
def test_validate_structure_pass(small_valid_dataset):
    """Valid dataset passes all checks."""
    impressions, users, ads = small_valid_dataset
    result = validate_structure(impressions, users, ads)
    assert all(result.values()), f"Failed checks: {result}"


def test_validate_structure_missing_column():
    """Missing column fails schema check."""
    df = pd.DataFrame(
        {
            "userid": [1, 2],
            "timestamp": [100, 200],
            "adgroup_id": [1, 1],
            "clk": [0, 1],
            "nonclk": [1, 0],
        }
    )
    # Remove a required column
    df = df.drop(columns=["clk"])

    users = pd.DataFrame(
        {
            "userid": [1, 2],
            "cms_segid": [1, 2],
            "cms_group_id": [1, 2],
            "final_gender_code": [0, 1],
            "age_level": [5, 6],
            "pvalue_level": [1, 2],
            "shopping_level": [1, 2],
            "occupation": [0, 1],
            "new_user_class_level": [1, 2],
        }
    )
    ads = pd.DataFrame(
        {
            "adgroup_id": [1],
            "cate_id": [10],
            "campaign_id": [100],
            "customer": [1000],
            "brand": [5000],
            "price": [100],
        }
    )
    result = validate_structure(df, users, ads)
    assert result["schema_impressions_valid"] is False


def test_validate_structure_broken_referential_integrity(small_valid_dataset):
    """Invalid foreign key fails."""
    impressions, users, ads = small_valid_dataset
    # Modify userid to invalid value
    impressions = impressions.copy()
    impressions.loc[0, "userid"] = 999
    result = validate_structure(impressions, users, ads)
    assert not result["foreign_keys_valid"]


def test_validate_structure_duplicate_primary_key(small_valid_dataset):
    """Duplicate primary key fails."""
    impressions, users, ads = small_valid_dataset
    users.loc[len(users)] = users.loc[0]
    result = validate_structure(impressions, users, ads)
    assert result["primary_keys_unique"] is False


# Timestamp validation tests
def test_validate_timestamps_structural_empty():
    """Empty timestamps raises ValueError."""
    empty_timestamps = pd.Series([], dtype="int64")
    with pytest.raises(ValueError, match="timestamps series is empty"):
        validate_timestamps_structural(empty_timestamps)


def test_validate_timestamps_sorted():
    """Sorted timestamps pass."""
    timestamps = pd.Series([100, 200, 300, 400])
    result = validate_timestamps_structural(timestamps)
    assert result["timestamps_sorted"]


def test_validate_timestamps_unsorted():
    """Unsorted timestamps fail."""
    timestamps = pd.Series([100, 300, 200, 400])
    result = validate_timestamps_structural(timestamps)
    assert not result["timestamps_sorted"]


# Feature-CTR tests
def test_compute_feature_ctr_user_feature(small_valid_dataset):
    """Compute CTR by user feature."""
    impressions, users, ads = small_valid_dataset
    result = compute_feature_ctr(impressions, users, None, "shopping_level", "user")

    assert result["feature_name"] == "shopping_level"
    assert result["feature_source"] == "user"
    assert len(result["levels"]) > 0
    assert len(result["ctr"]) == len(result["levels"])


def test_compute_feature_ctr_ad_feature(small_valid_dataset):
    """Compute CTR by ad feature."""
    impressions, users, ads = small_valid_dataset
    result = compute_feature_ctr(impressions, None, ads, "cate_id", "ad")

    assert result["feature_name"] == "cate_id"
    assert result["feature_source"] == "ad"
    assert len(result["levels"]) > 0


def test_compute_feature_ctr_empty_impressions():
    """Empty impressions raises ValueError."""
    empty_impressions = pd.DataFrame(columns=["userid", "adgroup_id", "clk"])
    users = pd.DataFrame({"userid": [1, 2], "shopping_level": [1, 2]})

    with pytest.raises(ValueError, match="impressions DataFrame is empty"):
        compute_feature_ctr(empty_impressions, users, None, "shopping_level", "user")


def test_compute_feature_ctr_empty_users():
    """Empty users raises ValueError."""
    impressions = pd.DataFrame({"userid": [1, 2], "adgroup_id": [1, 2], "clk": [0, 1]})
    empty_users = pd.DataFrame(columns=["userid", "shopping_level"])

    with pytest.raises(ValueError, match="users DataFrame is empty"):
        compute_feature_ctr(impressions, empty_users, None, "shopping_level", "user")


def test_compute_feature_ctr_duplicate_user_keys():
    """Duplicate userid in users raises ValueError."""
    impressions = pd.DataFrame({"userid": [1, 1, 2], "adgroup_id": [1, 2, 1], "clk": [0, 1, 0]})
    users = pd.DataFrame({"userid": [1, 1, 2], "shopping_level": [1, 2, 3]})

    with pytest.raises(ValueError, match="Merge validation failed.*userid is not unique"):
        compute_feature_ctr(impressions, users, None, "shopping_level", "user")


# Price-CTR association tests
def test_compute_price_ctr_association(small_valid_dataset):
    """Compute price-CTR association."""
    impressions, users, ads = small_valid_dataset
    result = compute_price_ctr_association(impressions, ads)

    assert result["n_ads"] > 0
    assert "spearman_rho" in result
    assert "impression_counts_per_ad" in result


def test_compute_price_ctr_empty_impressions():
    """Empty impressions raises ValueError."""
    empty_impressions = pd.DataFrame(columns=["adgroup_id", "clk"])
    ads = pd.DataFrame({"adgroup_id": [1, 2], "price": [100, 200]})

    with pytest.raises(ValueError, match="impressions DataFrame is empty"):
        compute_price_ctr_association(empty_impressions, ads)


def test_compute_price_ctr_empty_ads():
    """Empty ads raises ValueError."""
    impressions = pd.DataFrame({"adgroup_id": [1, 2], "clk": [0, 1]})
    empty_ads = pd.DataFrame(columns=["adgroup_id", "price"])

    with pytest.raises(ValueError, match="ads DataFrame is empty"):
        compute_price_ctr_association(impressions, empty_ads)


def test_compute_price_ctr_duplicate_ad_keys():
    """Duplicate adgroup_id raises ValueError."""
    impressions = pd.DataFrame({"adgroup_id": [1, 1, 2], "clk": [0, 1, 0]})
    ads = pd.DataFrame({"adgroup_id": [1, 1, 2], "price": [100, 150, 200]})

    with pytest.raises(ValueError, match="Merge validation failed.*adgroup_id is not unique"):
        compute_price_ctr_association(impressions, ads)


def test_compute_price_ctr_one_ad():
    """One ad: correlation undefined, std=None."""
    impressions = pd.DataFrame({"adgroup_id": [1, 1, 1], "clk": [0, 1, 0]})
    ads = pd.DataFrame({"adgroup_id": [1], "price": [100]})

    result = compute_price_ctr_association(impressions, ads)

    assert result["n_ads"] == 1
    assert result["correlation_undefined"] is True
    assert result["spearman_rho"] is None
    assert result["impression_counts_per_ad"]["std"] is None


def test_compute_price_ctr_constant_price():
    """All ads same price: correlation undefined."""
    impressions = pd.DataFrame({"adgroup_id": [1, 1, 2, 2, 3], "clk": [0, 1, 0, 0, 1]})
    ads = pd.DataFrame({"adgroup_id": [1, 2, 3], "price": [100, 100, 100]})

    result = compute_price_ctr_association(impressions, ads)

    assert result["n_ads"] == 3
    assert result["correlation_undefined"] is True
    assert result["spearman_rho"] is None
    assert "identical price" in result["note"]


def test_compute_price_ctr_constant_ctr():
    """All ads same CTR: correlation undefined."""
    impressions = pd.DataFrame({"adgroup_id": [1, 1, 2, 2, 3, 3], "clk": [1, 0, 1, 0, 1, 0]})
    ads = pd.DataFrame({"adgroup_id": [1, 2, 3], "price": [100, 200, 300]})

    result = compute_price_ctr_association(impressions, ads)

    assert result["n_ads"] == 3
    assert result["correlation_undefined"] is True
    assert result["spearman_rho"] is None
    assert "identical empirical CTR" in result["note"]
