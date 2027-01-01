"""Tests for the Stage 3.3 basic distributions and CTR summary."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from ctr_platform.data.validation import wilson_confidence_interval
from ctr_platform.eda.config import (
    ADS_FILE,
    DEV_ROW_COUNTS,
    IMPRESSIONS_FILE,
    STATIC_DATASET_DIR,
    USERS_FILE,
    DatasetConfig,
    dev_dataset_config,
)
from ctr_platform.eda.distributions import (
    DISTRIBUTIONS_REPORT_FILE_NAME,
    HISTOGRAM_BINS,
    MAX_LEVELS,
    TOP_LEVELS,
    build_distributions_report,
    save_distributions_report,
    summarize_categorical_feature,
    summarize_entity_activity,
    summarize_label_distribution,
    summarize_numeric_feature,
    summarize_overall_ctr,
)
from ctr_platform.eda.loading import DatasetBundle, load_dataset_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eda" / "run_distributions.py"


def _make_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return a small valid dataset."""
    impressions = pd.DataFrame(
        {
            "userid": [1, 1, 2, 2],
            "timestamp": [1494028800, 1494028820, 1494028900, 1494028950],
            "adgroup_id": [20, 20, 10, 10],
            "clk": [1, 0, 0, 1],
            "nonclk": [0, 1, 1, 0],
        }
    )
    users = pd.DataFrame(
        {
            "userid": [1, 2],
            "cms_segid": [5, 6],
            "cms_group_id": [1, 2],
            "final_gender_code": [0, 1],
            "age_level": [3, 5],
            "pvalue_level": [1, 2],
            "shopping_level": [2, 3],
            "occupation": [1, 1],
            "new_user_class_level": [2, 1],
        }
    )
    ads = pd.DataFrame(
        {
            "adgroup_id": [10, 20],
            "cate_id": [1, 2],
            "campaign_id": [3, 4],
            "customer": [5, 6],
            "brand": [7, 8],
            "price": [100, 250],
        }
    )
    return impressions, users, ads


def _make_bundle(
    impressions: pd.DataFrame | None = None,
    users: pd.DataFrame | None = None,
    ads: pd.DataFrame | None = None,
) -> DatasetBundle:
    default_impressions, default_users, default_ads = _make_frames()
    return DatasetBundle(
        impressions=default_impressions if impressions is None else impressions,
        users=default_users if users is None else users,
        ads=default_ads if ads is None else ads,
        source_dir=Path("data/raw/synthetic"),
    )


def _write_fixture(directory: Path) -> None:
    impressions, users, ads = _make_frames()
    impressions.to_csv(directory / IMPRESSIONS_FILE, index=False)
    users.to_csv(directory / USERS_FILE, index=False)
    ads.to_csv(directory / ADS_FILE, index=False)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_script():
    spec = importlib.util.spec_from_file_location("run_distributions_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Overall CTR tests


def test_summarize_overall_ctr_clean_fixture():
    impressions, _, _ = _make_frames()

    result = summarize_overall_ctr(impressions)

    assert result["n_impressions"] == 4
    assert result["n_valid_label_rows"] == 4
    assert result["n_invalid_label_rows"] == 0
    assert result["n_clicks"] == 2
    assert result["ctr"] == 0.5
    assert result["ctr_ci_wilson"] == list(wilson_confidence_interval(2, 4))
    assert result["binary_valid"] is True
    assert result["mutually_exclusive"] is True
    assert result["labels_valid"] is True


def test_summarize_overall_ctr_invalid_clk_gives_none_ctr():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "clk"] = 2

    result = summarize_overall_ctr(impressions)

    assert result["invalid_clk_rows"] == 1
    assert result["n_invalid_label_rows"] == 1
    assert result["n_clicks"] == 1
    assert result["ctr"] is None
    assert result["ctr_ci_wilson"] is None
    assert result["binary_valid"] is False
    assert result["labels_valid"] is False


def test_summarize_overall_ctr_not_exclusive_gives_none_ctr():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, ["clk", "nonclk"]] = [1, 1]

    result = summarize_overall_ctr(impressions)

    assert result["not_exclusive_rows"] == 1
    assert result["mutually_exclusive"] is False
    assert result["n_clicks"] == 1
    assert result["ctr"] is None
    assert result["ctr_ci_wilson"] is None
    assert result["labels_valid"] is False


# Label distribution tests


def test_summarize_label_distribution_clean_fixture():
    impressions, _, _ = _make_frames()

    result = summarize_label_distribution(impressions)

    assert result["clk"]["n_total"] == 4
    assert result["clk"]["n_missing"] == 0
    assert result["clk"]["n_invalid"] == 0
    assert result["clk"]["n_valid"] == 4
    assert result["clk"]["values"] == [
        {"value": 0, "count": 2, "ratio": 0.5},
        {"value": 1, "count": 2, "ratio": 0.5},
    ]
    assert result["nonclk"]["values"] == [
        {"value": 0, "count": 2, "ratio": 0.5},
        {"value": 1, "count": 2, "ratio": 0.5},
    ]
    assert result["clk"]["invalid_values"] == []
    assert result["nonclk"]["invalid_values"] == []


def test_summarize_label_distribution_counts_and_shares_sum():
    impressions = pd.DataFrame(
        {
            "clk": [1, 1, 1, 0],
            "nonclk": [0, 0, 0, 1],
        }
    )

    result = summarize_label_distribution(impressions)

    for label in ("clk", "nonclk"):
        values = result[label]["values"]
        assert sum(item["count"] for item in values) == result[label]["n_valid"]
        assert sum(item["ratio"] for item in values) == pytest.approx(1.0)
    assert result["clk"]["values"] == [
        {"value": 0, "count": 1, "ratio": 0.25},
        {"value": 1, "count": 3, "ratio": 0.75},
    ]


def test_summarize_label_distribution_counts_invalid_values():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions["clk"] = impressions["clk"].astype(float)
    impressions.loc[0, "clk"] = 2.0
    impressions.loc[1, "clk"] = float("nan")

    result = summarize_label_distribution(impressions)

    assert result["clk"]["n_missing"] == 1
    assert result["clk"]["n_invalid"] == 1
    assert result["clk"]["n_valid"] == 2
    assert result["clk"]["values"] == [
        {"value": 0, "count": 1, "ratio": 0.5},
        {"value": 1, "count": 1, "ratio": 0.5},
    ]
    assert result["clk"]["invalid_values"] == [{"value": 2.0, "count": 1}]
    assert sum(item["count"] for item in result["clk"]["values"]) == result["clk"]["n_valid"]


def test_summarize_label_distribution_zero_valid_values():
    impressions = pd.DataFrame(
        {
            "clk": [2.0, float("nan")],
            "nonclk": [1, 1],
        }
    )

    result = summarize_label_distribution(impressions)

    assert result["clk"]["n_valid"] == 0
    assert result["clk"]["n_missing"] == 1
    assert result["clk"]["n_invalid"] == 1
    assert result["clk"]["values"] == []
    assert result["clk"]["invalid_values"] == [{"value": 2.0, "count": 1}]
    assert result["nonclk"]["n_valid"] == 2
    assert result["nonclk"]["values"] == [{"value": 1, "count": 2, "ratio": 1.0}]


# Numeric feature tests


def test_summarize_numeric_feature_stats_and_histogram():
    series = pd.Series([100, 250, 1000], dtype="int64")

    result = summarize_numeric_feature(series, "price")

    assert result["n_total"] == 3
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 0
    assert result["n_valid"] == 3
    assert result["stats"]["count"] == 3
    assert result["stats"]["min"] == 100.0
    assert result["stats"]["max"] == 1000.0
    assert result["stats"]["median"] == 250.0
    histogram = result["histogram"]
    assert histogram["bins"] == HISTOGRAM_BINS
    assert len(histogram["bin_edges"]) == HISTOGRAM_BINS + 1
    assert len(histogram["bin_counts"]) == HISTOGRAM_BINS
    assert histogram["bin_edges"][0] == 100.0
    assert histogram["bin_edges"][-1] == 1000.0
    assert sum(histogram["bin_counts"]) == 3
    assert result["histogram"]["bin_counts"][0] == 1


def test_summarize_numeric_feature_counts_missing_and_invalid():
    series = pd.Series([-5, float("nan"), 100], dtype="float64")

    result = summarize_numeric_feature(series, "price")

    assert result["n_missing"] == 1
    assert result["n_invalid"] == 1
    assert result["n_valid"] == 1
    assert result["stats"]["count"] == 1
    assert result["stats"]["std"] is None
    assert sum(result["histogram"]["bin_counts"]) == 1


def test_summarize_numeric_feature_constant_values():
    series = pd.Series([5, 5, 5], dtype="int64")

    result = summarize_numeric_feature(series, "price")

    assert result["histogram"]["bin_edges"] == [5.0] * (HISTOGRAM_BINS + 1)
    assert result["histogram"]["bin_counts"] == [3] + [0] * (HISTOGRAM_BINS - 1)


# Categorical feature tests


def test_summarize_categorical_feature_levels_sorted():
    series = pd.Series([2, 1, 1, 2, 3], dtype="int64")

    result = summarize_categorical_feature(series, "age_level")

    assert result["n_valid"] == 5
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 0
    assert result["n_unique"] == 3
    assert result["truncated"] is False
    assert [level["value"] for level in result["levels"]] == [1, 2, 3]
    assert [level["count"] for level in result["levels"]] == [2, 2, 1]
    assert result["levels"][0]["ratio"] == 0.4
    assert result["other_count"] == 0
    assert result["other_ratio"] == 0.0
    assert result["other_levels"] == 0


def test_summarize_categorical_feature_negative_ids_are_invalid():
    series = pd.Series([1, -1, 2, -5], dtype="int64")

    result = summarize_categorical_feature(series, "cate_id")

    assert result["n_total"] == 4
    assert result["n_missing"] == 0
    assert result["n_invalid"] == 2
    assert result["n_valid"] == 2
    assert [level["value"] for level in result["levels"]] == [1, 2]


def test_summarize_categorical_feature_separates_missing_and_invalid():
    series = pd.Series([1, -1, float("nan")], dtype="float64")

    result = summarize_categorical_feature(series, "cate_id")

    assert result["n_total"] == 3
    assert result["n_missing"] == 1
    assert result["n_invalid"] == 1
    assert result["n_valid"] == 1
    assert result["levels"] == [{"value": 1, "count": 1, "ratio": 1.0}]


def test_summarize_categorical_feature_high_cardinality_truncates():
    series = pd.Series(range(1, 151), dtype="int64")

    result = summarize_categorical_feature(series, "brand")

    assert result["n_unique"] == 150
    assert result["truncated"] is True
    assert len(result["levels"]) == TOP_LEVELS
    assert result["other_count"] == 150 - TOP_LEVELS
    assert result["other_levels"] == 150 - TOP_LEVELS
    assert result["other_ratio"] == pytest.approx((150 - TOP_LEVELS) / 150)
    assert result["n_unique"] > MAX_LEVELS


def test_summarize_categorical_feature_lists_all_at_max_levels():
    series = pd.Series(range(1, MAX_LEVELS + 1), dtype="int64")

    result = summarize_categorical_feature(series, "brand")

    assert result["truncated"] is False
    assert len(result["levels"]) == MAX_LEVELS
    assert result["other_count"] == 0


# Entity activity tests


def test_summarize_entity_activity_uses_lookup_for_totals():
    impressions, users, _ = _make_frames()
    users = pd.concat(
        [users, pd.DataFrame([{**users.iloc[0].to_dict(), "userid": 3}])],
        ignore_index=True,
    )

    result = summarize_entity_activity(impressions, "userid", users["userid"])

    assert result["n_entities_total"] == 3
    assert result["n_entities_with_impressions"] == 2
    assert result["n_entities_without_impressions"] == 1
    assert result["n_impressions"] == 4
    assert result["n_click_rows_valid"] == 2
    assert result["n_invalid_label_rows"] == 0
    assert result["impressions_per_entity"]["count"] == 3
    assert result["impressions_per_entity"]["min"] == 0
    assert result["impressions_per_entity"]["max"] == 2
    assert result["clicks_per_entity"]["count"] == 3
    assert result["clicks_per_entity"]["min"] == 0


def test_summarize_entity_activity_ignores_invalid_labels_for_clicks():
    impressions, users, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "clk"] = 2

    result = summarize_entity_activity(impressions, "userid", users["userid"])

    assert result["n_invalid_label_rows"] == 1
    assert result["n_valid_label_rows"] == 3
    assert result["n_click_rows_valid"] == 1
    assert result["clicks_per_entity"]["max"] == 1
    assert result["clicks_per_entity"]["mean"] == pytest.approx(0.5)


def test_summarize_entity_activity_counts_impressions_outside_lookup():
    impressions, users, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "userid"] = 999

    result = summarize_entity_activity(impressions, "userid", users["userid"])

    assert result["n_impressions_outside_lookup"] == 1
    assert result["n_entities_with_impressions"] == 2
    assert result["n_entities_without_impressions"] == 0


def test_summarize_entity_activity_handles_missing_user_keys():
    impressions, users, _ = _make_frames()
    impressions = impressions.copy()
    impressions["userid"] = impressions["userid"].astype(float)
    impressions.loc[0, "userid"] = float("nan")

    result = summarize_entity_activity(impressions, "userid", users["userid"])

    assert result["n_rows_total"] == 4
    assert result["n_missing_entity_keys"] == 1
    assert result["n_impressions"] == 3
    assert result["n_valid_label_rows"] == 3
    assert result["n_click_rows_valid"] == 1
    assert result["n_invalid_label_rows"] == 0
    assert result["n_invalid_label_rows_missing_entity_key"] == 0
    assert result["n_entities_with_impressions"] == 2
    assert result["n_entities_without_impressions"] == 0
    assert result["n_impressions_outside_lookup"] == 0
    assert result["impressions_per_entity"]["min"] == 1
    assert result["impressions_per_entity"]["max"] == 2
    assert result["clicks_per_entity"]["max"] == 1
    assert result["clicks_per_entity"]["mean"] == pytest.approx(0.5)


def test_summarize_entity_activity_handles_missing_ad_keys():
    impressions, _, ads = _make_frames()
    impressions = impressions.copy()
    impressions["adgroup_id"] = impressions["adgroup_id"].astype(float)
    impressions.loc[3, "adgroup_id"] = float("nan")

    result = summarize_entity_activity(impressions, "adgroup_id", ads["adgroup_id"])

    assert result["n_rows_total"] == 4
    assert result["n_missing_entity_keys"] == 1
    assert result["n_impressions"] == 3
    assert result["n_valid_label_rows"] == 3
    assert result["n_click_rows_valid"] == 1
    assert result["n_entities_with_impressions"] == 2
    assert result["n_entities_without_impressions"] == 0
    assert result["impressions_per_entity"]["max"] == 2
    assert result["clicks_per_entity"]["max"] == 1
    assert result["clicks_per_entity"]["mean"] == pytest.approx(0.5)


def test_summarize_entity_activity_preserves_invalid_label_with_missing_key():
    impressions, users, _ = _make_frames()
    impressions = impressions.copy()
    impressions["userid"] = impressions["userid"].astype(float)
    impressions.loc[0, "userid"] = float("nan")
    impressions.loc[0, "clk"] = 2

    result = summarize_entity_activity(impressions, "userid", users["userid"])

    assert result["n_rows_total"] == 4
    assert result["n_missing_entity_keys"] == 1
    assert result["n_impressions"] == 3
    assert result["n_valid_label_rows"] == 3
    assert result["n_click_rows_valid"] == 1
    assert result["n_invalid_label_rows"] == 0
    assert result["n_invalid_label_rows_missing_entity_key"] == 1
    assert result["clicks_per_entity"]["max"] == 1


# Report tests


def test_build_distributions_report_clean_fixture():
    report = build_distributions_report(_make_bundle())

    assert report["complete"] is True
    assert report["labels_valid"] is True
    assert report["skipped_sections"] == {}
    assert report["overall_ctr"]["ctr"] == 0.5
    assert report["labels"]["clk"]["n_valid"] == 4
    assert report["numeric_features"]["price"]["n_valid"] == 2
    assert report["categorical_features"]["users"]["cms_segid"]["n_unique"] == 2
    assert report["categorical_features"]["ads"]["brand"]["n_unique"] == 2
    assert report["entity_activity"]["users"]["n_entities_total"] == 2
    assert report["entity_activity"]["ads"]["n_entities_total"] == 2


def test_build_distributions_report_missing_label_columns_skips_sections():
    impressions, _, _ = _make_frames()
    impressions = impressions.drop(columns=["clk"])

    report = build_distributions_report(_make_bundle(impressions=impressions))

    assert report["complete"] is False
    assert report["labels_valid"] is False
    assert report["overall_ctr"] is None
    assert report["labels"] is None
    assert report["entity_activity"] is None
    assert report["numeric_features"] is not None
    assert report["categorical_features"] is not None
    assert set(report["skipped_sections"]) == {"overall_ctr", "labels", "entity_activity"}
    assert "impressions.clk" in report["skipped_sections"]["labels"]


def test_build_distributions_report_missing_price_skips_numeric_features():
    _, _, ads = _make_frames()
    ads = ads.drop(columns=["price"])

    report = build_distributions_report(_make_bundle(ads=ads))

    assert report["complete"] is False
    assert report["labels_valid"] is True
    assert report["numeric_features"] is None
    assert set(report["skipped_sections"]) == {"numeric_features"}
    assert "ads.price" in report["skipped_sections"]["numeric_features"]


def test_build_distributions_report_missing_categorical_column_skips_section():
    _, users, _ = _make_frames()
    users = users.drop(columns=["cms_segid"])

    report = build_distributions_report(_make_bundle(users=users))

    assert report["complete"] is False
    assert report["categorical_features"] is None
    assert set(report["skipped_sections"]) == {"categorical_features"}


def test_build_distributions_report_invalid_labels():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "clk"] = 2

    report = build_distributions_report(_make_bundle(impressions=impressions))

    assert report["complete"] is True
    assert report["labels_valid"] is False
    assert report["overall_ctr"]["ctr"] is None
    assert report["entity_activity"]["users"]["n_invalid_label_rows"] == 1


def test_build_distributions_report_is_json_serializable_and_deterministic():
    bundle = _make_bundle()

    first = build_distributions_report(bundle)
    second = build_distributions_report(bundle)

    first_text = json.dumps(first, indent=2, allow_nan=False)
    second_text = json.dumps(second, indent=2, allow_nan=False)
    assert first_text == second_text


# Save tests


def test_save_distributions_report_writes_json(tmp_path):
    report = build_distributions_report(_make_bundle())
    output_dir = tmp_path / "reports" / "eda"

    path = save_distributions_report(report, output_dir)

    assert path == output_dir / DISTRIBUTIONS_REPORT_FILE_NAME
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report


def test_save_distributions_report_rejects_raw_data_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = build_distributions_report(_make_bundle())

    with pytest.raises(ValueError, match="raw data directory"):
        save_distributions_report(report, Path("data/raw/eda_out"))

    assert not (tmp_path / "data" / "raw").exists()


def test_save_distributions_report_does_not_modify_source_files(tmp_path):
    _write_fixture(tmp_path)
    paths = [tmp_path / name for name in (IMPRESSIONS_FILE, USERS_FILE, ADS_FILE)]
    before = {path.name: _file_hash(path) for path in paths}

    bundle = load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))
    report = build_distributions_report(bundle)
    save_distributions_report(report, tmp_path / "reports" / "eda")

    after = {path.name: _file_hash(path) for path in paths}
    assert after == before


# Script tests


def test_script_writes_report_and_returns_zero(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_fixture(dataset_dir)
    output_dir = tmp_path / "reports"
    module = _load_script()

    exit_code = module.main(["--dataset-dir", str(dataset_dir), "--output-dir", str(output_dir)])

    assert exit_code == 0
    report = json.loads((output_dir / DISTRIBUTIONS_REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert report["complete"] is True
    assert report["labels_valid"] is True
    assert report["overall_ctr"]["n_impressions"] == 4


def test_script_returns_one_on_invalid_labels(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_fixture(dataset_dir)
    impressions = pd.read_csv(dataset_dir / IMPRESSIONS_FILE)
    impressions.loc[0, "clk"] = 2
    impressions.to_csv(dataset_dir / IMPRESSIONS_FILE, index=False)
    output_dir = tmp_path / "reports"
    module = _load_script()

    exit_code = module.main(["--dataset-dir", str(dataset_dir), "--output-dir", str(output_dir)])

    assert exit_code == 1
    report = json.loads((output_dir / DISTRIBUTIONS_REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert report["labels_valid"] is False


def test_script_check_row_counts_on_small_fixture_raises(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_fixture(dataset_dir)
    module = _load_script()

    with pytest.raises(ValueError, match="Row count mismatch"):
        module.main(
            [
                "--dataset-dir",
                str(dataset_dir),
                "--output-dir",
                str(tmp_path / "reports"),
                "--check-row-counts",
            ]
        )


# Real dataset tests


def test_dev_dataset_distributions_report():
    dataset_dir = REPO_ROOT / STATIC_DATASET_DIR
    if not dataset_dir.is_dir():
        pytest.skip(f"Static dataset not found: {dataset_dir}")

    bundle = load_dataset_bundle(dev_dataset_config(dataset_dir))
    report = build_distributions_report(bundle)

    assert report["complete"] is True
    assert report["labels_valid"] is True
    assert report["skipped_sections"] == {}

    overall = report["overall_ctr"]
    n_impressions = DEV_ROW_COUNTS[IMPRESSIONS_FILE]
    assert overall["n_impressions"] == n_impressions
    assert overall["n_clicks"] == 4897
    assert overall["ctr"] == pytest.approx(4897 / n_impressions)
    assert overall["ctr_ci_wilson"] == list(wilson_confidence_interval(4897, n_impressions))

    price = report["numeric_features"]["price"]
    assert price["n_total"] == DEV_ROW_COUNTS[ADS_FILE]
    assert price["n_missing"] == 0
    assert price["n_invalid"] == 0
    assert price["stats"]["min"] == 10.0
    assert price["stats"]["max"] == 10000.0
    assert len(price["histogram"]["bin_edges"]) == HISTOGRAM_BINS + 1
    assert sum(price["histogram"]["bin_counts"]) == DEV_ROW_COUNTS[ADS_FILE]

    users_cats = report["categorical_features"]["users"]
    assert users_cats["cms_segid"]["n_unique"] == 99
    assert users_cats["cms_segid"]["truncated"] is False
    assert users_cats["cms_segid"]["n_invalid"] == 0

    ads_cats = report["categorical_features"]["ads"]
    assert ads_cats["cate_id"]["n_unique"] == 50
    assert ads_cats["campaign_id"]["n_unique"] == 995
    assert ads_cats["campaign_id"]["truncated"] is True
    assert len(ads_cats["campaign_id"]["levels"]) == TOP_LEVELS
    assert ads_cats["customer"]["n_unique"] == 500
    assert ads_cats["brand"]["n_unique"] == 2160

    users_activity = report["entity_activity"]["users"]
    assert users_activity["n_entities_total"] == DEV_ROW_COUNTS[USERS_FILE]
    assert users_activity["n_entities_with_impressions"] == 2294
    assert users_activity["n_entities_without_impressions"] == (DEV_ROW_COUNTS[USERS_FILE] - 2294)
    assert users_activity["n_impressions_outside_lookup"] == 0

    ads_activity = report["entity_activity"]["ads"]
    assert ads_activity["n_entities_total"] == DEV_ROW_COUNTS[ADS_FILE]
    assert ads_activity["n_entities_with_impressions"] == 4081
    assert ads_activity["n_entities_without_impressions"] == (DEV_ROW_COUNTS[ADS_FILE] - 4081)
    assert ads_activity["n_impressions_outside_lookup"] == 0
