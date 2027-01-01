"""Tests for the Stage 3.2 dataset quality summary."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from ctr_platform.data.validation import (
    SCHEMA_AD_FEATURE,
    SCHEMA_RAW_SAMPLE,
    SCHEMA_USER_PROFILE,
    validate_structure,
    wilson_confidence_interval,
)
from ctr_platform.eda.config import (
    ADS_FILE,
    DEV_ROW_COUNTS,
    IMPRESSIONS_FILE,
    STATIC_DATASET_DIR,
    USERS_FILE,
    DatasetConfig,
    dev_dataset_config,
)
from ctr_platform.eda.loading import DatasetBundle, load_dataset_bundle
from ctr_platform.eda.quality import (
    build_quality_report,
    save_quality_report,
    summarize_duplicates,
    summarize_labels,
    summarize_referential_integrity,
    summarize_table,
    summarize_timestamps,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eda" / "run_quality.py"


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
    spec = importlib.util.spec_from_file_location("run_quality_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Table summary tests


def test_summarize_table_clean_fixture():
    impressions, users, ads = _make_frames()

    result = summarize_table(impressions, SCHEMA_RAW_SAMPLE)

    assert result["n_rows"] == 4
    assert result["columns"] == list(SCHEMA_RAW_SAMPLE)
    assert result["dtypes"] == dict.fromkeys(SCHEMA_RAW_SAMPLE, "int64")
    assert result["missing_total"] == 0
    assert result["schema_valid"] is True
    assert summarize_table(users, SCHEMA_USER_PROFILE)["n_rows"] == 2
    assert summarize_table(ads, SCHEMA_AD_FEATURE)["n_rows"] == 2


def test_summarize_table_missing_column():
    impressions, _, _ = _make_frames()

    result = summarize_table(impressions.drop(columns=["clk"]), SCHEMA_RAW_SAMPLE)

    assert result["schema_valid"] is False
    assert "clk" not in result["columns"]


def test_summarize_table_dtype_mismatch():
    _, _, ads = _make_frames()
    ads = ads.copy()
    ads["price"] = ads["price"].astype(float)

    result = summarize_table(ads, SCHEMA_AD_FEATURE)

    assert result["schema_valid"] is False
    assert result["dtypes"]["price"] == "float64"


def test_summarize_table_counts_missing_values():
    _, _, ads = _make_frames()
    ads = ads.copy()
    ads["price"] = ads["price"].astype(float)
    ads.loc[0, "price"] = float("nan")

    result = summarize_table(ads, SCHEMA_AD_FEATURE)

    assert result["missing"]["price"] == 1
    assert result["missing_total"] == 1


# Duplicate tests


def test_summarize_duplicates_clean_fixture():
    result = summarize_duplicates(_make_bundle())

    assert result["impressions"]["full_row_duplicates"]["count"] == 0
    assert result["impressions"]["duplicate_impression_keys"]["count"] == 0
    assert result["users"]["duplicate_primary_keys"]["count"] == 0
    assert result["ads"]["duplicate_primary_keys"]["count"] == 0


def test_summarize_duplicates_full_row_and_key():
    impressions, users, _ = _make_frames()
    impressions = pd.concat([impressions, impressions.iloc[[0]]], ignore_index=True)
    users = pd.concat([users, users.iloc[[0]]], ignore_index=True)

    result = summarize_duplicates(_make_bundle(impressions=impressions, users=users))

    assert result["impressions"]["full_row_duplicates"]["count"] == 1
    assert "key" not in result["impressions"]["full_row_duplicates"]
    assert result["impressions"]["duplicate_impression_keys"]["count"] == 1
    assert result["impressions"]["duplicate_impression_keys"]["key"] == [
        "userid",
        "timestamp",
        "adgroup_id",
    ]
    assert result["users"]["duplicate_primary_keys"]["count"] == 1
    assert result["users"]["full_row_duplicates"]["count"] == 1


def test_summarize_duplicates_impression_key_and_examples():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[1, "timestamp"] = impressions.loc[0, "timestamp"]

    result = summarize_duplicates(_make_bundle(impressions=impressions))

    details = result["impressions"]["duplicate_impression_keys"]
    assert details["count"] == 1
    assert details["examples"] == [{"userid": 1, "timestamp": 1494028800, "adgroup_id": 20}]
    assert result["impressions"]["full_row_duplicates"]["count"] == 0


def test_duplicate_count_is_extra_rows_beyond_first():
    impressions, _, _ = _make_frames()
    row = impressions.iloc[[0]]
    impressions = pd.concat([impressions, row, row], ignore_index=True)

    result = summarize_duplicates(_make_bundle(impressions=impressions))

    assert result["impressions"]["full_row_duplicates"]["count"] == 2
    assert len(result["impressions"]["full_row_duplicates"]["examples"]) == 2


# Timestamp tests


def test_summarize_timestamps_clean_fixture():
    impressions, _, _ = _make_frames()

    result = summarize_timestamps(
        impressions["timestamp"],
        start_timestamp=1494028800,
        end_timestamp=1494720000,
    )

    assert result["min"] == 1494028800
    assert result["max"] == 1494028950
    assert result["min_utc"] == "2017-05-06T00:00:00+00:00"
    assert result["timestamps_valid_integers"] is True
    assert result["timestamps_sorted"] is True
    assert result["within_expected_bounds"] is True
    assert result["span_days"] == pytest.approx(150 / 86400)


def test_summarize_timestamps_unsorted():
    timestamps = pd.Series([1494028900, 1494028800, 1494028950, 1494028820], dtype="int64")

    result = summarize_timestamps(timestamps)

    assert result["timestamps_sorted"] is False


def test_summarize_timestamps_empty_raises():
    empty = pd.Series([], dtype="int64")

    with pytest.raises(ValueError, match="timestamps series is empty"):
        summarize_timestamps(empty)


def test_summarize_timestamps_out_of_bounds():
    impressions, _, _ = _make_frames()

    result = summarize_timestamps(
        impressions["timestamp"],
        start_timestamp=1494028900,
        end_timestamp=1494029000,
    )

    assert result["within_expected_bounds"] is False


def test_summarize_timestamps_without_bounds():
    impressions, _, _ = _make_frames()

    result = summarize_timestamps(impressions["timestamp"])

    assert result["within_expected_bounds"] is None


# Referential integrity tests


def test_summarize_referential_integrity_clean_fixture():
    result = summarize_referential_integrity(_make_bundle())

    assert result["orphan_userids"]["count"] == 0
    assert result["orphan_adgroup_ids"]["count"] == 0
    assert result["users_in_impressions"] == 2
    assert result["ads_in_impressions"] == 2
    assert result["users_without_impressions"] == 0
    assert result["ads_without_impressions"] == 0


def test_summarize_referential_integrity_orphans():
    impressions, users, ads = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "userid"] = 999
    impressions.loc[1, "adgroup_id"] = 888

    result = summarize_referential_integrity(
        _make_bundle(impressions=impressions, users=users, ads=ads)
    )

    assert result["orphan_userids"]["count"] == 1
    assert result["orphan_userids"]["examples"] == [999]
    assert result["orphan_adgroup_ids"]["count"] == 1
    assert result["orphan_adgroup_ids"]["examples"] == [888]


def test_summarize_referential_integrity_unused_lookup_rows():
    _, users, ads = _make_frames()
    users = pd.concat(
        [users, pd.DataFrame([{**users.iloc[0].to_dict(), "userid": 3}])],
        ignore_index=True,
    )
    ads = pd.concat(
        [ads, pd.DataFrame([{**ads.iloc[0].to_dict(), "adgroup_id": 30}])],
        ignore_index=True,
    )

    result = summarize_referential_integrity(_make_bundle(users=users, ads=ads))

    assert result["users_without_impressions"] == 1
    assert result["ads_without_impressions"] == 1
    assert result["orphan_userids"]["count"] == 0
    assert result["orphan_adgroup_ids"]["count"] == 0


# Label tests


def test_summarize_labels_clean_fixture():
    impressions, _, _ = _make_frames()

    result = summarize_labels(impressions)

    assert result["n_impressions"] == 4
    assert result["n_clicks"] == 2
    assert result["ctr"] == 0.5
    assert result["ctr_ci_wilson"] == list(wilson_confidence_interval(2, 4))
    assert result["clk_values"] == [0, 1]
    assert result["nonclk_values"] == [0, 1]
    assert result["binary_valid"] is True
    assert result["mutually_exclusive"] is True
    assert result["invalid_clk_rows"] == 0
    assert result["not_exclusive_rows"] == 0


def test_summarize_labels_invalid_clk():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "clk"] = 2

    result = summarize_labels(impressions)

    assert result["binary_valid"] is False
    assert result["invalid_clk_rows"] == 1
    assert result["clk_values"] == [0, 1, 2]
    assert result["ctr_ci_wilson"] is None


def test_summarize_labels_not_exclusive():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, ["clk", "nonclk"]] = [1, 1]

    result = summarize_labels(impressions)

    assert result["mutually_exclusive"] is False
    assert result["not_exclusive_rows"] == 1
    assert result["binary_valid"] is True


# Report tests


def test_build_quality_report_clean_fixture():
    bundle = _make_bundle()

    report = build_quality_report(bundle)

    assert report["all_checks_passed"] is True
    assert report["skipped_sections"] == {}
    assert set(report["tables"]) == {IMPRESSIONS_FILE, USERS_FILE, ADS_FILE}
    assert report["tables"][IMPRESSIONS_FILE]["n_rows"] == 4
    assert report["structural_checks"] == validate_structure(
        bundle.impressions, bundle.users, bundle.ads
    )
    assert report["duplicates"]["impressions"]["duplicate_impression_keys"]["count"] == 0
    assert report["duplicates"]["impressions"]["duplicate_impression_keys"]["ratio"] == 0.0
    assert report["diagnostic_checks"] == {
        "impressions_have_duplicate_keys": False,
        "impressions_have_full_row_duplicates": False,
    }
    assert "Impression-level" in report["diagnostic_note"]
    assert report["timestamps"]["timestamps_sorted"] is True
    assert report["referential_integrity"]["orphan_userids"]["count"] == 0
    assert report["labels"]["ctr"] == 0.5
    assert "timestamps_within_expected_bounds" not in report["checks"]


def test_build_quality_report_timestamp_bounds_check():
    bundle = _make_bundle()

    report = build_quality_report(bundle, start_timestamp=1494028900, end_timestamp=1494029000)

    assert report["checks"]["timestamps_within_expected_bounds"] is False
    assert report["all_checks_passed"] is False


def test_build_quality_report_broken_referential_integrity():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[0, "userid"] = 999

    report = build_quality_report(_make_bundle(impressions=impressions))

    assert report["structural_checks"]["foreign_keys_valid"] is False
    assert report["checks"]["referential_orphan_userids_zero"] is False
    assert report["all_checks_passed"] is False
    assert report["referential_integrity"]["orphan_userids"]["count"] == 1


def test_build_quality_report_duplicate_impression_key_is_informational():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions.loc[1, "timestamp"] = impressions.loc[0, "timestamp"]

    report = build_quality_report(_make_bundle(impressions=impressions))

    assert report["structural_checks"]["primary_keys_unique"] is True
    assert "impressions_no_duplicate_keys" not in report["checks"]
    assert "impressions_no_full_row_duplicates" not in report["checks"]
    assert report["diagnostic_checks"]["impressions_have_duplicate_keys"] is True
    assert report["diagnostic_checks"]["impressions_have_full_row_duplicates"] is False
    assert report["duplicates"]["impressions"]["duplicate_impression_keys"]["count"] == 1
    assert report["duplicates"]["impressions"]["duplicate_impression_keys"]["examples"] == [
        {"userid": 1, "timestamp": 1494028800, "adgroup_id": 20}
    ]
    assert report["duplicates"]["impressions"]["duplicate_impression_keys"]["ratio"] == 0.25
    assert report["all_checks_passed"] is True


def test_build_quality_report_duplicate_impression_rows_are_informational():
    impressions, _, _ = _make_frames()
    impressions = pd.concat([impressions, impressions.iloc[[-1]]], ignore_index=True)

    report = build_quality_report(_make_bundle(impressions=impressions))

    details = report["duplicates"]["impressions"]["full_row_duplicates"]
    assert details["count"] == 1
    assert details["ratio"] == 0.2
    assert details["examples"] == [
        {"userid": 2, "timestamp": 1494028950, "adgroup_id": 10, "clk": 1, "nonclk": 0}
    ]
    assert report["diagnostic_checks"]["impressions_have_full_row_duplicates"] is True
    assert report["all_checks_passed"] is True


def test_build_quality_report_duplicate_user_primary_key_fails():
    _, users, _ = _make_frames()
    users = pd.concat([users, users.iloc[[0]]], ignore_index=True)

    report = build_quality_report(_make_bundle(users=users))

    assert report["structural_checks"]["primary_keys_unique"] is False
    assert report["checks"]["users_no_duplicate_primary_keys"] is False
    assert report["duplicates"]["users"]["duplicate_primary_keys"]["count"] == 1
    assert report["all_checks_passed"] is False


def test_build_quality_report_duplicate_ad_primary_key_fails():
    _, _, ads = _make_frames()
    ads = pd.concat([ads, ads.iloc[[0]]], ignore_index=True)

    report = build_quality_report(_make_bundle(ads=ads))

    assert report["structural_checks"]["primary_keys_unique"] is False
    assert report["checks"]["ads_no_duplicate_primary_keys"] is False
    assert report["duplicates"]["ads"]["duplicate_primary_keys"]["count"] == 1
    assert report["all_checks_passed"] is False


def test_build_quality_report_all_checks_passed_uses_invariant_checks_only():
    impressions, _, _ = _make_frames()
    impressions = pd.concat([impressions, impressions.iloc[[-1]]], ignore_index=True)

    report = build_quality_report(_make_bundle(impressions=impressions))

    assert all(report["diagnostic_checks"].values()) is True
    assert "impressions_no_duplicate_keys" not in report["checks"]
    assert "impressions_no_full_row_duplicates" not in report["checks"]
    assert report["all_checks_passed"] == all(report["checks"].values())
    assert report["all_checks_passed"] is True


def test_build_quality_report_missing_values_fails():
    impressions, _, _ = _make_frames()
    impressions = impressions.copy()
    impressions["clk"] = impressions["clk"].astype(float)
    impressions.loc[0, "clk"] = float("nan")

    report = build_quality_report(_make_bundle(impressions=impressions))

    assert report["structural_checks"]["no_missing_values"] is False
    assert report["all_checks_passed"] is False


def test_build_quality_report_missing_column_skips_dependent_sections():
    impressions, _, _ = _make_frames()
    impressions = impressions.drop(columns=["clk", "timestamp"])

    report = build_quality_report(_make_bundle(impressions=impressions))

    assert report["all_checks_passed"] is False
    assert report["tables"][IMPRESSIONS_FILE]["schema_valid"] is False
    assert report["timestamps"] is None
    assert report["labels"] is None
    assert report["duplicates"] is None
    assert report["diagnostic_checks"] is None
    assert report["referential_integrity"] is not None
    assert set(report["skipped_sections"]) == {"duplicates", "timestamps", "labels"}
    assert "impressions.timestamp" in report["skipped_sections"]["timestamps"]
    assert "impressions.timestamp" in report["skipped_sections"]["duplicates"]
    assert "impressions.clk" in report["skipped_sections"]["labels"]


def test_build_quality_report_is_json_serializable_and_deterministic():
    bundle = _make_bundle()

    first = build_quality_report(bundle)
    second = build_quality_report(bundle)

    first_text = json.dumps(first, indent=2, allow_nan=False)
    second_text = json.dumps(second, indent=2, allow_nan=False)
    assert first_text == second_text


# Save tests


def test_save_quality_report_writes_json(tmp_path):
    report = build_quality_report(_make_bundle())
    output_dir = tmp_path / "reports" / "eda"

    path = save_quality_report(report, output_dir)

    assert path == output_dir / "quality_summary.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report


def test_save_quality_report_rejects_raw_data_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = build_quality_report(_make_bundle())

    with pytest.raises(ValueError, match="raw data directory"):
        save_quality_report(report, Path("data/raw/eda_out"))

    assert not (tmp_path / "data" / "raw").exists()


def test_save_quality_report_does_not_modify_source_files(tmp_path):
    _write_fixture(tmp_path)
    paths = [tmp_path / name for name in (IMPRESSIONS_FILE, USERS_FILE, ADS_FILE)]
    before = {path.name: _file_hash(path) for path in paths}

    bundle = load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))
    report = build_quality_report(bundle)
    save_quality_report(report, tmp_path / "reports" / "eda")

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
    report = json.loads((output_dir / "quality_summary.json").read_text(encoding="utf-8"))
    assert report["all_checks_passed"] is True
    assert report["tables"][IMPRESSIONS_FILE]["n_rows"] == 4


def test_script_returns_one_on_failed_check(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_fixture(dataset_dir)
    impressions = pd.read_csv(dataset_dir / IMPRESSIONS_FILE)
    impressions.loc[0, "userid"] = 999
    impressions.to_csv(dataset_dir / IMPRESSIONS_FILE, index=False)
    output_dir = tmp_path / "reports"
    module = _load_script()

    exit_code = module.main(["--dataset-dir", str(dataset_dir), "--output-dir", str(output_dir)])

    assert exit_code == 1
    report = json.loads((output_dir / "quality_summary.json").read_text(encoding="utf-8"))
    assert report["all_checks_passed"] is False


def test_script_bounds_flags_must_be_given_together(tmp_path):
    module = _load_script()

    with pytest.raises(SystemExit):
        module.main(["--start-timestamp", "1494028800"])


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


def test_dev_dataset_quality_report():
    dataset_dir = REPO_ROOT / STATIC_DATASET_DIR
    if not dataset_dir.is_dir():
        pytest.skip(f"Static dataset not found: {dataset_dir}")

    bundle = load_dataset_bundle(dev_dataset_config(dataset_dir))
    report = build_quality_report(bundle, start_timestamp=1494028800, end_timestamp=1494720000)

    assert report["tables"][IMPRESSIONS_FILE]["n_rows"] == DEV_ROW_COUNTS[IMPRESSIONS_FILE]
    assert report["tables"][USERS_FILE]["n_rows"] == DEV_ROW_COUNTS[USERS_FILE]
    assert report["tables"][ADS_FILE]["n_rows"] == DEV_ROW_COUNTS[ADS_FILE]
    assert report["skipped_sections"] == {}
    assert report["checks"], "checks must not be empty"
    assert report["all_checks_passed"] is True
    assert report["all_checks_passed"] == all(report["checks"].values())
    assert "impressions_no_duplicate_keys" not in report["checks"]
    assert "impressions_no_full_row_duplicates" not in report["checks"]
    assert report["checks"]["users_no_duplicate_primary_keys"] is True
    assert report["checks"]["users_no_full_row_duplicates"] is True
    assert report["checks"]["ads_no_duplicate_primary_keys"] is True
    assert report["checks"]["ads_no_full_row_duplicates"] is True

    imp_duplicates = report["duplicates"]["impressions"]
    full_rows = imp_duplicates["full_row_duplicates"]
    keys = imp_duplicates["duplicate_impression_keys"]
    assert full_rows["count"] == 77
    assert full_rows["ratio"] == pytest.approx(77 / DEV_ROW_COUNTS[IMPRESSIONS_FILE])
    assert 0 < len(full_rows["examples"]) <= 5
    assert keys["count"] == 86
    assert keys["ratio"] == pytest.approx(86 / DEV_ROW_COUNTS[IMPRESSIONS_FILE])
    assert 0 < len(keys["examples"]) <= 5
    assert keys["key"] == ["userid", "timestamp", "adgroup_id"]
    assert report["diagnostic_checks"] == {
        "impressions_have_duplicate_keys": True,
        "impressions_have_full_row_duplicates": True,
    }
