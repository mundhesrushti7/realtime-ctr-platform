"""Tests for the Stage 3 EDA dataset loader."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from ctr_platform.data.validation import (
    SCHEMA_AD_FEATURE,
    SCHEMA_RAW_SAMPLE,
    SCHEMA_USER_PROFILE,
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
from ctr_platform.eda.loading import load_dataset_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fixture(directory: Path) -> None:
    """Write a small valid dataset with unsorted timestamps."""
    impressions = pd.DataFrame(
        {
            "userid": [2, 1, 2, 1],
            "timestamp": [1494028900, 1494028800, 1494028950, 1494028820],
            "adgroup_id": [10, 20, 10, 20],
            "clk": [0, 1, 1, 0],
            "nonclk": [1, 0, 0, 1],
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
    impressions.to_csv(directory / IMPRESSIONS_FILE, index=False)
    users.to_csv(directory / USERS_FILE, index=False)
    ads.to_csv(directory / ADS_FILE, index=False)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_loader_returns_all_three_tables_with_schema_columns(tmp_path):
    _write_fixture(tmp_path)

    bundle = load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))

    assert list(bundle.impressions.columns) == list(SCHEMA_RAW_SAMPLE)
    assert list(bundle.users.columns) == list(SCHEMA_USER_PROFILE)
    assert list(bundle.ads.columns) == list(SCHEMA_AD_FEATURE)
    assert bundle.source_dir == tmp_path
    assert len(bundle.impressions) == 4
    assert len(bundle.users) == 2
    assert len(bundle.ads) == 2


def test_loader_preserves_source_row_order(tmp_path):
    _write_fixture(tmp_path)

    bundle = load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))

    assert bundle.impressions["timestamp"].tolist() == [
        1494028900,
        1494028800,
        1494028950,
        1494028820,
    ]
    assert bundle.impressions.index.tolist() == [0, 1, 2, 3]


def test_missing_directory_raises_file_not_found(tmp_path):
    missing = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        load_dataset_bundle(DatasetConfig(dataset_dir=missing))


def test_missing_file_raises_file_not_found_with_name(tmp_path):
    _write_fixture(tmp_path)
    (tmp_path / USERS_FILE).unlink()

    with pytest.raises(FileNotFoundError, match=USERS_FILE):
        load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))


def test_missing_column_raises_value_error_with_column_name(tmp_path):
    _write_fixture(tmp_path)
    impressions = pd.read_csv(tmp_path / IMPRESSIONS_FILE).drop(columns=["clk"])
    impressions.to_csv(tmp_path / IMPRESSIONS_FILE, index=False)

    with pytest.raises(ValueError, match="clk"):
        load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))


def test_dtype_mismatch_raises_value_error(tmp_path):
    _write_fixture(tmp_path)
    ads = pd.read_csv(tmp_path / ADS_FILE)
    ads["price"] = ads["price"].astype(float)
    ads.to_csv(tmp_path / ADS_FILE, index=False)

    with pytest.raises(ValueError, match="dtype mismatches"):
        load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))


def test_row_count_mismatch_raises_value_error(tmp_path):
    _write_fixture(tmp_path)
    config = DatasetConfig(
        dataset_dir=tmp_path,
        expected_row_counts=((IMPRESSIONS_FILE, 5),),
    )

    with pytest.raises(ValueError, match="raw_sample.csv: expected 5 rows, got 4"):
        load_dataset_bundle(config)


def test_row_counts_are_optional(tmp_path):
    _write_fixture(tmp_path)

    bundle = load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))

    assert len(bundle.impressions) == 4


def test_unknown_file_in_expected_row_counts_raises_value_error(tmp_path):
    _write_fixture(tmp_path)
    config = DatasetConfig(dataset_dir=tmp_path, expected_row_counts=(("other.csv", 1),))

    with pytest.raises(ValueError, match="Unknown file names"):
        load_dataset_bundle(config)


def test_loader_does_not_modify_source_files(tmp_path):
    _write_fixture(tmp_path)
    paths = [tmp_path / name for name in (IMPRESSIONS_FILE, USERS_FILE, ADS_FILE)]
    before = {path.name: _file_hash(path) for path in paths}

    load_dataset_bundle(DatasetConfig(dataset_dir=tmp_path))

    after = {path.name: _file_hash(path) for path in paths}
    assert after == before


def test_dev_config_uses_static_dataset_directory_by_default():
    config = dev_dataset_config()

    assert config.dataset_dir == STATIC_DATASET_DIR
    assert dict(config.expected_row_counts) == DEV_ROW_COUNTS


def test_dev_dataset_is_loaded_with_expected_row_counts_and_order():
    dataset_dir = REPO_ROOT / STATIC_DATASET_DIR
    if not dataset_dir.is_dir():
        pytest.skip(f"Static dataset not found: {dataset_dir}")

    bundle = load_dataset_bundle(dev_dataset_config(dataset_dir))

    assert len(bundle.impressions) == DEV_ROW_COUNTS[IMPRESSIONS_FILE]
    assert len(bundle.users) == DEV_ROW_COUNTS[USERS_FILE]
    assert len(bundle.ads) == DEV_ROW_COUNTS[ADS_FILE]
    assert bundle.impressions["timestamp"].is_monotonic_increasing
