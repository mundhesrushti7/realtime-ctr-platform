"""Dataset structure and quality summary for Stage 3 EDA.

This module describes the loaded dataset and reports data-quality checks. It
reuses the validation helpers in ``ctr_platform.data.validation`` so the
quality rules stay in one place.

Duplicate counts use pandas ``duplicated(keep="first")``. For each key, the
count is the number of rows beyond the first row of each duplicate group. It
is not the number of distinct duplicate groups. For example, three identical
rows give a count of 2. The ratio is the count divided by the table row count.

Impression-level duplicates are permitted by the dataset specification
(``docs/synthetic-dataset-specification.md``, Section 3.1). The generator has no
impression identifier, samples timestamps at second precision, and can make
exact duplicate rows. Impression duplicate counts, ratios, and examples are
reported as informational diagnostics. They are not invariant checks and do not
affect ``all_checks_passed``. Duplicate primary keys in the ``users`` and
``ads`` lookup tables are invariant failures because those tables require
unique ``userid`` and ``adgroup_id`` values.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ctr_platform.data.validation import (
    SCHEMA_AD_FEATURE,
    SCHEMA_RAW_SAMPLE,
    SCHEMA_USER_PROFILE,
    validate_schema,
    validate_structure,
    validate_timestamps_design,
    validate_timestamps_structural,
    wilson_confidence_interval,
)
from ctr_platform.eda.config import ADS_FILE, IMPRESSIONS_FILE, USERS_FILE
from ctr_platform.eda.loading import DatasetBundle

DEFAULT_REPORT_DIR = Path("reports/eda")
REPORT_FILE_NAME = "quality_summary.json"
RAW_DATA_DIR = Path("data/raw")
MAX_EXAMPLES = 5


def _to_native(value: Any) -> Any:
    """Convert a NumPy scalar to a native Python value."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


def summarize_table(df: pd.DataFrame, schema: dict[str, str]) -> dict[str, Any]:
    """Summarize rows, columns, dtypes, missing values, and schema validity."""
    missing = {column: int(df[column].isna().sum()) for column in df.columns}
    return {
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {column: str(df[column].dtype) for column in df.columns},
        "missing": missing,
        "missing_total": int(sum(missing.values())),
        "schema_valid": bool(validate_schema(df, schema)),
    }


def _count_duplicates(df: pd.DataFrame, subset: list[str] | None) -> dict[str, Any]:
    """Count duplicate rows with ``keep="first"`` and collect few examples."""
    mask = df.duplicated(subset=subset, keep="first")
    examples: list[dict[str, Any]] = []
    if mask.any():
        columns = subset if subset is not None else list(df.columns)
        records = df.loc[mask, columns].head(MAX_EXAMPLES).to_dict("records")
        examples = [
            {column: _to_native(value) for column, value in record.items()} for record in records
        ]
    count = int(mask.sum())
    n_rows = int(len(df))
    ratio = float(count / n_rows) if n_rows else 0.0
    result: dict[str, Any] = {"count": count, "ratio": ratio, "examples": examples}
    if subset is not None:
        result["key"] = list(subset)
    return result


def summarize_duplicates(bundle: DatasetBundle) -> dict[str, Any]:
    """Count full-row duplicates and duplicate key rows in each table.

    A count is the number of extra rows after the first row of each duplicate
    group (pandas ``duplicated(keep="first")``). A ratio is the count divided
    by the table row count. Impression duplicates are informational because the
    dataset specification permits them.
    """
    impressions = bundle.impressions
    users = bundle.users
    ads = bundle.ads
    return {
        "impressions": {
            "full_row_duplicates": _count_duplicates(impressions, None),
            "duplicate_impression_keys": _count_duplicates(
                impressions, ["userid", "timestamp", "adgroup_id"]
            ),
        },
        "users": {
            "full_row_duplicates": _count_duplicates(users, None),
            "duplicate_primary_keys": _count_duplicates(users, ["userid"]),
        },
        "ads": {
            "full_row_duplicates": _count_duplicates(ads, None),
            "duplicate_primary_keys": _count_duplicates(ads, ["adgroup_id"]),
        },
    }


def summarize_timestamps(
    timestamps: pd.Series,
    start_timestamp: int | None = None,
    end_timestamp: int | None = None,
) -> dict[str, Any]:
    """Summarize timestamp range, order, and optional bounds.

    Raises:
        ValueError: If the timestamps series is empty.
    """
    structural = validate_timestamps_structural(timestamps)
    design = validate_timestamps_design(
        timestamps, {"start_timestamp": start_timestamp, "end_timestamp": end_timestamp}
    )
    t_min = int(timestamps.min())
    t_max = int(timestamps.max())
    return {
        **structural,
        **design,
        "min": t_min,
        "max": t_max,
        "min_utc": datetime.fromtimestamp(t_min, tz=UTC).isoformat(),
        "max_utc": datetime.fromtimestamp(t_max, tz=UTC).isoformat(),
        "span_days": float((t_max - t_min) / 86400),
    }


def summarize_referential_integrity(bundle: DatasetBundle) -> dict[str, Any]:
    """Report orphan impression keys and entity coverage."""
    impressions = bundle.impressions
    users = bundle.users
    ads = bundle.ads

    user_keys = set(users["userid"].tolist())
    ad_keys = set(ads["adgroup_id"].tolist())
    impression_user_keys = set(impressions["userid"].tolist())
    impression_ad_keys = set(impressions["adgroup_id"].tolist())

    orphan_users = impressions.loc[~impressions["userid"].isin(user_keys), "userid"]
    orphan_ads = impressions.loc[~impressions["adgroup_id"].isin(ad_keys), "adgroup_id"]

    return {
        "orphan_userids": {
            "count": int(len(orphan_users)),
            "examples": sorted({_to_native(v) for v in orphan_users.tolist()})[:MAX_EXAMPLES],
        },
        "orphan_adgroup_ids": {
            "count": int(len(orphan_ads)),
            "examples": sorted({_to_native(v) for v in orphan_ads.tolist()})[:MAX_EXAMPLES],
        },
        "users_in_impressions": int(len(impression_user_keys)),
        "ads_in_impressions": int(len(impression_ad_keys)),
        "users_without_impressions": int(
            sum(1 for key in user_keys if key not in impression_user_keys)
        ),
        "ads_without_impressions": int(sum(1 for key in ad_keys if key not in impression_ad_keys)),
    }


def summarize_labels(impressions: pd.DataFrame) -> dict[str, Any]:
    """Report click-label validity, exclusivity, CTR, and Wilson CI."""
    clk = impressions["clk"]
    nonclk = impressions["nonclk"]

    invalid_clk_rows = int((~clk.isin([0, 1])).sum())
    invalid_nonclk_rows = int((~nonclk.isin([0, 1])).sum())
    not_exclusive_rows = int(((clk + nonclk) != 1).sum())
    binary_valid = bool(invalid_clk_rows == 0 and invalid_nonclk_rows == 0)
    mutually_exclusive = bool(not_exclusive_rows == 0)

    n_impressions = int(len(impressions))
    n_clicks = int(clk.sum())
    ctr = float(n_clicks / n_impressions) if n_impressions else None

    ctr_ci_wilson = None
    if binary_valid and n_impressions > 0 and 0 <= n_clicks <= n_impressions:
        lower, upper = wilson_confidence_interval(n_clicks, n_impressions)
        ctr_ci_wilson = [float(lower), float(upper)]

    return {
        "n_impressions": n_impressions,
        "n_clicks": n_clicks,
        "ctr": ctr,
        "ctr_ci_wilson": ctr_ci_wilson,
        "clk_values": sorted(_to_native(v) for v in clk.unique().tolist()),
        "nonclk_values": sorted(_to_native(v) for v in nonclk.unique().tolist()),
        "invalid_clk_rows": invalid_clk_rows,
        "invalid_nonclk_rows": invalid_nonclk_rows,
        "not_exclusive_rows": not_exclusive_rows,
        "binary_valid": binary_valid,
        "mutually_exclusive": mutually_exclusive,
    }


def _missing_columns(
    requirements: list[tuple[str, set[str], list[str]]],
) -> list[str]:
    """Return missing column names as ``table.column`` strings."""
    missing: list[str] = []
    for table_name, columns, required in requirements:
        for column in required:
            if column not in columns:
                missing.append(f"{table_name}.{column}")
    return missing


def build_quality_report(
    bundle: DatasetBundle,
    start_timestamp: int | None = None,
    end_timestamp: int | None = None,
) -> dict[str, Any]:
    """Build the dataset structure and quality report.

    Bad data gives a report with failed checks. When columns needed for a
    section are missing, that section is ``None`` and the reason is stored in
    ``skipped_sections``.

    Returns:
        A JSON-serializable dict with native Python values only.
    """
    impressions = bundle.impressions
    users = bundle.users
    ads = bundle.ads

    tables = {
        IMPRESSIONS_FILE: summarize_table(impressions, SCHEMA_RAW_SAMPLE),
        USERS_FILE: summarize_table(users, SCHEMA_USER_PROFILE),
        ADS_FILE: summarize_table(ads, SCHEMA_AD_FEATURE),
    }

    structural = validate_structure(impressions, users, ads)
    structural_checks = {name: bool(value) for name, value in structural.items()}
    checks: dict[str, bool] = dict(structural_checks)
    skipped: dict[str, str] = {}

    imp_cols = set(impressions.columns)
    user_cols = set(users.columns)
    ad_cols = set(ads.columns)

    # Duplicates
    missing = _missing_columns(
        [
            ("impressions", imp_cols, ["userid", "timestamp", "adgroup_id"]),
            ("users", user_cols, ["userid"]),
            ("ads", ad_cols, ["adgroup_id"]),
        ]
    )
    duplicates: dict[str, Any] | None
    diagnostic_checks: dict[str, bool] | None
    if missing:
        duplicates = None
        diagnostic_checks = None
        skipped["duplicates"] = "required columns missing: " + ", ".join(missing)
    else:
        duplicates = summarize_duplicates(bundle)
        # Impression duplicates are permitted by the dataset specification.
        # Report them as informational diagnostics, not invariant checks.
        diagnostic_checks = {
            "impressions_have_duplicate_keys": duplicates["impressions"][
                "duplicate_impression_keys"
            ]["count"]
            > 0,
            "impressions_have_full_row_duplicates": duplicates["impressions"][
                "full_row_duplicates"
            ]["count"]
            > 0,
        }
        checks.update(
            {
                "users_no_duplicate_primary_keys": duplicates["users"]["duplicate_primary_keys"][
                    "count"
                ]
                == 0,
                "users_no_full_row_duplicates": duplicates["users"]["full_row_duplicates"]["count"]
                == 0,
                "ads_no_duplicate_primary_keys": duplicates["ads"]["duplicate_primary_keys"][
                    "count"
                ]
                == 0,
                "ads_no_full_row_duplicates": duplicates["ads"]["full_row_duplicates"]["count"]
                == 0,
            }
        )

    # Timestamps
    missing = _missing_columns([("impressions", imp_cols, ["timestamp"])])
    timestamps: dict[str, Any] | None
    if missing:
        timestamps = None
        skipped["timestamps"] = "required columns missing: " + ", ".join(missing)
    else:
        timestamps = summarize_timestamps(
            impressions["timestamp"],
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        if timestamps["within_expected_bounds"] is not None:
            checks["timestamps_within_expected_bounds"] = bool(timestamps["within_expected_bounds"])

    # Referential integrity
    missing = _missing_columns(
        [
            ("impressions", imp_cols, ["userid", "adgroup_id"]),
            ("users", user_cols, ["userid"]),
            ("ads", ad_cols, ["adgroup_id"]),
        ]
    )
    referential: dict[str, Any] | None
    if missing:
        referential = None
        skipped["referential_integrity"] = "required columns missing: " + ", ".join(missing)
    else:
        referential = summarize_referential_integrity(bundle)
        checks["referential_orphan_userids_zero"] = referential["orphan_userids"]["count"] == 0
        checks["referential_orphan_adgroup_ids_zero"] = (
            referential["orphan_adgroup_ids"]["count"] == 0
        )

    # Labels
    missing = _missing_columns([("impressions", imp_cols, ["clk", "nonclk"])])
    labels: dict[str, Any] | None
    if missing:
        labels = None
        skipped["labels"] = "required columns missing: " + ", ".join(missing)
    else:
        labels = summarize_labels(impressions)
        checks["labels_binary_valid"] = bool(labels["binary_valid"])
        checks["labels_mutually_exclusive_valid"] = bool(labels["mutually_exclusive"])

    checks = {name: bool(value) for name, value in checks.items()}

    return {
        "dataset_dir": str(bundle.source_dir),
        "tables": tables,
        "structural_checks": structural_checks,
        "duplicates": duplicates,
        "timestamps": timestamps,
        "referential_integrity": referential,
        "labels": labels,
        "skipped_sections": skipped,
        "checks": checks,
        "diagnostic_checks": diagnostic_checks,
        "diagnostic_note": (
            "Impression-level full-row duplicates and duplicate "
            "(userid, timestamp, adgroup_id) keys are permitted by the dataset "
            "specification (docs/synthetic-dataset-specification.md, Section 3.1). "
            "They are informational diagnostics only and do not affect "
            "all_checks_passed."
        ),
        "all_checks_passed": bool(all(checks.values())),
    }


def save_quality_report(
    report: dict[str, Any], output_dir: Path | str = DEFAULT_REPORT_DIR
) -> Path:
    """Write the report as JSON and return the file path.

    Raises:
        ValueError: If the output directory is inside ``data/raw`` or if the
            report contains a value that is not valid JSON.
    """
    out_dir = Path(output_dir).resolve()
    raw_dir = RAW_DATA_DIR.resolve()
    if out_dir == raw_dir or raw_dir in out_dir.parents:
        raise ValueError(f"Refusing to write a report inside the raw data directory: {out_dir}")

    text = json.dumps(report, indent=2, allow_nan=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / REPORT_FILE_NAME
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path
