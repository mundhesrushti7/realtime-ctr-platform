"""Basic distributions and CTR summary for Stage 3 EDA.

This module reports descriptive distributions and overall CTR for the loaded
dataset. It does not analyze temporal patterns, entity concentration, or CTR
by feature level. Those topics stay in later EDA steps.

Handling rules:

- Missing values and invalid values are counted, not dropped silently.
- For categorical features, a missing value is NaN/None. A negative category
  ID, or a value that cannot be parsed as a number, is invalid. Missing values
  and invalid values are counted separately.
- CTR and its Wilson confidence interval are ``None`` when any label is
  invalid or the labels are not mutually exclusive.
- Per-entity clicks use valid click rows only: ``clk == 1`` in a row with valid,
  mutually exclusive labels. Invalid labels are never counted as clicks.
- JSON values are native Python values only. Output is deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctr_platform.data.validation import wilson_confidence_interval
from ctr_platform.eda.loading import DatasetBundle
from ctr_platform.eda.quality import DEFAULT_REPORT_DIR, RAW_DATA_DIR

DISTRIBUTIONS_REPORT_FILE_NAME = "distributions_summary.json"
MAX_LEVELS = 100
TOP_LEVELS = 25
HISTOGRAM_BINS = 10

USER_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "cms_segid",
    "cms_group_id",
    "final_gender_code",
    "age_level",
    "pvalue_level",
    "shopping_level",
    "occupation",
    "new_user_class_level",
)

AD_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "cate_id",
    "campaign_id",
    "customer",
    "brand",
)


def _to_native(value: Any) -> Any:
    """Convert a NumPy scalar to a native Python value."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


def _sort_key(value: Any) -> tuple[int, float, str]:
    """Sort numbers before text, with a stable fallback for other types."""
    native = _to_native(value)
    if isinstance(native, bool):
        return (0, float(native), "")
    if isinstance(native, (int, float)):
        return (0, float(native), "")
    return (1, 0.0, str(native))


def _label_row_masks(impressions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return masks for valid label rows and valid click rows.

    A valid label row has binary ``clk`` and ``nonclk`` values that are
    mutually exclusive. A valid click row is a valid label row with
    ``clk == 1`` and ``nonclk == 0``.
    """
    clk = impressions["clk"]
    nonclk = impressions["nonclk"]
    clk_valid = clk.isin([0, 1])
    nonclk_valid = nonclk.isin([0, 1])
    mutually_exclusive = ((clk == 1) & (nonclk == 0)) | ((clk == 0) & (nonclk == 1))
    valid_rows = clk_valid & nonclk_valid & mutually_exclusive
    click_rows = valid_rows & (clk == 1)
    return valid_rows, click_rows


def summarize_overall_ctr(impressions: pd.DataFrame) -> dict[str, Any]:
    """Summarize overall CTR from valid labels only.

    CTR and its Wilson confidence interval are ``None`` when any label is
    invalid or not mutually exclusive. Click counts include valid
    ``clk == 1`` rows only.
    """
    n_impressions = int(len(impressions))
    valid_rows, click_rows = _label_row_masks(impressions)

    clk = impressions["clk"]
    nonclk = impressions["nonclk"]
    invalid_clk_rows = int((~clk.isin([0, 1])).sum())
    invalid_nonclk_rows = int((~nonclk.isin([0, 1])).sum())
    binary_valid = bool(invalid_clk_rows == 0 and invalid_nonclk_rows == 0)

    clk_valid = clk.isin([0, 1])
    nonclk_valid = nonclk.isin([0, 1])
    mutually_exclusive_rows = ((clk == 1) & (nonclk == 0)) | ((clk == 0) & (nonclk == 1))
    not_exclusive_rows = int((clk_valid & nonclk_valid & ~mutually_exclusive_rows).sum())
    mutually_exclusive = bool(not_exclusive_rows == 0)

    n_clicks = int(click_rows.sum())
    labels_valid = bool(valid_rows.all())

    ctr: float | None = None
    ctr_ci_wilson: list[float] | None = None
    if labels_valid and n_impressions > 0:
        ctr = float(n_clicks / n_impressions)
        lower, upper = wilson_confidence_interval(n_clicks, n_impressions)
        ctr_ci_wilson = [float(lower), float(upper)]

    return {
        "n_impressions": n_impressions,
        "n_valid_label_rows": int(valid_rows.sum()),
        "n_invalid_label_rows": int((~valid_rows).sum()),
        "n_clicks": n_clicks,
        "ctr": ctr,
        "ctr_ci_wilson": ctr_ci_wilson,
        "invalid_clk_rows": invalid_clk_rows,
        "invalid_nonclk_rows": invalid_nonclk_rows,
        "not_exclusive_rows": not_exclusive_rows,
        "binary_valid": binary_valid,
        "mutually_exclusive": mutually_exclusive,
        "labels_valid": labels_valid,
    }


def _value_count_items(series: pd.Series) -> list[tuple[Any, int]]:
    """Return ``(value, count)`` pairs sorted by value."""
    counts = series.value_counts()
    return sorted(
        ((_to_native(value), int(count)) for value, count in counts.items()),
        key=lambda item: _sort_key(item[0]),
    )


def _label_value_distribution(series: pd.Series) -> dict[str, Any]:
    """Count label values, keeping missing and invalid values separate.

    Valid values are 0 or 1. Each valid value has a ratio using the count of
    valid observations for this label column as the denominator. When there
    are no valid observations, ratios are 0.0. Invalid values are listed in
    ``invalid_values`` with counts only.
    """
    n_total = int(len(series))
    missing_mask = series.isna()
    non_missing = series[~missing_mask]
    valid_mask = non_missing.isin([0, 1])
    valid_values = non_missing[valid_mask]
    invalid_values = non_missing[~valid_mask]
    n_valid = int(len(valid_values))
    return {
        "n_total": n_total,
        "n_missing": int(missing_mask.sum()),
        "n_invalid": int(len(invalid_values)),
        "n_valid": n_valid,
        "values": [
            {
                "value": value,
                "count": count,
                "ratio": float(count / n_valid) if n_valid else 0.0,
            }
            for value, count in _value_count_items(valid_values)
        ],
        "invalid_values": [
            {"value": value, "count": count} for value, count in _value_count_items(invalid_values)
        ],
    }


def summarize_label_distribution(impressions: pd.DataFrame) -> dict[str, Any]:
    """Summarize the value counts of ``clk`` and ``nonclk``."""
    return {
        "clk": _label_value_distribution(impressions["clk"]),
        "nonclk": _label_value_distribution(impressions["nonclk"]),
    }


def _numeric_stats(values: pd.Series) -> dict[str, Any]:
    """Return descriptive statistics for a numeric series."""
    count = int(len(values))
    if count == 0:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    return {
        "count": count,
        "min": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "p90": float(values.quantile(0.90)),
        "p95": float(values.quantile(0.95)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if count > 1 else None,
    }


def summarize_numeric_feature(
    series: pd.Series, name: str, bins: int = HISTOGRAM_BINS
) -> dict[str, Any]:
    """Summarize a numeric feature with statistics and a fixed-width histogram.

    Missing values are NaN/None values. Values that cannot be parsed as a
    number or that are negative are invalid. The histogram uses ``bins``
    fixed-width bins between the observed minimum and maximum of valid values.

    Raises:
        ValueError: If ``bins`` is less than 1.
    """
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")

    numeric = pd.to_numeric(series, errors="coerce")
    missing_mask = series.isna()
    unparseable_mask = numeric.isna() & ~missing_mask
    negative_mask = numeric < 0
    invalid_mask = unparseable_mask | negative_mask
    valid_mask = ~missing_mask & ~invalid_mask
    valid_values = numeric[valid_mask].astype("float64")

    count = int(len(valid_values))
    if count == 0:
        bin_edges: list[float] = []
        bin_counts: list[int] = []
    else:
        low = float(valid_values.min())
        high = float(valid_values.max())
        if low == high:
            bin_edges = [low] * (bins + 1)
            bin_counts = [count] + [0] * (bins - 1)
        else:
            raw_counts, raw_edges = np.histogram(
                valid_values.to_numpy(), bins=bins, range=(low, high)
            )
            bin_edges = [float(edge) for edge in raw_edges]
            bin_counts = [int(value) for value in raw_counts]

    return {
        "name": name,
        "n_total": int(len(series)),
        "n_missing": int(missing_mask.sum()),
        "n_invalid": int(invalid_mask.sum()),
        "n_valid": int(valid_mask.sum()),
        "stats": _numeric_stats(valid_values),
        "histogram": {
            "bins": int(bins),
            "bin_edges": bin_edges,
            "bin_counts": bin_counts,
        },
    }


def summarize_categorical_feature(series: pd.Series, name: str) -> dict[str, Any]:
    """Summarize a categorical feature with counts and ratios.

    Missing values are NaN/None values. Negative IDs and values that cannot be
    parsed as a number are invalid. Missing and invalid values are counted
    separately.

    When the number of unique valid levels is at most ``MAX_LEVELS``, all
    levels are listed. Otherwise the top ``TOP_LEVELS`` levels by count are
    listed and the remaining levels are aggregated into an "other" count.
    Levels are sorted by count descending, then by value ascending.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    missing_mask = series.isna()
    unparseable_mask = numeric.isna() & ~missing_mask
    negative_mask = numeric < 0
    invalid_mask = unparseable_mask | negative_mask
    valid_mask = ~missing_mask & ~invalid_mask
    valid_values = numeric[valid_mask].astype("int64")

    n_valid = int(len(valid_values))
    counts = valid_values.value_counts()
    items = sorted(
        ((int(value), int(count)) for value, count in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    n_unique = len(items)
    truncated = bool(n_unique > MAX_LEVELS)
    included = items[:TOP_LEVELS] if truncated else items

    levels = [
        {
            "value": value,
            "count": count,
            "ratio": float(count / n_valid) if n_valid else 0.0,
        }
        for value, count in included
    ]
    other_count = n_valid - sum(count for _, count in included)

    return {
        "name": name,
        "n_total": int(len(series)),
        "n_missing": int(missing_mask.sum()),
        "n_invalid": int(invalid_mask.sum()),
        "n_valid": n_valid,
        "n_unique": n_unique,
        "truncated": truncated,
        "levels": levels,
        "other_count": int(other_count),
        "other_ratio": float(other_count / n_valid) if n_valid else 0.0,
        "other_levels": int(n_unique - len(included)),
    }


def _entity_count_stats(values: pd.Series) -> dict[str, Any]:
    """Return descriptive counts per lookup entity."""
    count = int(len(values))
    if count == 0:
        return {"count": 0, "min": None, "median": None, "p90": None, "max": None, "mean": None}
    return {
        "count": count,
        "min": int(values.min()),
        "median": float(values.median()),
        "p90": float(values.quantile(0.90)),
        "max": int(values.max()),
        "mean": float(values.mean()),
    }


def summarize_entity_activity(
    impressions: pd.DataFrame,
    entity_column: str,
    lookup_keys: pd.Series,
) -> dict[str, Any]:
    """Summarize impressions and valid clicks per entity.

    Args:
        impressions: Impression table with ``entity_column`` and label columns.
        entity_column: Entity key column in ``impressions`` (``userid`` or
            ``adgroup_id``).
        lookup_keys: Primary key values from the matching lookup table. The
            total entity count comes from these keys, not from impressions.

    Returns:
        A JSON-serializable summary. Total entities, entities with impressions,
        and entities without impressions use lookup keys. Impression, click,
        and invalid-label counts use rows with a non-missing entity key as one
        consistent population. Rows with a missing entity key are counted in
        ``n_missing_entity_keys`` and are never attributed to an entity. Rows
        with a missing entity key and an invalid label are counted in
        ``n_invalid_label_rows_missing_entity_key``. Per-entity clicks use
        valid ``clk == 1`` rows only. Per-entity statistics include lookup
        entities with zero impressions.
    """
    lookup_set = set(pd.Series(lookup_keys).dropna().tolist())
    entity_values = impressions[entity_column]
    entity_present = entity_values.notna()
    missing_entity = ~entity_present
    present_entities = entity_values[entity_present].astype("int64")
    impression_keys = set(present_entities.tolist())

    with_impressions = len(lookup_set & impression_keys)
    without_impressions = len(lookup_set - impression_keys)

    valid_rows, click_rows = _label_row_masks(impressions)
    entity_valid_rows = valid_rows & entity_present
    entity_click_rows = click_rows & entity_present

    all_keys = sorted(lookup_set)
    impression_counts = present_entities.value_counts()
    click_counts = entity_values[entity_click_rows].astype("int64").value_counts()
    impressions_per_entity = impression_counts.reindex(all_keys, fill_value=0).astype("int64")
    clicks_per_entity = click_counts.reindex(all_keys, fill_value=0).astype("int64")

    outside_lookup = entity_present & ~entity_values.isin(lookup_set)

    return {
        "entity_column": entity_column,
        "n_rows_total": int(len(impressions)),
        "n_missing_entity_keys": int(missing_entity.sum()),
        "n_entities_total": int(len(lookup_set)),
        "n_entities_with_impressions": int(with_impressions),
        "n_entities_without_impressions": int(without_impressions),
        "n_impressions": int(entity_present.sum()),
        "n_valid_label_rows": int(entity_valid_rows.sum()),
        "n_click_rows_valid": int(entity_click_rows.sum()),
        "n_invalid_label_rows": int((~valid_rows & entity_present).sum()),
        "n_invalid_label_rows_missing_entity_key": int((~valid_rows & missing_entity).sum()),
        "n_impressions_outside_lookup": int(outside_lookup.sum()),
        "impressions_per_entity": _entity_count_stats(impressions_per_entity),
        "clicks_per_entity": _entity_count_stats(clicks_per_entity),
    }


def _missing_columns(
    requirements: list[tuple[str, set[str], list[str]]],
) -> list[str]:
    """Return missing column names as ``table.column`` strings."""
    missing: list[str] = []
    for _, columns, required in requirements:
        for column in required:
            if column not in columns:
                missing.append(f"{_}.{column}")
    return missing


def build_distributions_report(bundle: DatasetBundle) -> dict[str, Any]:
    """Build the basic distributions and overall CTR report.

    When columns needed for a section are missing, that section is ``None``
    and the reason is stored in ``skipped_sections``. ``complete`` is True
    only when no section is skipped. ``labels_valid`` is True only when the
    label section exists and every label row is valid.

    Returns:
        A JSON-serializable dict with native Python values only.
    """
    impressions = bundle.impressions
    users = bundle.users
    ads = bundle.ads

    imp_cols = set(impressions.columns)
    user_cols = set(users.columns)
    ad_cols = set(ads.columns)

    skipped: dict[str, str] = {}

    # Overall CTR and label distributions
    missing = _missing_columns([("impressions", imp_cols, ["clk", "nonclk"])])
    overall_ctr: dict[str, Any] | None
    labels: dict[str, Any] | None
    if missing:
        reason = "required columns missing: " + ", ".join(missing)
        overall_ctr = None
        labels = None
        skipped["overall_ctr"] = reason
        skipped["labels"] = reason
    else:
        overall_ctr = summarize_overall_ctr(impressions)
        labels = summarize_label_distribution(impressions)

    # Numeric features
    missing = _missing_columns([("ads", ad_cols, ["price"])])
    numeric_features: dict[str, Any] | None
    if missing:
        numeric_features = None
        skipped["numeric_features"] = "required columns missing: " + ", ".join(missing)
    else:
        numeric_features = {"price": summarize_numeric_feature(ads["price"], "price")}

    # Categorical features
    missing = _missing_columns(
        [
            ("users", user_cols, list(USER_CATEGORICAL_FEATURES)),
            ("ads", ad_cols, list(AD_CATEGORICAL_FEATURES)),
        ]
    )
    categorical_features: dict[str, Any] | None
    if missing:
        categorical_features = None
        skipped["categorical_features"] = "required columns missing: " + ", ".join(missing)
    else:
        categorical_features = {
            "users": {
                name: summarize_categorical_feature(users[name], name)
                for name in USER_CATEGORICAL_FEATURES
            },
            "ads": {
                name: summarize_categorical_feature(ads[name], name)
                for name in AD_CATEGORICAL_FEATURES
            },
        }

    # Entity activity
    missing = _missing_columns(
        [
            ("impressions", imp_cols, ["userid", "adgroup_id", "clk", "nonclk"]),
            ("users", user_cols, ["userid"]),
            ("ads", ad_cols, ["adgroup_id"]),
        ]
    )
    entity_activity: dict[str, Any] | None
    if missing:
        entity_activity = None
        skipped["entity_activity"] = "required columns missing: " + ", ".join(missing)
    else:
        entity_activity = {
            "users": summarize_entity_activity(impressions, "userid", users["userid"]),
            "ads": summarize_entity_activity(impressions, "adgroup_id", ads["adgroup_id"]),
        }

    labels_valid = bool(
        overall_ctr is not None
        and overall_ctr["binary_valid"]
        and overall_ctr["mutually_exclusive"]
        and overall_ctr["n_invalid_label_rows"] == 0
    )

    return {
        "dataset_dir": str(bundle.source_dir),
        "overall_ctr": overall_ctr,
        "labels": labels,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "entity_activity": entity_activity,
        "skipped_sections": skipped,
        "complete": len(skipped) == 0,
        "labels_valid": labels_valid,
    }


def save_distributions_report(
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
    path = out_dir / DISTRIBUTIONS_REPORT_FILE_NAME
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path
