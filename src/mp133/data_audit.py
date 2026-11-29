"""Data quality audit for MP133 raw datasets.

Programmatically inspects raw train, later, and holdout CSV files for the seven
MP133 data quality issues without modifying any raw data on disk.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

TARGET_COL = "litres_per_day"
STUCK_SENSOR_MIN_DAYS = 14


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline configuration from params.yaml."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: str | Path) -> str:
    """Compute the hex SHA-256 digest of a file without altering it."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> dict[str, Any]:
    """Identify columns in train_df (excluding target) missing from holdout_df."""
    extra_cols = [
        col for col in train_df.columns if col != target_col and col not in holdout_df.columns
    ]
    numeric_features = [
        col
        for col in train_df.select_dtypes(include="number").columns
        if col != target_col
    ]
    correlations = {
        col: float(train_df[col].corr(train_df[target_col]))
        for col in numeric_features
        if target_col in train_df.columns
    }
    max_corr_col = max(correlations, key=lambda c: abs(correlations[c])) if correlations else None
    return {
        "present": len(extra_cols) > 0,
        "columns": extra_cols,
        "max_abs_target_corr": (
            {"column": max_corr_col, "corr": round(correlations[max_corr_col], 4)}
            if max_corr_col
            else None
        ),
    }


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str = "tower",
    target_col: str = TARGET_COL,
    expected_factor: float = 10.764,
) -> dict[str, Any]:
    """Compare numeric group means and medians across tower to spot unit mixups."""
    numeric_cols = [
        col for col in train_df.select_dtypes(include="number").columns if col != target_col
    ]
    findings: list[dict[str, Any]] = []
    stats_by_col: dict[str, pd.DataFrame] = {}

    for col in numeric_cols:
        grouped = train_df.groupby(group_col)[col].agg(["count", "mean", "median", "min", "max"])
        stats_by_col[col] = grouped
        medians = grouped["median"].replace(0, float("nan")).dropna()
        if len(medians) < 2:
            continue
        max_group = str(grouped["median"].idxmax())
        other_medians = grouped.loc[grouped.index != max_group, "median"]
        baseline_median = float(other_medians.median())
        other_means = grouped.loc[grouped.index != max_group, "mean"]
        baseline_mean = float(other_means.mean())
        if baseline_median > 0 and baseline_mean > 0:
            median_ratio = float(grouped.loc[max_group, "median"] / baseline_median)
            mean_ratio = float(grouped.loc[max_group, "mean"] / baseline_mean)
            if median_ratio > 5.0 or mean_ratio > 5.0:
                findings.append(
                    {
                        "column": col,
                        "group_value": max_group,
                        "mean_ratio": round(mean_ratio, 4),
                        "median_ratio": round(median_ratio, 4),
                        "expected_factor": expected_factor,
                    }
                )

    return {
        "present": len(findings) > 0,
        "findings": findings,
        "garden_area_stats": stats_by_col.get("garden_area_m2"),
    }


def check_sentinel_value(
    train_df: pd.DataFrame,
    sentinel_value: int | float = -999,
) -> dict[str, Any]:
    """Check numeric columns for negative or sentinel placeholder values."""
    numeric_cols = train_df.select_dtypes(include="number").columns
    matches: list[dict[str, Any]] = []
    for col in numeric_cols:
        neg_series = train_df[col][train_df[col] < 0]
        if not neg_series.empty:
            val_counts = {float(k): int(v) for k, v in neg_series.value_counts().items()}
            sentinel_count = int((train_df[col] == sentinel_value).sum())
            matches.append(
                {
                    "column": col,
                    "negative_value_counts": val_counts,
                    "sentinel_value": sentinel_value,
                    "sentinel_count": sentinel_count,
                }
            )
    return {
        "present": len(matches) > 0,
        "matches": matches,
    }


def check_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count exact duplicate rows in train_df."""
    dup_count = int(train_df.duplicated().sum())
    return {
        "present": dup_count > 0,
        "count": dup_count,
        "total_rows": int(len(train_df)),
        "unique_rows": int(len(train_df) - dup_count),
    }


def _find_long_runs(
    df: pd.DataFrame,
    numeric_cols: list[str],
    date_col: str,
    min_days: int,
    scope: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Find contiguous runs of identical values exceeding min_days."""
    sort_cols = [date_col, "record_id"] if "record_id" in df.columns else [date_col]
    ordered = df.sort_values(sort_cols).reset_index(drop=True)
    dates = pd.to_datetime(ordered[date_col])

    flagged: list[dict[str, Any]] = []
    max_days_by_col: dict[str, int] = {}

    for col in numeric_cols:
        series = ordered[col]
        run_ids = (series != series.shift()).cumsum()
        grouped = ordered.assign(_date=dates).groupby(run_ids).agg(
            value=(col, "first"),
            start_date=("_date", "first"),
            end_date=("_date", "last"),
            row_count=(col, "size"),
        )
        grouped["days"] = (grouped["end_date"] - grouped["start_date"]).dt.days + 1
        max_days = int(grouped["days"].max()) if not grouped.empty else 0
        max_days_by_col[col] = max(max_days_by_col.get(col, 0), max_days)

        long_runs = grouped[grouped["days"] > min_days]
        for _, row in long_runs.iterrows():
            flagged.append(
                {
                    "scope": scope,
                    "column": col,
                    "value": row["value"],
                    "start_date": row["start_date"].strftime("%Y-%m-%d"),
                    "end_date": row["end_date"].strftime("%Y-%m-%d"),
                    "days": int(row["days"]),
                    "row_count": int(row["row_count"]),
                }
            )
    return flagged, max_days_by_col


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str = "date",
    group_col: str = "tower",
    target_col: str = TARGET_COL,
    min_days: int = STUCK_SENSOR_MIN_DAYS,
) -> dict[str, Any]:
    """Sort by date and detect any numeric feature stuck for > min_days."""
    numeric_cols = [
        col for col in train_df.select_dtypes(include="number").columns if col != target_col
    ]
    flagged, max_days_by_col = _find_long_runs(
        train_df, numeric_cols, date_col, min_days, scope="overall"
    )

    if group_col in train_df.columns:
        for group_val, group_df in train_df.groupby(group_col):
            grp_flagged, grp_max = _find_long_runs(
                group_df, numeric_cols, date_col, min_days, scope=f"{group_col}={group_val}"
            )
            flagged.extend(grp_flagged)
            for col, days in grp_max.items():
                max_days_by_col[col] = max(max_days_by_col.get(col, 0), days)

    return {
        "present": len(flagged) > 0,
        "min_days_threshold": min_days,
        "flagged_runs": flagged,
        "max_contiguous_days_by_col": max_days_by_col,
    }


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    threshold: float = 100000,
) -> dict[str, Any]:
    """Detect extreme target values above threshold (10x extra-zero typos)."""
    outliers = train_df.loc[train_df[target_col] > threshold, target_col]
    normal = train_df.loc[train_df[target_col] <= threshold, target_col]
    return {
        "present": len(outliers) > 0,
        "threshold": threshold,
        "count": int(len(outliers)),
        "outlier_min": float(outliers.min()) if not outliers.empty else None,
        "outlier_max": float(outliers.max()) if not outliers.empty else None,
        "normal_max": float(normal.max()) if not normal.empty else None,
    }


def check_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    categorical_cols: tuple[str, ...] = ("supply_source", "tower"),
) -> dict[str, Any]:
    """Compare value_counts() of categorical columns between train and later."""
    details: dict[str, Any] = {}
    any_variants = False

    for col in categorical_cols:
        train_counts = train_df[col].value_counts(dropna=False)
        later_counts = later_df[col].value_counts(dropna=False)
        train_raw = set(train_counts.index.astype(str))
        later_clean = set(later_counts.index.astype(str))
        normalized = set(train_df[col].astype(str).str.strip().str.lower().unique())
        has_variant = (train_raw != later_clean) or (len(train_raw) != len(normalized))
        if has_variant:
            any_variants = True
        details[col] = {
            "has_variants": has_variant,
            "train_value_counts": {str(k): int(v) for k, v in train_counts.items()},
            "later_value_counts": {str(k): int(v) for k, v in later_counts.items()},
            "true_levels": len(later_clean),
        }

    return {
        "present": any_variants,
        "columns": details,
    }


def run_audit(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run all 7 data quality checks and compute train.csv SHA-256."""
    params = load_params(params_path)
    data_cfg = params["data"]
    clean_cfg = params["cleaning"]

    train_path = Path(data_cfg["raw_train_path"])
    later_path = Path(data_cfg["raw_later_path"])
    holdout_path = Path(data_cfg["holdout_path"])

    train_sha256 = compute_sha256(train_path)
    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    return {
        "train_sha256": train_sha256,
        "shapes": {
            "train": train_df.shape,
            "later": later_df.shape,
            "holdout": holdout_df.shape,
        },
        "leaking_column": check_leaking_column(train_df, holdout_df),
        "unit_mixup": check_unit_mixup(
            train_df,
            expected_factor=float(clean_cfg["tower_b_unit_factor"]),
        ),
        "sentinel_value": check_sentinel_value(
            train_df,
            sentinel_value=clean_cfg["sentinel_value"],
        ),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df),
        "target_typos": check_target_typos(
            train_df,
            threshold=float(clean_cfg["target_typo_threshold"]),
        ),
        "spelling_variants": check_spelling_variants(train_df, later_df),
    }


def print_audit_report(results: dict[str, Any]) -> None:
    """Format and print the audit report to stdout."""
    shapes = results["shapes"]
    print("=" * 72)
    print("MP133 DATA AUDIT REPORT")
    print("=" * 72)
    print(f"data/raw/train.csv SHA-256 : {results['train_sha256']}")
    print(
        f"Shapes -> train: {shapes['train']}, later: {shapes['later']}, "
        f"holdout: {shapes['holdout']}"
    )
    print("-" * 72)

    leak = results["leaking_column"]
    print(f"1) leaking_column    : present={leak['present']} | extra_cols={leak['columns']}")
    if leak["max_abs_target_corr"]:
        c = leak["max_abs_target_corr"]
        print(f"   Max |corr| with target: {c['column']} ({c['corr']})")

    unit = results["unit_mixup"]
    print(f"2) unit_mixup        : present={unit['present']}")
    for item in unit["findings"]:
        print(
            f"   Detected column={item['column']}, group_value={item['group_value']}, "
            f"mean_ratio={item['mean_ratio']}, median_ratio={item['median_ratio']}, "
            f"expected_factor={item['expected_factor']}"
        )
    if unit["garden_area_stats"] is not None:
        print("   garden_area_m2 by tower (train.csv):")
        for line in unit["garden_area_stats"].round(2).to_string().splitlines():
            print(f"     {line}")

    sent = results["sentinel_value"]
    print(f"3) sentinel_value    : present={sent['present']}")
    for m in sent["matches"]:
        print(
            f"   column={m['column']}, sentinel={m['sentinel_value']}, "
            f"count={m['sentinel_count']}, negative_values={m['negative_value_counts']}"
        )

    dups = results["duplicate_rows"]
    print(
        f"4) duplicate_rows    : present={dups['present']} | "
        f"count={dups['count']} (total={dups['total_rows']}, unique={dups['unique_rows']})"
    )

    stuck = results["stuck_sensor"]
    print(
        f"5) stuck_sensor      : present={stuck['present']} | "
        f"threshold=>{stuck['min_days_threshold']} days | "
        f"max_contiguous_days={stuck['max_contiguous_days_by_col']}"
    )
    for run in stuck["flagged_runs"]:
        print(f"   Flagged run: {run}")

    typos = results["target_typos"]
    print(
        f"6) target_typos      : present={typos['present']} | "
        f"threshold>{int(typos['threshold'])} | count={typos['count']} | "
        f"normal_max={typos['normal_max']}, outlier_range=[{typos['outlier_min']}, {typos['outlier_max']}]"
    )

    spell = results["spelling_variants"]
    print(f"7) spelling_variants : present={spell['present']}")
    for col, info in spell["columns"].items():
        print(
            f"   {col}: has_variants={info['has_variants']}, "
            f"true_levels={info['true_levels']}"
        )
        print(f"     train value_counts: {info['train_value_counts']}")
        print(f"     later value_counts: {info['later_value_counts']}")

    print("=" * 72)


def main() -> None:
    results = run_audit()
    print_audit_report(results)


if __name__ == "__main__":
    main()
