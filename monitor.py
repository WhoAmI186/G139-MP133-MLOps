"""Stage 4 drift monitoring, group MAE analysis, v2 retraining, and holdout prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.mp133.clean import clean_dataframe
from src.mp133.data_audit import run_audit
from src.mp133.train import (
    FEATURE_COLS,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_pipeline,
    compute_file_sha256,
    load_params,
)

GROUP_ID = "G139"
PROBLEM_ID = "MP133"
TOWER_LEVELS = ("Tower A", "Tower B", "Tower C")


def compute_psi(
    expected: pd.Series,
    actual: pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute 10-bin Population Stability Index (PSI) between expected and actual."""
    expected_vals = expected.dropna().to_numpy(dtype=float)
    actual_vals = actual.dropna().to_numpy(dtype=float)

    edges = np.quantile(expected_vals, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)

    if len(edges) < 3:
        low, high = float(np.min(expected_vals)), float(np.max(expected_vals))
        edges = np.linspace(low, high, bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected_vals, bins=edges)
    actual_counts, _ = np.histogram(actual_vals, bins=edges)

    expected_pct = np.clip(expected_counts / expected_counts.sum(), eps, None)
    actual_pct = np.clip(actual_counts / actual_counts.sum(), eps, None)

    psi_val = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return round(psi_val, 6)


def evaluate_group_mae(
    model: Any,
    df: pd.DataFrame,
    group_col: str = "tower",
) -> dict[str, float]:
    """Compute MAE per tower group on df."""
    group_mae: dict[str, float] = {}
    for tower in TOWER_LEVELS:
        subset = df[df[group_col] == tower]
        preds = model.predict(subset[FEATURE_COLS])
        mae = float(mean_absolute_error(subset[TARGET_COL], preds))
        group_mae[tower] = round(mae, 4)
    return group_mae


def build_data_issues_section(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Build the findings.yaml data_issues dictionary from programmatic audit results."""
    audit = run_audit(params_path)

    leak = audit["leaking_column"]
    unit = audit["unit_mixup"]
    unit_item = unit["findings"][0] if unit["present"] and unit["findings"] else None

    sent = audit["sentinel_value"]
    sent_item = sent["matches"][0] if sent["present"] and sent["matches"] else None

    dups = audit["duplicate_rows"]
    stuck = audit["stuck_sensor"]
    stuck_item = stuck["flagged_runs"][0] if stuck["present"] and stuck["flagged_runs"] else None

    typos = audit["target_typos"]
    spell = audit["spelling_variants"]
    spell_col = next(
        (col for col, info in spell["columns"].items() if info["has_variants"]),
        None,
    )

    return {
        "leaking_column": {
            "present": bool(leak["present"]),
            "column": leak["columns"][0] if leak["present"] and leak["columns"] else None,
        },
        "unit_mixup": {
            "present": bool(unit["present"]),
            "column": unit_item["column"] if unit_item else None,
            "group_value": unit_item["group_value"] if unit_item else None,
            "factor": float(unit_item["expected_factor"]) if unit_item else None,
        },
        "sentinel_value": {
            "present": bool(sent["present"]),
            "column": sent_item["column"] if sent_item else None,
            "value": int(sent_item["sentinel_value"]) if sent_item else None,
            "count": int(sent_item["sentinel_count"]) if sent_item else None,
        },
        "duplicate_rows": {
            "present": bool(dups["present"]),
            "count": int(dups["count"]) if dups["present"] else None,
        },
        "stuck_sensor": {
            "present": bool(stuck["present"]),
            "column": stuck_item["column"] if stuck_item else None,
            "start_date": stuck_item["start_date"] if stuck_item else None,
            "end_date": stuck_item["end_date"] if stuck_item else None,
        },
        "target_typos": {
            "present": bool(typos["present"]),
            "count": int(typos["count"]) if typos["present"] else None,
        },
        "spelling_variants": {
            "present": bool(spell["present"]),
            "column": spell_col,
            "true_levels": (
                int(spell["columns"][spell_col]["true_levels"]) if spell_col else None
            ),
        },
    }


def run_monitoring(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Execute Stage 4 drift monitoring, retraining, promotion, findings, and holdout scoring."""
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]
    artifacts_cfg = params["artifacts"]

    raw_train_path = data_cfg["raw_train_path"]
    raw_later_path = data_cfg["raw_later_path"]
    holdout_path = data_cfg["holdout_path"]

    experiment_name = model_cfg["experiment_name"]
    registered_model_name = model_cfg["registered_model_name"]
    later_retrain_split = float(model_cfg["later_retrain_split"])
    promotion_threshold = float(model_cfg["promotion_improvement_threshold"])

    tracking_uri = artifacts_cfg["mlflow_tracking_uri"]
    champion_model_path = Path(artifacts_cfg["champion_model_path"])
    findings_path = Path(artifacts_cfg["findings_path"])
    predictions_path = Path(artifacts_cfg["predictions_path"])

    data_sha256 = compute_file_sha256(raw_train_path)
    train_raw = pd.read_csv(raw_train_path)
    cleaned_train = clean_dataframe(train_raw, is_train=True)
    later_df = pd.read_csv(raw_later_path)
    holdout_df = pd.read_csv(holdout_path)

    # 1. PSI per numeric feature (cleaned train vs later)
    psi_scores = {
        col: compute_psi(cleaned_train[col], later_df[col], bins=10)
        for col in NUMERIC_FEATURES
    }
    most_drifted_feature = max(psi_scores, key=lambda col: psi_scores[col])

    # 2. Load v1 from MLflow registry (fallback to joblib) and compute group MAE on later.csv
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    v1_mv = client.get_model_version(registered_model_name, "1")
    best_run_id = v1_mv.run_id
    try:
        v1_model = mlflow.sklearn.load_model(f"models:/{registered_model_name}/1")
    except Exception:
        v1_model = joblib.load(champion_model_path)

    mae_by_group = evaluate_group_mae(v1_model, later_df)
    worst_served_group = max(mae_by_group, key=lambda tower: mae_by_group[tower])

    # 3. Chronological split of later.csv (70/30) and v2 retraining
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * later_retrain_split)
    later_first_70 = later_sorted.iloc[:split_idx].copy()
    later_last_30 = later_sorted.iloc[split_idx:].copy()

    combined_train = pd.concat(
        [
            cleaned_train[FEATURE_COLS + [TARGET_COL]],
            later_first_70[FEATURE_COLS + [TARGET_COL]],
        ],
        ignore_index=True,
    )

    v2_pipeline = build_pipeline(Ridge(alpha=1.0))
    v2_pipeline.fit(combined_train[FEATURE_COLS], combined_train[TARGET_COL])

    X_check = later_last_30[FEATURE_COLS]
    y_check = later_last_30[TARGET_COL]
    mae_v1_on_check = round(float(mean_absolute_error(y_check, v1_model.predict(X_check))), 4)
    mae_v2_on_check = round(float(mean_absolute_error(y_check, v2_pipeline.predict(X_check))), 4)

    with mlflow.start_run(run_name="ridge_v2_retrain") as v2_run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("alpha", 1.0)
        mlflow.log_param("later_retrain_split", later_retrain_split)
        mlflow.log_metric("check_mae", mae_v2_on_check)
        mlflow.sklearn.log_model(
            v2_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = v2_run.info.run_id

    v2_mv = mlflow.register_model(
        model_uri=f"runs:/{v2_run_id}/model",
        name=registered_model_name,
    )
    v2_version_str = str(v2_mv.version)

    # 4. Promotion rule: promote only if mae_v2 <= (1 - 0.10) * mae_v1
    if mae_v2_on_check <= (1.0 - promotion_threshold) * mae_v1_on_check:
        decision = "promote"
        champion_version = int(v2_version_str)
        client.set_registered_model_alias(registered_model_name, "champion", v2_version_str)
        champion_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_pipeline, champion_model_path)
    else:
        decision = "keep"
        champion_version = 1
        client.set_registered_model_alias(registered_model_name, "champion", "1")
        champion_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v1_model, champion_model_path)

    # 5. Populate and write reports/findings.yaml preserving all template keys
    findings = {
        "group_id": GROUP_ID,
        "problem_id": PROBLEM_ID,
        "data_issues": build_data_issues_section(params_path),
        "tracking": {
            "experiment_name": experiment_name,
            "best_run_id": best_run_id,
            "registered_model_name": registered_model_name,
            "champion_version": champion_version,
        },
        "monitoring": {
            "psi": psi_scores,
            "most_drifted_feature": most_drifted_feature,
            "mae_by_group": mae_by_group,
            "worst_served_group": worst_served_group,
            "mae_v1_on_check": mae_v1_on_check,
            "mae_v2_on_check": mae_v2_on_check,
            "decision": decision,
        },
    }

    findings_path.parent.mkdir(parents=True, exist_ok=True)
    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False, default_flow_style=False)

    # 6. Score holdout_features.csv using @champion from MLflow Registry
    champion_model = mlflow.sklearn.load_model(f"models:/{registered_model_name}@champion")
    holdout_preds = champion_model.predict(holdout_df[FEATURE_COLS])

    predictions_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": holdout_preds.astype(float),
        }
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(predictions_path, index=False)

    return {
        "findings": findings,
        "v2_run_id": v2_run_id,
        "v2_version": v2_version_str,
        "findings_path": str(findings_path),
        "predictions_path": str(predictions_path),
        "holdout_rows": int(len(predictions_df)),
    }


def main() -> None:
    result = run_monitoring()
    findings = result["findings"]
    mon = findings["monitoring"]
    print("=" * 72)
    print("MP133 STAGE 4 MONITORING, RETRAINING & HOLDOUT SCORING")
    print("=" * 72)
    print(f"most_drifted_feature : {mon['most_drifted_feature']}")
    print(f"PSI scores           : {mon['psi']}")
    print(f"MAE by tower (v1)    : {mon['mae_by_group']}")
    print(f"worst_served_group   : {mon['worst_served_group']}")
    print(f"mae_v1_on_check      : {mon['mae_v1_on_check']}")
    print(f"mae_v2_on_check      : {mon['mae_v2_on_check']}")
    print(f"decision             : {mon['decision']}")
    print(f"v2_run_id            : {result['v2_run_id']} (version {result['v2_version']})")
    print(f"champion_version     : {findings['tracking']['champion_version']}")
    print(f"findings_path        : {result['findings_path']}")
    print(
        f"predictions_path     : {result['predictions_path']} ({result['holdout_rows']} rows)"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
