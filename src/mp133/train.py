"""Stage 2 model training, MLflow tracking, and Model Registry pipeline for MP133."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp133.clean import clean_dataframe

NUMERIC_FEATURES = [
    "flats_occupied",
    "temp_c",
    "garden_area_m2",
    "tank_level_morning_pct",
    "leak_complaints",
    "supply_hours",
]
CATEGORICAL_FEATURES = ["supply_source", "tower"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "litres_per_day"


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a candidate v1 model run."""

    run_name: str
    model_type: str
    params: dict[str, Any]
    estimator_factory: Callable[[], BaseEstimator]


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline configuration from params.yaml."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute hex SHA-256 hash of a file from raw bytes."""
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for MP133 numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap preprocessing and regressor in a single scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )


def get_candidate_specs(random_state: int) -> list[ModelSpec]:
    """Return the three Stage 2 candidate model specifications."""
    return [
        ModelSpec(
            run_name="ridge_v1",
            model_type="Ridge",
            params={"alpha": 1.0},
            estimator_factory=lambda: Ridge(alpha=1.0),
        ),
        ModelSpec(
            run_name="rf_v1",
            model_type="RandomForestRegressor",
            params={
                "n_estimators": 150,
                "max_depth": 12,
                "random_state": random_state,
            },
            estimator_factory=lambda: RandomForestRegressor(
                n_estimators=150,
                max_depth=12,
                random_state=random_state,
            ),
        ),
        ModelSpec(
            run_name="gbr_v1",
            model_type="GradientBoostingRegressor",
            params={
                "n_estimators": 150,
                "learning_rate": 0.08,
                "max_depth": 4,
                "random_state": random_state,
            },
            estimator_factory=lambda: GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=4,
                random_state=random_state,
            ),
        ),
    ]


def train_and_register(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Train candidate models, log to MLflow, register v1 champion, and save joblib."""
    params = load_params(params_path)
    raw_train_path = params["data"]["raw_train_path"]
    model_cfg = params["model"]
    artifacts_cfg = params["artifacts"]

    random_state = int(model_cfg["random_state"])
    test_size = float(model_cfg["test_size"])
    experiment_name = model_cfg["experiment_name"]
    registered_model_name = model_cfg["registered_model_name"]
    tracking_uri = artifacts_cfg["mlflow_tracking_uri"]
    champion_model_path = Path(artifacts_cfg["champion_model_path"])

    data_sha256 = compute_file_sha256(raw_train_path)
    raw_df = pd.read_csv(raw_train_path)
    cleaned_df = clean_dataframe(raw_df, is_train=True)

    X = cleaned_df[FEATURE_COLS]
    y = cleaned_df[TARGET_COL]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    candidate_results: list[dict[str, Any]] = []
    for spec in get_candidate_specs(random_state):
        pipeline = build_pipeline(spec.estimator_factory())
        with mlflow.start_run(run_name=spec.run_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", spec.model_type)
            mlflow.log_params(spec.params)

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_val)
            val_mae = float(mean_absolute_error(y_val, y_pred))

            mlflow.log_metric("val_mae", val_mae)
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
            )

            candidate_results.append(
                {
                    "run_name": spec.run_name,
                    "run_id": run.info.run_id,
                    "val_mae": val_mae,
                    "spec": spec,
                }
            )

    best_candidate = min(candidate_results, key=lambda item: item["val_mae"])
    best_spec: ModelSpec = best_candidate["spec"]
    best_val_mae: float = best_candidate["val_mae"]

    final_pipeline = build_pipeline(best_spec.estimator_factory())
    with mlflow.start_run(run_name="v1_champion_candidate") as final_run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", best_spec.model_type)
        mlflow.log_params(best_spec.params)
        mlflow.log_metric("val_mae", best_val_mae)

        final_pipeline.fit(X, y)
        mlflow.sklearn.log_model(
            final_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        best_run_id = final_run.info.run_id

    model_version = mlflow.register_model(
        model_uri=f"runs:/{best_run_id}/model",
        name=registered_model_name,
    )
    champion_version = str(model_version.version)

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=champion_version,
    )

    champion_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, champion_model_path)

    return {
        "experiment_name": experiment_name,
        "data_sha256": data_sha256,
        "candidate_runs": [
            {
                "run_name": r["run_name"],
                "run_id": r["run_id"],
                "val_mae": r["val_mae"],
                "model_type": r["spec"].model_type,
            }
            for r in candidate_results
        ],
        "selected_candidate": best_candidate["run_name"],
        "best_run_name": "v1_champion_candidate",
        "best_run_id": best_run_id,
        "best_val_mae": best_val_mae,
        "registered_model_name": registered_model_name,
        "champion_version": champion_version,
        "champion_model_path": str(champion_model_path),
    }


def main() -> None:
    summary = train_and_register()
    print("=" * 72)
    print("MP133 STAGE 2 TRAINING & REGISTRY SUMMARY")
    print("=" * 72)
    print(f"experiment_name       : {summary['experiment_name']}")
    print(f"data_sha256           : {summary['data_sha256']}")
    print("-" * 72)
    print("Candidate Runs (80/20 split):")
    for run in summary["candidate_runs"]:
        print(
            f"  - {run['run_name']:<10} | {run['model_type']:<25} | "
            f"run_id={run['run_id']} | val_mae={run['val_mae']:.4f}"
        )
    print("-" * 72)
    print(
        f"Selected Winner       : {summary['selected_candidate']} "
        f"(val_mae={summary['best_val_mae']:.4f})"
    )
    print(f"Final v1 Run Name     : {summary['best_run_name']}")
    print(f"best_run_id           : {summary['best_run_id']}")
    print(f"registered_model_name : {summary['registered_model_name']}")
    print(f"champion_version      : {summary['champion_version']}")
    print(f"champion_model_path   : {summary['champion_model_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
