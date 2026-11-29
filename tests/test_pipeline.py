"""Offline pytest suite for MP133 data cleaning and FastAPI prediction service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.main import app
from src.mp133.clean import clean_dataframe


def _build_fallback_model() -> Pipeline:
    """Train a tiny synthetic pipeline if models/model.joblib is absent."""
    df = pd.DataFrame(
        [
            {
                "flats_occupied": 100,
                "temp_c": 25.0,
                "garden_area_m2": 400.0,
                "tank_level_morning_pct": 50.0,
                "leak_complaints": 2.0,
                "supply_hours": 5.0,
                "supply_source": "municipal",
                "tower": "Tower A",
            },
            {
                "flats_occupied": 200,
                "temp_c": 35.0,
                "garden_area_m2": 800.0,
                "tank_level_morning_pct": 70.0,
                "leak_complaints": 5.0,
                "supply_hours": 8.0,
                "supply_source": "borewell",
                "tower": "Tower B",
            },
            {
                "flats_occupied": 150,
                "temp_c": 30.0,
                "garden_area_m2": 600.0,
                "tank_level_morning_pct": 60.0,
                "leak_complaints": 3.0,
                "supply_hours": 6.0,
                "supply_source": "tanker",
                "tower": "Tower C",
            },
        ]
    )
    y = np.array([20000.0, 35000.0, 27000.0])
    num_cols = [
        "flats_occupied",
        "temp_c",
        "garden_area_m2",
        "tank_level_morning_pct",
        "leak_complaints",
        "supply_hours",
    ]
    cat_cols = ["supply_source", "tower"]
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    pipe = Pipeline([("preprocessor", pre), ("regressor", Ridge(alpha=1.0))])
    pipe.fit(df, y)
    return pipe


@pytest.fixture(autouse=True)
def ensure_app_model():
    """Ensure app.state.model is available without needing external raw CSVs."""
    prev_model = getattr(app.state, "model", None)
    if prev_model is None and not Path("models/model.joblib").exists():
        app.state.model = _build_fallback_model()
    yield
    if prev_model is None and not Path("models/model.joblib").exists():
        app.state.model = None


def test_clean_dataframe():
    """Verify deduplication, Tower B unit fix, sentinel replacement, and target typo scaling."""
    raw = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-01-01",
                "flats_occupied": 120,
                "temp_c": 28.0,
                "garden_area_m2": 1076.4,
                "tank_level_morning_pct": 55,
                "leak_complaints": 2,
                "supply_hours": 6.0,
                "supply_source": "municipal",
                "tower": "Tower B",
                "litres_per_day": 25000,
            },
            {
                "record_id": "R1",
                "date": "2026-01-01",
                "flats_occupied": 120,
                "temp_c": 28.0,
                "garden_area_m2": 1076.4,
                "tank_level_morning_pct": 55,
                "leak_complaints": 2,
                "supply_hours": 6.0,
                "supply_source": "municipal",
                "tower": "Tower B",
                "litres_per_day": 25000,
            },
            {
                "record_id": "R2",
                "date": "2026-01-02",
                "flats_occupied": 180,
                "temp_c": 31.0,
                "garden_area_m2": 500.0,
                "tank_level_morning_pct": 65,
                "leak_complaints": -999,
                "supply_hours": 5.5,
                "supply_source": "tanker",
                "tower": "Tower A",
                "litres_per_day": 250000,
            },
        ]
    )

    cleaned = clean_dataframe(raw, is_train=True)

    assert len(cleaned) == 2
    assert cleaned.duplicated().sum() == 0
    assert np.isclose(cleaned.iloc[0]["garden_area_m2"], 100.0)
    assert pd.isna(cleaned.iloc[1]["leak_complaints"])
    assert np.isclose(cleaned.iloc[1]["litres_per_day"], 25000.0)


def test_health_endpoint():
    """GET /health returns HTTP 200 and {'status': 'ok'}."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid(capsys):
    """POST /predict returns a positive float prediction and logs one JSON line to stdout."""
    client = TestClient(app)
    payload = {
        "flats_occupied": 150,
        "temp_c": 32.5,
        "garden_area_m2": 500.0,
        "tank_level_morning_pct": 60.0,
        "leak_complaints": 2,
        "supply_hours": 6.0,
        "supply_source": "municipal",
        "tower": "Tower A",
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], float)
    assert body["prediction"] > 0

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    log_entry = json.loads(captured[0])
    assert log_entry["event"] == "prediction"
    assert log_entry["level"] == "INFO"
    assert isinstance(log_entry["prediction"], float)
    assert isinstance(log_entry["latency_ms"], float)
    assert "timestamp" in log_entry
    assert "record_id" not in log_entry


def test_predict_validation_rules():
    """POST /predict rejects flats_occupied > 500 and garden_area_m2 < 0 with HTTP 422."""
    client = TestClient(app)
    base_payload = {
        "flats_occupied": 150,
        "temp_c": 32.5,
        "garden_area_m2": 500.0,
        "tank_level_morning_pct": 60.0,
        "leak_complaints": 2,
        "supply_hours": 6.0,
        "supply_source": "municipal",
        "tower": "Tower A",
    }

    bad_flats = {**base_payload, "flats_occupied": 501}
    resp_flats = client.post("/predict", json=bad_flats)
    assert resp_flats.status_code == 422

    bad_garden = {**base_payload, "garden_area_m2": -5.0}
    resp_garden = client.post("/predict", json=bad_garden)
    assert resp_garden.status_code == 422
