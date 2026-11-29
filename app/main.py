"""FastAPI prediction service for MP133 Housing Society Water Demand."""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

FEATURE_COLUMNS = [
    "flats_occupied",
    "temp_c",
    "garden_area_m2",
    "tank_level_morning_pct",
    "leak_complaints",
    "supply_hours",
    "supply_source",
    "tower",
]
DEFAULT_MODEL_PATH = Path("models/model.joblib")


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON strings."""

    def format(self, record: logging.LogRecord) -> str:
        log_payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", record.getMessage()),
        }
        if hasattr(record, "prediction"):
            log_payload["prediction"] = record.prediction
        if hasattr(record, "latency_ms"):
            log_payload["latency_ms"] = record.latency_ms
        return json.dumps(log_payload)


class _StdoutStreamHandler(logging.StreamHandler):
    """StreamHandler that always targets the current sys.stdout."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def _configure_logger() -> logging.Logger:
    """Configure structured JSON logging exclusively to stdout."""
    api_logger = logging.getLogger("mp133.api")
    api_logger.setLevel(logging.INFO)
    api_logger.propagate = False
    api_logger.handlers.clear()

    handler = _StdoutStreamHandler()
    handler.setFormatter(JsonFormatter())
    api_logger.addHandler(handler)

    logging.getLogger("uvicorn.access").disabled = True
    return api_logger


logger = _configure_logger()


def _resolve_model_path(params_path: str | Path = "params.yaml") -> Path:
    """Resolve champion model path from params.yaml or fallback default."""
    cfg_path = Path(params_path)
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
        configured = params.get("artifacts", {}).get("champion_model_path")
        if configured:
            return Path(configured)
    return DEFAULT_MODEL_PATH


def _load_champion_model() -> Any | None:
    """Load the serialized champion model if available on disk."""
    model_path = _resolve_model_path()
    if model_path.exists():
        return joblib.load(model_path)
    return None


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the champion model on startup unless already mocked/set."""
    if getattr(application.state, "model", None) is None:
        application.state.model = _load_champion_model()
    yield


app = FastAPI(
    title="MP133 Housing Society Water Demand API",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    """Validated request schema for daily water demand prediction."""

    flats_occupied: int = Field(..., le=500)
    temp_c: float
    garden_area_m2: float = Field(..., ge=0.0)
    tank_level_morning_pct: float
    leak_complaints: float
    supply_hours: float
    supply_source: Literal["municipal", "borewell", "tanker"]
    tower: Literal["Tower A", "Tower B", "Tower C"]


class PredictionResponse(BaseModel):
    """Response payload for POST /predict."""

    prediction: float


def _get_model() -> Any:
    """Return the active model, lazily loading from disk if not yet attached."""
    model = getattr(app.state, "model", None)
    if model is None:
        model = _load_champion_model()
        app.state.model = model
    if model is None:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    return model


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness probe endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict daily litres_per_day and emit a single JSON log line to stdout."""
    start = time.perf_counter()
    model = _get_model()

    row = pd.DataFrame([payload.model_dump()], columns=FEATURE_COLUMNS)
    prediction = float(model.predict(row)[0])
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    logger.info(
        "prediction",
        extra={
            "event": "prediction",
            "prediction": prediction,
            "latency_ms": latency_ms,
        },
    )
    return PredictionResponse(prediction=prediction)
