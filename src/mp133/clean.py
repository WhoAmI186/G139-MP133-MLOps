"""Data cleaning utilities for MP133 Housing Society Water Demand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_DEFAULT_CLEANING = {
    "tower_b_unit_factor": 10.764,
    "sentinel_value": -999,
    "target_typo_threshold": 100000,
    "target_typo_factor": 10.0,
}


def _load_cleaning_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load cleaning parameters from params.yaml, falling back to defaults."""
    path = Path(params_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        return {**_DEFAULT_CLEANING, **loaded.get("cleaning", {})}
    return dict(_DEFAULT_CLEANING)


def clean_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Clean a water demand DataFrame without modifying any files on disk.

    Args:
        df: Input DataFrame with raw feature (and optional target) columns.
        is_train: Whether the DataFrame comes from training data (drops exact
            duplicate rows and scales down 10x target typos).

    Returns:
        A cleaned copy of the input DataFrame.
    """
    cfg = _load_cleaning_params()
    unit_factor = float(cfg["tower_b_unit_factor"])
    sentinel_value = cfg["sentinel_value"]
    typo_threshold = float(cfg["target_typo_threshold"])
    typo_factor = float(cfg["target_typo_factor"])

    cleaned = df.drop_duplicates().copy() if is_train else df.copy()

    if "tower" in cleaned.columns and "garden_area_m2" in cleaned.columns:
        cleaned["garden_area_m2"] = cleaned["garden_area_m2"].astype(float)
        tower_b_mask = cleaned["tower"] == "Tower B"
        cleaned.loc[tower_b_mask, "garden_area_m2"] = (
            cleaned.loc[tower_b_mask, "garden_area_m2"] / unit_factor
        )

    if "leak_complaints" in cleaned.columns:
        cleaned["leak_complaints"] = (
            cleaned["leak_complaints"]
            .astype(float)
            .mask(cleaned["leak_complaints"] == sentinel_value, np.nan)
        )

    if is_train and "litres_per_day" in cleaned.columns:
        cleaned["litres_per_day"] = cleaned["litres_per_day"].astype(float)
        typo_mask = cleaned["litres_per_day"] > typo_threshold
        cleaned.loc[typo_mask, "litres_per_day"] = (
            cleaned.loc[typo_mask, "litres_per_day"] / typo_factor
        )

    return cleaned
