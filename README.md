# MP133 — Housing Society Water Demand (Patna)

- **Group ID:** `G139`
- **Problem ID:** `MP133`

## Team Members & Enrolment Numbers

- `S24CSEU0553` — Somya
- `S24CSEU2420` — ManasSharma
- `S24CSEU1626` — AdityaSinghal
- `S24CSEU1647` — KSHITIJSRIVASTAVA

## Project Overview

End-to-end MLOps pipeline for predicting daily water demand (`litres_per_day`) for a Patna housing society, evaluated using Mean Absolute Error (MAE).

## Project Structure

```text
.
├── .dvc/                     # DVC metadata & config
├── .gitignore                # Git ignore rules
├── README.md                 # Project documentation
├── params.yaml               # Central configuration for data, cleaning, model, and artifacts
├── requirements.txt          # Pinned Python dependencies
├── data/
│   └── raw/
│       ├── train.csv.dvc     # DVC pointer for raw training data (Jan-Jun 2026)
│       ├── later.csv.dvc     # DVC pointer for later production batch (Jul-Aug 2026)
│       └── holdout_features.csv  # Unlabelled September 2026 holdout features
├── src/
│   └── mp133/
│       ├── __init__.py
│       ├── data_audit.py     # Programmatic audit of 7 data quality checks + SHA-256 verification
│       └── clean.py          # Data cleaning utilities (clean_dataframe)
├── tests/                    # Automated pytest suite (Stage 2+)
├── app/                      # FastAPI prediction service (Stage 3)
├── k8s/                      # Kubernetes Deployment & Service manifests (Stage 3)
├── reports/                  # Audit and monitoring findings (findings.yaml)
└── predictions/              # Final holdout predictions (Stage 4)
```

## Pipeline Stages

1. **Stage 1 — Data Versioning, Audit & Cleaning:**
   Track raw datasets (`train.csv`, `later.csv`) with DVC while preserving original SHA-256 hashes, run `src.mp133.data_audit` across all 7 data quality checks, and implement reusable cleaning logic in `src.mp133.clean`.
2. **Stage 2 — Training, Experiment Tracking & Tests:**
   Train regression models on cleaned `train.csv`, track parameters/metrics/data SHA-256 in MLflow (`sqlite:///mlflow.db`), register models, set `@champion`, and validate with `pytest`.
3. **Stage 3 — Prediction Service, Containerization, CI & Kubernetes:**
   Serve predictions via FastAPI (`POST /predict`, `GET /health`) with Pydantic validation and structured JSON logging, package with Docker, verify CI with GitHub Actions, and define Kubernetes manifests.
4. **Stage 4 — Drift Monitoring, Retraining & Holdout Predictions:**
   Compute feature PSI and per-tower MAE on `later.csv`, retrain `v2` on `train.csv` + first 70% of `later.csv`, apply the 10% MAE promotion rule on the last 30%, update `reports/findings.yaml`, and generate `predictions/holdout_predictions.csv`.
