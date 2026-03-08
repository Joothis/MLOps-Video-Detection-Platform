# MLOps Video Detection Platform

> A **zero-cost, production-grade MLOps platform** demonstrating the full ML lifecycle: data versioning → training → CI/CD → deployment → monitoring → drift detection → automated retraining.

---

## Architecture

```
                           ┌─────────────────────────┐
                           │        GitHub Repo       │
                           │  Code + DVC metadata     │
                           └────────────┬────────────┘
                                        │
                               GitHub Actions CI/CD
                                        │
                ┌───────────────────────┼───────────────────────┐
                │                       │                       │
                ▼                       ▼                       ▼
         Code Quality              Model Training          Docker Build
        (pytest / lint)        (PyTorch + MLflow)           (Docker)
                │                       │                       │
                └───────────────┬───────┴───────────────┬───────┘
                                ▼                       ▼
                       Experiment Tracking        Model Registry
                              (MLflow)               (MLflow)
                                │
                                ▼
                         Inference Service
                        (FastAPI REST API)
                                │
                                ▼
                          Docker Container
                                │
                                ▼
                       Local / Cloud Deployment
                                │
                                ▼
                     Monitoring & Metrics System
                 (Prometheus + Grafana dashboards)
                                │
                                ▼
                         Data Drift Detection
                         (Evidently AI)
                                │
                                ▼
                       Automated Retraining
                        (Prefect pipeline)
```

---

## Tech Stack (All Free / Open Source)

| Component              | Tool                     |
|------------------------|--------------------------|
| ML Framework           | PyTorch                  |
| Experiment Tracking    | MLflow                   |
| Data Versioning        | DVC                      |
| API Framework          | FastAPI                  |
| Containerization       | Docker + Docker Compose  |
| CI/CD                  | GitHub Actions           |
| Monitoring             | Prometheus + Grafana     |
| Drift Detection        | Evidently AI             |
| Orchestration          | Prefect                  |
| Testing                | pytest + flake8 + black  |

---

## Project Structure

```
├── .github/workflows/
│   └── ml_pipeline.yml          # CI/CD: lint → test → train → docker
├── api/
│   └── main.py                  # FastAPI inference service + Prometheus metrics
├── data/
│   ├── raw/                     # Raw data (DVC-tracked)
│   └── processed/               # Processed features (numpy arrays)
├── docker/
│   ├── Dockerfile               # Production container
│   └── docker-compose.yml       # Full stack: API + MLflow + Prometheus + Grafana
├── monitoring/
│   ├── prometheus.yml            # Scrape config for ML API
│   └── grafana_dashboard.json   # Pre-built dashboard (latency, errors, throughput)
├── notebooks/                   # Exploration notebooks
├── pipelines/
│   ├── training_pipeline.py     # End-to-end: ingest → validate → train → evaluate
│   └── retraining_pipeline.py   # Drift detection → conditional retraining
├── src/
│   ├── data/
│   │   ├── ingest.py            # Data loading + synthetic data generation
│   │   └── validate.py          # Schema, missing values, outlier checks
│   ├── features/
│   │   └── feature_engineering.py  # Scaling, splitting, interaction features
│   ├── inference/
│   │   └── predict.py           # Model loading + prediction server
│   └── models/
│       ├── train.py             # PyTorch training with MLflow logging
│       └── evaluate.py          # Metrics, quality gates, model comparison
├── tests/
│   └── test_training.py         # Unit + integration tests
├── .dvc/config                  # DVC remote configuration
├── .gitignore
├── pyproject.toml               # pytest, black, flake8 config
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-username/mlops-video-detection-platform.git
cd mlops-video-detection-platform

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Initialize DVC

```bash
dvc init
dvc add data/raw
git add data/raw.dvc .gitignore
git commit -m "Track dataset with DVC"
```

### 3. Run Training Pipeline

```bash
python -m pipelines.training_pipeline
```

This executes the full pipeline:
1. **Data ingestion** — generates synthetic data (or loads from file)
2. **Data validation** — checks schema, missing values, outliers
3. **Feature engineering** — scaling, train/test split
4. **Model training** — PyTorch neural net with MLflow tracking
5. **Evaluation** — MSE, RMSE, MAE, R² metrics
6. **Quality gate** — blocks bad models from deployment

### 4. View Experiments in MLflow

```bash
mlflow ui
```

Open [http://localhost:5000](http://localhost:5000) to browse runs, compare metrics, and inspect artifacts.

### 5. Start Inference API

```bash
uvicorn api.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for interactive API docs.

**Predict:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, -0.5, 1.2, 0.0, 0.8, -1.1, 0.3, 0.6, -0.2, 0.9]}'
```

**Batch predict:**

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"instances": [[0.1, -0.5, 1.2, 0.0, 0.8, -1.1, 0.3, 0.6, -0.2, 0.9], [0.5, 0.3, -0.7, 1.1, 0.2, 0.4, -0.9, 0.1, 0.8, -0.3]]}'
```

### 6. Run Full Stack with Docker Compose

```bash
docker-compose -f docker/docker-compose.yml up --build
```

Services:
- **ML API**: http://localhost:8000
- **MLflow**: http://localhost:5000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin / mlops2024)

### 7. Run Tests

```bash
pytest
```

### 8. Run Drift Detection & Retraining

```bash
python -m pipelines.retraining_pipeline
```

---

## CI/CD Pipeline (GitHub Actions)

Every push to `main` triggers:

```
Code Quality (lint + format check)
        │
        ▼
   Run Tests (pytest + coverage)
        │
        ▼
   Train Model (full pipeline)
        │
        ▼
   Build Docker Image
        │
        ▼
   Smoke Test Container
```

---

## Monitoring

The API exposes a `/metrics` endpoint with Prometheus counters and histograms:

- `prediction_requests_total` — total predictions served
- `prediction_errors_total` — failed predictions
- `prediction_latency_seconds` — request latency distribution

The Grafana dashboard visualizes:
- Request rate
- p50 / p95 / p99 latency
- Error rate over time

---

## ML Lifecycle Covered

| Phase                  | Implementation                              |
|------------------------|---------------------------------------------|
| Data Versioning        | DVC tracks raw datasets                     |
| Data Validation        | Schema, missing values, outlier detection   |
| Feature Engineering    | StandardScaler, train/test split, interactions |
| Experiment Tracking    | MLflow logs params, metrics, and model artifacts |
| Model Training         | PyTorch neural net with early stopping      |
| Model Evaluation       | MSE, RMSE, MAE, R² + quality gate          |
| CI/CD                  | GitHub Actions: lint → test → train → docker |
| API Serving            | FastAPI with Pydantic validation             |
| Containerization       | Docker + Docker Compose (multi-service)      |
| Monitoring             | Prometheus metrics + Grafana dashboards      |
| Drift Detection        | Evidently AI with fallback statistical test  |
| Automated Retraining   | Scheduled pipeline triggered by drift        |

---

## License

MIT
