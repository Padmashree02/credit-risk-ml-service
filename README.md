# Real-Time Credit Risk Inference & Drift Monitoring Service

![ML System CI Pipeline](https://github.com/Padmashree02/credit-risk-ml-service/actions/workflows/ci.yml/badge.svg)

A production-grade Machine Learning inference microservice built with **FastAPI**, **Pydantic v2**, **Scikit-learn**, **Docker**, **GitHub Actions**, and **Render**. Engineered around **ML System Ownership** principles: strict data contracts, automated offline quality gates, reproducible non-root containers, CI/CD verification, and runtime feature-drift telemetry.

## Live Cloud Deployment
- **Interactive Swagger API Docs:** https://credit-risk-ml-service.onrender.com/docs
- **Health Readiness Endpoint:** https://credit-risk-ml-service.onrender.com/health
- **Live Telemetry & Drift Metrics:** https://credit-risk-ml-service.onrender.com/metrics

*(Note: Hosted on Render's free tier; initial requests after 15 minutes of inactivity may take ~50 seconds for container cold start.)*

## System Architecture

```text
[Client JSON Request]
         │
         ▼
[FastAPI (/predict)] ──► [Pydantic v2 Schema & NaN/Range Guardrails]
         │                                  │ (HTTP 422 Fail-Fast)
         ▼                                  ▼
[Canonical Feature Ordering]        [Validation Error Response]
         │
         ▼
[Random Forest Model (Lifespan Loaded)]
         │
         ├──► [Structured JSON Telemetry & Latency Logging]
         └──► [Rolling Feature Drift Monitor (/metrics)]
```

## Model Evaluation & Quality Gates (`eval_report.json`)
Before promoting `credit_model.joblib`, `evaluate.py` enforces automated metric and latency thresholds:
- **ROC-AUC:** `0.9903` (Threshold: `>= 0.80`)
- **F1-Score:** `0.9697` (Threshold: `>= 0.75`)
- **Precision / Recall:** `0.9730` / `0.9664`
- **Avg Offline Inference Latency:** `0.0509 ms` per sample (Threshold: `<= 20.0 ms`)
- **Quality Gate Status:** `PASSED`

## Key Engineering Features
- **Data Contracts & Fail-Fast Guardrails (`schemas.py`):** Locks canonical feature ordering (`FEATURE_COLUMNS`) to eliminate training-serving skew and rejects `NaN`, `Infinity`, and out-of-range inputs before inference.
- **Automated Quality Gates (`evaluate.py`, `train.py`):** Evaluates trained models against F1, ROC-AUC, and latency SLAs, saving machine-readable `eval_report.json` artifacts and halting deployment if quality degrades.
- **Containerized Serving (`app.py`, `Dockerfile`):** Loads `credit_model.joblib` once at startup via FastAPI `lifespan`, exposes `/health` and `/metrics` endpoints, binds dynamically to `$PORT`, and runs under a non-root user (`appuser`).
- **Automated CI/CD (`.github/workflows/ci.yml`):** Runs 11 unit, boundary, quality-gate, and FastAPI `TestClient` integration tests (`pytest`) plus Docker build verification on every commit.
- **Observability & Drift Alerting (`monitoring.py`):** Emits structured JSON inference logs with `request_id` correlation and tracks rolling feature shifts against training baselines.

## Quickstart (Local)
```bash
pip install -r requirements.txt
python train.py
pytest -v
uvicorn app:app --reload
```

## Example Inference Request
```bash
curl -X POST https://credit-risk-ml-service.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"request_id":"demo-001","age":34,"income":92000,"credit_score":715,"loan_amount":18000}'
```
