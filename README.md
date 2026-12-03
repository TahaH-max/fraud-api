# Fraud Scoring API

A deployed credit card fraud-scoring service. Each transaction gets a calibrated fraud probability, an **approve / review / decline** decision chosen by minimizing expected dollar loss, and the top reasons behind it.

> Fill in every `TODO` with your own numbers after training and load testing.

## Results (test set: last 15% of transactions by time)

| Model | PR-AUC (95% CI) | Recall @ 0.1% FPR | Brier |
| --- | --- | --- | --- |
| Logistic regression (baseline) | TODO | TODO | TODO |
| XGBoost, calibrated | TODO | TODO | TODO |

| Policy | Total cost (€) | Fraud caught | Good customers flagged |
| --- | --- | --- | --- |
| Approve everything | TODO | 0 | 0 |
| Fixed 0.5 threshold | TODO | TODO | TODO |
| **Cost-based policy** | **TODO** | TODO | TODO |

Sensitivity to review cost (€2 / €5 / €20): TODO

Serving: TODO requests/sec, p95 TODO ms at TODO concurrent users (Locust, AWS App Runner).

## How it works

1. **Time-based split.** Train on the first 70% of transactions, tune and calibrate on the next 15%, test once on the last 15%. A random split would leak future information.
2. **Model.** XGBoost with class weights (`scale_pos_weight`) for the 0.17% fraud rate, early stopping on validation PR-AUC, then isotonic calibration so scores are real probabilities.
3. **Cost policy.** Review when `p × amount > (1 − p) × review_cost`; decline when `p ≥ 0.9`. The same probability means different actions for a €3 coffee and a €2,000 purchase.
4. **API.** FastAPI with Pydantic validation, SHAP reason codes, model versioning, and decision logging (no raw card data).
5. **Production.** Docker, GitHub Actions (lint, tests, build), AWS ECR + App Runner, Locust load test, PSI drift check.

## API

```bash
curl -X POST http://localhost:8080/v1/score \
  -H "Content-Type: application/json" \
  -d '{"time": 3600, "amount": 249.99, "v": [0.1, -1.2, ... 28 values ...]}'
```

Endpoints: `POST /v1/score`, `POST /v1/score/batch`, `GET /v1/model`, `GET /health`. Interactive docs at `/docs`.

## Run it

```bash
pip install -r requirements-dev.txt
# Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) into data/
python -m src.train --data data/creditcard.csv --out models
uvicorn src.app:app --port 8080
pytest -q
docker build -t fraud-api . && docker run -p 8080:8080 fraud-api
```

## At production scale

TODO: streaming ingestion (e.g. Kafka), a feature store for velocity features, shadow deployment before rollout, drift monitoring and scheduled retraining, and when you'd pick ECS or Lambda over App Runner.

## Limitations

- Features V1–V28 are anonymized PCA outputs, so real feature engineering (merchant, velocity, location) isn't possible.
- Only two days of data: the time split is short, and drift results are illustrative.
- Cost assumptions (review €5, false decline €10) are stated, not measured; see the sensitivity table.

Data: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group, Université Libre de Bruxelles.
