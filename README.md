# Fraud Scoring API

![CI](https://github.com/TahaH-max/fraud-api/actions/workflows/ci.yml/badge.svg)

A credit card fraud-scoring service. Each transaction gets a calibrated fraud probability, an **approve / review / decline** decision chosen by minimizing expected dollar loss, and the top reasons behind it.

## Results

Test set: the last 15% of transactions by time (42,722 transactions, 52 frauds). Confidence intervals are 95% bootstrap intervals.

| Model | PR-AUC (95% CI) | Recall @ 0.1% FPR | Brier score |
| --- | --- | --- | --- |
| Logistic regression (baseline) | 0.69 (0.55–0.84) | 0.75 | 0.0390 |
| XGBoost, raw scores | **0.76 (0.63–0.88)** | 0.75 | 0.0054 |
| XGBoost, isotonic-calibrated | 0.67 (0.53–0.81) | 0.75 | **0.00047** |

Calibration improves the probabilities (Brier score down 91%) but lowers PR-AUC, because isotonic regression maps many scores to identical values and ties reduce ranking resolution. Ranking quality is best read from the raw model; decisions use the calibrated probabilities.

| Policy (review €5, false decline €10) | Total cost | Fraud caught | Fraud € caught | Good customers flagged |
| --- | --- | --- | --- | --- |
| Approve everything | €6,169 | 0 / 52 | €0 | 0 |
| Fixed 0.5 threshold | €2,681 | 37 / 52 | €3,548 | 6 |
| **Cost-based policy** | **€2,643** | **38 / 52** | **€3,796** | 49 (0.11%) |

Both model-based policies cut losses about 57% versus approving everything. The cost policy catches more fraud by value but flags more good customers, and with only 52 test frauds its edge over a fixed threshold is within noise. See `models/metadata.json` for the sensitivity of this result to review cost (€2 / €5 / €20).

Serving: about 6 ms per scored transaction including SHAP reason codes (local, single request). Load-test and AWS numbers: coming soon.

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

- **Real features:** merchant category, transactions per card per hour, distance from usual location, device, time since last purchase. These usually matter more than model choice.
- **Streaming:** score transactions from an event stream (e.g. Kafka) with a feature store serving up-to-date velocity features.
- **Safe rollout:** run a new model in shadow mode next to the current one, compare decisions, then shift traffic gradually.
- **Monitoring:** PSI drift on inputs (see `src/drift.py`), flag-rate alerts, and scheduled retraining as fraud patterns change.
- **Card testing:** tiny charges cost almost nothing but signal a stolen card. The decline threshold catches high-confidence cases today; production would also price in the card's future exposure.
- **Hosting:** App Runner for simplicity; ECS on Fargate for more control at scale; Lambda only if traffic is spiky and cold starts are acceptable.

## Limitations

- Features V1–V28 are anonymized PCA outputs, so real feature engineering (merchant, velocity, location) isn't possible.
- Only two days of data: the time split is short, and drift results are illustrative.
- Cost assumptions (review €5, false decline €10) are stated, not measured; see the sensitivity table.

Data: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group, Université Libre de Bruxelles.
