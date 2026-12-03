import json
from pathlib import Path

import pytest

LEGIT = {"time": 3600, "amount": 25.0, "v": [0.0] * 28}
FRAUDY = {"time": 7200, "amount": 1500.0, "v": [3.0] * 4 + [0.0] * 24}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_score_returns_valid_response(client):
    r = client.post("/v1/score", json=LEGIT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"approve", "review", "decline"}
    assert len(body["reasons"]) == 3
    assert body["model_version"].startswith("xgb-")


def test_fraud_like_scores_higher_than_legit(client):
    p_legit = client.post("/v1/score", json=LEGIT).json()["fraud_probability"]
    p_fraud = client.post("/v1/score", json=FRAUDY).json()["fraud_probability"]
    assert p_fraud > p_legit


@pytest.mark.parametrize("bad", [
    {"time": 1, "amount": -5, "v": [0.0] * 28},   # negative amount
    {"time": 1, "amount": 5, "v": [0.0] * 27},    # wrong feature count
    {"time": 1, "v": [0.0] * 28},                 # missing amount
])
def test_bad_input_returns_422(client, bad):
    assert client.post("/v1/score", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/v1/score/batch", json={"transactions": [LEGIT, FRAUDY]})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


def test_model_info(client):
    assert "test_metrics" in client.get("/v1/model").json()




PR_AUC_FLOOR = 0.50  # adjust


@pytest.mark.skipif(not Path("models/metadata.json").exists(), reason="no trained model committed yet")
def test_committed_model_meets_quality_floor():
    meta = json.loads(Path("models/metadata.json").read_text())
    assert meta["test_metrics"]["pr_auc"] >= PR_AUC_FLOOR
