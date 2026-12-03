

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

from src.features import FEATURES, build_features
from src.policy import PolicyConfig, decide

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fraud-api")

MAX_BATCH = 1000
STATE: dict = {}



@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    model = XGBClassifier()
    model.load_model(model_dir / "model.json")
    STATE["model"] = model
    STATE["calibrator"] = joblib.load(model_dir / "calibrator.joblib")
    STATE["metadata"] = json.loads((model_dir / "metadata.json").read_text())
    STATE["explainer"] = shap.TreeExplainer(model)
    STATE["policy"] = PolicyConfig.from_env()
    log.info(json.dumps({"event": "model_loaded", "version": STATE["metadata"]["model_version"]}))
    yield
    STATE.clear()


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)




class Transaction(BaseModel):
    time: float = Field(ge=0, description="Seconds since the first transaction in the dataset")
    amount: float = Field(ge=0, description="Transaction amount in euros")
    v: list[float] = Field(min_length=28, max_length=28, description="Anonymized features V1..V28")


class Reason(BaseModel):
    feature: str
    impact: float  # SHAP contribution in log-odds; positive pushes toward fraud


class ScoreResponse(BaseModel):
    request_id: str
    fraud_probability: float
    decision: str
    expected_loss_if_approved_eur: float
    reasons: list[Reason]
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1)


class BatchResponse(BaseModel):
    results: list[ScoreResponse]




def _to_frame(txs: list[Transaction]) -> pd.DataFrame:
    raw = pd.DataFrame([t.v for t in txs], columns=[f"V{i}" for i in range(1, 29)])
    raw["Time"] = [t.time for t in txs]
    raw["Amount"] = [t.amount for t in txs]
    return build_features(raw)


def _score(txs: list[Transaction]) -> list[ScoreResponse]:
    start = time.perf_counter()
    X = _to_frame(txs)
    raw = STATE["model"].predict_proba(X)[:, 1]
    probs = STATE["calibrator"].predict(raw)
    shap_vals = np.asarray(STATE["explainer"].shap_values(X))
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(txs)

    version = STATE["metadata"]["model_version"]
    out = []
    for i, tx in enumerate(txs):
        p = float(probs[i])
        decision = decide(p, tx.amount, STATE["policy"])
        top = np.argsort(-np.abs(shap_vals[i]))[:3]
        resp = ScoreResponse(
            request_id=uuid.uuid4().hex,
            fraud_probability=round(p, 6),
            decision=decision,
            expected_loss_if_approved_eur=round(p * tx.amount, 2),
            reasons=[Reason(feature=FEATURES[j], impact=round(float(shap_vals[i][j]), 4)) for j in top],
            model_version=version,
            latency_ms=round(elapsed_ms, 2),
        )
        # Log decisions for monitoring; never log raw card data.
        log.info(json.dumps({"event": "score", "request_id": resp.request_id, "p": resp.fraud_probability,
                             "decision": decision, "latency_ms": resp.latency_ms}))
        out.append(resp)
    return out




@app.get("/health")
def health():
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok"}


@app.get("/v1/model")
def model_info():
    m = STATE["metadata"]
    return {"model_version": m["model_version"], "features": m["features"], "split": m["split"],
            "test_metrics": m["test_metrics"], "policy": STATE["policy"].to_dict()}


@app.post("/v1/score", response_model=ScoreResponse)
def score(tx: Transaction):
    return _score([tx])[0]


@app.post("/v1/score/batch", response_model=BatchResponse)
def score_batch(req: BatchRequest):
    if len(req.transactions) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"max {MAX_BATCH} transactions per batch")
    return BatchResponse(results=_score(req.transactions))
