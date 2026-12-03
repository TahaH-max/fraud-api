

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import FEATURES, build_features
from src.policy import PolicyConfig, decide_many, total_cost

SEED = 42




def time_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """Chronological split: train on the past, validate and test on the future."""
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]




def recall_at_fpr(y, p, max_fpr=0.001) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def bootstrap_ci(y, p, metric, n=500, seed=SEED):
    """95% bootstrap confidence interval. Matters with <100 test frauds."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def model_metrics(y, p) -> dict:
    lo, hi = bootstrap_ci(y, p, average_precision_score)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "pr_auc_ci95": [lo, hi],
        "recall_at_0.1pct_fpr": recall_at_fpr(y, p),
        "brier": float(brier_score_loss(y, p)),
    }




def train(df: pd.DataFrame, out_dir: Path, cfg: PolicyConfig | None = None, n_estimators=2000) -> dict:
    cfg = cfg or PolicyConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = time_split(df)
    Xtr, Xva, Xte = build_features(tr), build_features(va), build_features(te)
    ytr, yva, yte = tr["Class"].values, va["Class"].values, te["Class"].values

    rows = []

    # logistic regression with balanced class weights.
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    lr.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    rows.append({"model": "logistic_regression", **_flat(model_metrics(yte, p_lr))})

    #  XGBoost with class weights and early stopping on validation PR-AUC.
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        early_stopping_rounds=100,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    raw_va = xgb.predict_proba(Xva)[:, 1]
    raw_te = xgb.predict_proba(Xte)[:, 1]
    rows.append({"model": "xgboost_raw", **_flat(model_metrics(yte, raw_te))})

    # Calibrate on validation so scores are real probabilities.
    cal = IsotonicRegression(out_of_bounds="clip").fit(raw_va, yva)
    p_te = cal.predict(raw_te)
    xgb_metrics = model_metrics(yte, p_te)
    rows.append({"model": "xgboost_calibrated", **_flat(xgb_metrics)})

    # Policies compared in euros on the untouched test slice.
    amt = te["Amount"].values
    policies = {
        "approve_all": np.full(len(yte), "approve", dtype=object),
        "fixed_0.5": np.where(p_te >= 0.5, "decline", "approve").astype(object),
        "cost_policy": decide_many(p_te, amt, cfg),
    }
    policy_results = {name: total_cost(yte, amt, d, cfg) for name, d in policies.items()}
    for name, res in policy_results.items():
        rows.append({"model": f"policy:{name}", **res})

    # Sensitivity: does the policy still win if review cost assumptions change?
    sensitivity = []
    for rc in (2.0, 5.0, 20.0):
        c = PolicyConfig(review_cost=rc, false_decline_cost=cfg.false_decline_cost, decline_prob=cfg.decline_prob)
        cost = total_cost(yte, amt, decide_many(p_te, amt, c), c)["total_cost"]
        fixed = total_cost(yte, amt, policies["fixed_0.5"], c)["total_cost"]
        sensitivity.append({"review_cost": rc, "cost_policy": cost, "fixed_0.5": fixed, "saved": fixed - cost})

    # Save artifacts.
    xgb.save_model(out_dir / "model.json")
    joblib.dump(cal, out_dir / "calibrator.joblib")
    pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)
    metadata = {
        "model_version": f"xgb-{date.today().isoformat()}",
        "features": FEATURES,
        "split": {"train": len(tr), "val": len(va), "test": len(te),
                  "test_frauds": int(yte.sum())},
        "best_iteration": int(getattr(xgb, "best_iteration", n_estimators)),
        "test_metrics": xgb_metrics,
        "baseline_test_metrics": rows[0],
        "policy": cfg.to_dict(),
        "policy_results": policy_results,
        "sensitivity": sensitivity,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def _flat(d: dict) -> dict:
    out = dict(d)
    lo, hi = out.pop("pr_auc_ci95")
    out["pr_auc_ci_lo"], out["pr_auc_ci_hi"] = lo, hi
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    meta = train(pd.read_csv(args.data), Path(args.out), PolicyConfig.from_env())
    print(json.dumps({k: meta[k] for k in ("model_version", "split", "test_metrics", "policy_results")}, indent=2))
