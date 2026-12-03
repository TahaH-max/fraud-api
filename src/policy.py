

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PolicyConfig:
    review_cost: float = 5.0         # cost of reviewing / texting a good customer
    false_decline_cost: float = 10.0  # cost of wrongly blocking a good customer
    decline_prob: float = 0.90       # probability above which we block outright

    @classmethod
    def from_env(cls) -> "PolicyConfig":
        return cls(
            review_cost=float(os.getenv("REVIEW_COST", cls.review_cost)),
            false_decline_cost=float(os.getenv("FALSE_DECLINE_COST", cls.false_decline_cost)),
            decline_prob=float(os.getenv("DECLINE_PROB", cls.decline_prob)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def decide(p: float, amount: float, cfg: PolicyConfig) -> str:
    if p >= cfg.decline_prob:
        return "decline"
    if p * amount > (1 - p) * cfg.review_cost:
        return "review"
    return "approve"


def decide_many(p: np.ndarray, amount: np.ndarray, cfg: PolicyConfig) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    amount = np.asarray(amount, dtype=float)
    out = np.full(p.shape, "approve", dtype=object)
    out[p * amount > (1 - p) * cfg.review_cost] = "review"
    out[p >= cfg.decline_prob] = "decline"
    return out


def total_cost(y: np.ndarray, amount: np.ndarray, decisions: np.ndarray, cfg: PolicyConfig) -> dict:

    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    d = np.asarray(decisions)
    fraud, legit = y == 1, y == 0

    missed_fraud = (d == "approve") & fraud
    fraud_loss = float(amount[missed_fraud].sum())
    review_cost = float(((d == "review") & legit).sum() * cfg.review_cost)
    decline_cost = float(((d == "decline") & legit).sum() * cfg.false_decline_cost)

    caught = ~missed_fraud & fraud
    return {
        "total_cost": fraud_loss + review_cost + decline_cost,
        "fraud_loss": fraud_loss,
        "review_cost": review_cost,
        "false_decline_cost": decline_cost,
        "fraud_caught": int(caught.sum()),
        "fraud_total": int(fraud.sum()),
        "fraud_eur_caught": float(amount[caught].sum()),
        "good_customers_flagged": int(((d != "approve") & legit).sum()),
    }
