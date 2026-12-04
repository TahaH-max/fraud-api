import numpy as np

from src.policy import PolicyConfig, decide, decide_many, total_cost

CFG = PolicyConfig(review_cost=5.0, false_decline_cost=10.0, decline_prob=0.9)


def test_high_probability_is_declined():
    assert decide(0.95, 2000, CFG) == "decline"


def test_same_probability_depends_on_amount():
    # 5% fraud chance: worth reviewing a 2,000 purchase, not a 3 coffee.
    assert decide(0.05, 2000, CFG) == "review"
    assert decide(0.05, 3, CFG) == "approve"


def test_low_probability_is_approved():
    assert decide(0.0001, 500, CFG) == "approve"


def test_vectorized_matches_scalar():
    p = np.array([0.95, 0.05, 0.05, 0.0001])
    amt = np.array([2000, 2000, 3, 500])
    expected = [decide(pi, ai, CFG) for pi, ai in zip(p, amt, strict=True)]
    assert list(decide_many(p, amt, CFG)) == expected


def test_total_cost_accounting():
    y = np.array([1, 1, 0, 0])
    amt = np.array([100.0, 50.0, 20.0, 20.0])
    d = np.array(["approve", "decline", "review", "decline"], dtype=object)
    res = total_cost(y, amt, d, CFG)
    assert res["fraud_loss"] == 100.0           # missed fraud
    assert res["review_cost"] == 5.0            # one good customer reviewed
    assert res["false_decline_cost"] == 10.0    # one good customer declined
    assert res["total_cost"] == 115.0
    assert res["fraud_caught"] == 1
