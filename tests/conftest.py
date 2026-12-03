"""Shared fixtures.
CI has no access to the Kaggle file, so API tests train a small model on
synthetic data with the same columns. That keeps the pipeline end-to-end
testable on every push.
"""

import numpy as np
import pandas as pd
import pytest


def make_synthetic(n: int = 4000, fraud_rate: float = 0.05, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    v = rng.normal(size=(n, 28))
    v[y == 1, :4] += 2.5  # fraud is separable on a few features
    df = pd.DataFrame(v, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = y
    return df


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic()


@pytest.fixture(scope="session")
def client(tmp_path_factory, synthetic_df):
    import os

    from src.train import train

    model_dir = tmp_path_factory.mktemp("models")
    train(synthetic_df, model_dir, n_estimators=50)
    os.environ["MODEL_DIR"] = str(model_dir)

    from fastapi.testclient import TestClient

    from src.app import app

    with TestClient(app) as c:  # runs the startup (model loading)
        yield c
