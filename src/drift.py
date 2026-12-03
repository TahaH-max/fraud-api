

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.features import FEATURES, build_features
from src.train import time_split


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + eps
    a = np.histogram(actual, edges)[0] / len(actual) + eps
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": f, "psi": psi(reference[f], recent[f])} for f in FEATURES]
    df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    df["status"] = pd.cut(df["psi"], [-np.inf, 0.1, 0.2, np.inf], labels=["stable", "moderate", "investigate"])
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    args = ap.parse_args()
    tr, _, te = time_split(pd.read_csv(args.data))
    print(drift_report(build_features(tr), build_features(te)).to_string(index=False))
