

import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["amount_log", "hour"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns (Time, Amount, V1..V28) -> model features."""
    out = df[V_COLS].copy()
    out["amount_log"] = np.log1p(df["Amount"].clip(lower=0))
    # Time is seconds since the first transaction; the data starts at midnight,
    # so this approximates hour of day. Fraud rates differ at night.
    out["hour"] = (df["Time"] // 3600) % 24
    return out[FEATURES]
