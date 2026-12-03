import numpy as np
import pytest

pytest.importorskip("xgboost")  # src.drift imports the training module

from src.drift import psi  # noqa: E402


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.05


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(loc=1.0, size=5000)
    assert psi(a, b) > 0.2
