import numpy as np

from roadmap_predictor.metrics import auc, brier, calibration_table, precision_at_k
from roadmap_predictor.model import Logistic
import pandas as pd


def test_precision_at_k():
    assert precision_at_k([0.9, 0.8, 0.1, 0.2], [1, 0, 1, 0], 2) == 0.5


def test_auc_perfect_and_random():
    assert auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert auc([0.5, 0.5], [1, 0]) == 0.5


def test_brier():
    assert brier([1.0, 0.0], [1, 0]) == 0.0


def test_calibration_bins_cover_all():
    p = np.linspace(0, 1, 100)
    t = calibration_table(p, (p > 0.5).astype(float), bins=5)
    assert t["n"].sum() == 100


def test_logistic_learns_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-2 * x))).astype(float)
    m = Logistic(l2=0.1).fit(pd.DataFrame({"x": x}), y, ["x"])
    assert m.coefficients()["x"] > 1.0
