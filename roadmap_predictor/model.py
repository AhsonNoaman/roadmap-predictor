"""A small, readable probability model.

Logistic regression with L2, fitted by Newton's method on standardised
features. Walk-forward: at cutoff T it only learns from (theme, cutoff) rows
whose outcome window had fully closed by T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Logistic:
    def __init__(self, l2: float = 1.0, iters: int = 50):
        self.l2 = l2
        self.iters = iters
        self.mu = None
        self.sd = None
        self.w = None
        self.cols: list[str] = []

    def fit(self, df: pd.DataFrame, y: np.ndarray, cols: list[str]) -> "Logistic":
        self.cols = list(cols)
        X = df[self.cols].to_numpy(float)
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 0.0
        y = np.asarray(y, float)
        for _ in range(self.iters):
            p = sigmoid(Z @ w)
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w = w
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(float)
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        return sigmoid(Z @ self.w)

    def coefficients(self) -> dict:
        return {"intercept": float(self.w[0]), **{c: float(v) for c, v in zip(self.cols, self.w[1:])}}


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    """Transparent prior used before any outcome window has closed.

    Recent demand plus closeness to what the team just shipped. Only used for
    ranking in the first cutoffs (all inside the tuning period).
    """
    return (0.6 * df["log_n_180d"] + 0.4 * df["log_n_total"] + 3.0 * df["team_adjacent"]).to_numpy(float)


def heuristic_proba(df: pd.DataFrame, base_rate: float = 0.1) -> np.ndarray:
    s = heuristic_score(df)
    if s.std() == 0:
        return np.full(len(s), base_rate)
    z = (s - s.mean()) / s.std()
    return sigmoid(np.log(base_rate / (1 - base_rate)) + z)
