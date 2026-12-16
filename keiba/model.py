"""条件付きロジット(レース内softmax)。NumPy + SciPy(L-BFGS)。"""
import numpy as np
from scipy.optimize import minimize

from .features import FEATURES, MARKET, PRIOR_WEIGHTS


def softmax(s):
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


class ConditionalLogit:
    def __init__(self, l2=1.0, use_market=True):
        self.l2 = l2
        self.names = [f for f in FEATURES if use_market or f not in MARKET]
        self.idx = [FEATURES.index(f) for f in self.names]
        self.w = np.array([PRIOR_WEIGHTS[f] for f in self.names])
        self.fitted = False

    def fit(self, races, sample_weight=None):
        """races: [(X, winner_idx)]。勝ち馬が不明なレースは除く。sample_weight: レースごとの重み(似たレースを重く)。"""
        sw = list(sample_weight) if sample_weight is not None else [1.0] * len(races)
        data = [(X, w, c) for (X, w), c in zip(races, sw) if w is not None]
        if not data:
            return self
        d = len(self.names)
        prior = np.array([PRIOR_WEIGHTS[f] for f in self.names])
        data = [(X[:, self.idx], w, c) for X, w, c in data]

        def nll(w):
            loss = 0.5 * self.l2 * np.sum((w - prior) ** 2)  # 事前重みへの縮小
            g = self.l2 * (w - prior)
            for X, win, c in data:
                s = X @ w
                p = softmax(s)
                loss -= c * np.log(p[win] + 1e-12)
                g += c * (X.T @ p - X[win])
            return loss, g

        res = minimize(nll, np.zeros(d), jac=True, method="L-BFGS-B")
        self.w = res.x
        self.fitted = True
        return self

    def predict_proba(self, X):
        return softmax(X[:, self.idx] @ self.w)
