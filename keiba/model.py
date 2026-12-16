"""条件付きロジット(レース内softmax)。NumPy + SciPy(L-BFGS)。"""
import numpy as np
from scipy.optimize import minimize

from .features import FEATURES, PRIOR_WEIGHTS


def softmax(s):
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


class ConditionalLogit:
    def __init__(self, l2=1.0):
        self.l2 = l2
        self.w = np.array([PRIOR_WEIGHTS[f] for f in FEATURES])
        self.fitted = False

    def fit(self, races):
        """races: [(X, winner_idx)]。勝ち馬が不明なレースは除く。"""
        data = [(X, w) for X, w in races if w is not None]
        if not data:
            return self
        d = len(FEATURES)
        prior = np.array([PRIOR_WEIGHTS[f] for f in FEATURES])

        def nll(w):
            loss = 0.5 * self.l2 * np.sum((w - prior) ** 2)  # 事前重みへの縮小
            g = self.l2 * (w - prior)
            for X, win in data:
                s = X @ w
                p = softmax(s)
                loss -= np.log(p[win] + 1e-12)
                g += X.T @ p - X[win]
            return loss, g

        res = minimize(nll, np.zeros(d), jac=True, method="L-BFGS-B")
        self.w = res.x
        self.fitted = True
        return self

    def predict_proba(self, X):
        return softmax(X @ self.w)
