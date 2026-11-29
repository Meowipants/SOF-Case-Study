"""Forecasting models. Each model implements fit_predict(X_train, y_train, x_new) -> (mean, sd).

X_train rows are already lagged (x_{t-1}) so a prediction for month t uses only past info.
"""
import numpy as np


class RecursiveMean:
    """Paper's no-predictability benchmark: expanding-window sample mean."""
    name = "recursive_mean"

    def fit_predict(self, X, y, x_new):
        return float(np.mean(y)), float(np.std(y, ddof=1))


class RidgeStatic:
    """Constant-coefficient ridge regression (static, dense). Penalty is fixed, not tuned on test data."""
    name = "ridge"

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit_predict(self, X, y, x_new):
        mu_x, sd_x = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu_x) / sd_x
        yc = y - y.mean()
        n, p = Z.shape
        beta = np.linalg.solve(Z.T @ Z + self.lam * n * np.eye(p), Z.T @ yc)
        mu = y.mean() + ((x_new - mu_x) / sd_x) @ beta
        resid = yc - Z @ beta
        return float(mu), float(resid.std(ddof=1))


class DynamicBG:
    """TODO: Bernardi-Bianchi-Bianco dynamic Bernoulli-Gaussian model via CAVI.

    Needs: Prop 2.1 (q(b_j)), 2.2 (q(gamma_jt)), 2.3 (q(omega_j)), 2.5 (q(h)),
    Polya-Gamma updates (B.7), variance updates (B.8-B.10); Aξ=2, Bξ=5, others 0.01,
    initial inclusion prob 1/2. Optionally Prop 2.6 (BGS smoothing) and Algorithm 2 (dropping).
    """
    name = "dynamic_bg"

    def fit_predict(self, X, y, x_new):
        raise NotImplementedError("Implement the CAVI updates (see docstring).")
