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
    """Bernardi-Bianchi-Bianco dynamic Bernoulli-Gaussian model, fitted by CAVI (src/dynamic_bg.py).

    Preprocessing (my choice, not the paper's): y is centred and scaled by its training mean/sd, X is
    scaled by its training sd, because the model has no intercept and its priors are scale-sensitive.
    Hyperparameters are the paper's (A_xi=2, B_xi=5, variance priors 0.01); smooth=True gives BGS.
    """

    def __init__(self, smooth=False, k0=10.0, B_xi=5.0, name=None, **kw):
        self.smooth, self.k0, self.B_xi, self.kw = smooth, k0, B_xi, kw
        self.name = name or ("dynamic_bgs" if smooth else "dynamic_bg")
        self.last_pi = None   # inclusion probabilities for the most recent forecast

    def fit_predict(self, X, y, x_new):
        from .dynamic_bg import fit_bg, forecast
        ym, ys = float(np.mean(y)), float(np.std(y, ddof=1))
        xs = X.std(0) + 1e-12
        fit = fit_bg(X / xs, (y - ym) / ys, k0=self.k0, B_xi=self.B_xi, smooth=self.smooth, **self.kw)
        mu, sd, pi = forecast(fit, x_new / xs)
        self.last_pi = pi
        self.last_iters = fit["iters"]
        return ym + ys * mu, ys * sd
