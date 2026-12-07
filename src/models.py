"""Forecasting models. Each model implements fit_predict(X_train, y_train, x_new) -> (mean, sd).

X_train rows are already lagged (x_{t-1}) so a prediction for month t uses only past info.
"""
import numpy as np


class RecursiveMean:
    """Paper's no-predictability benchmark: expanding-window sample mean."""
    name = "recursive_mean"

    def fit_predict(self, X, y, x_new):
        # BENCHMARK: this deliberately ignores X.  A dynamic model only earns
        # its complexity if it beats this simple "average past return" forecast.
        return float(np.mean(y)), float(np.std(y, ddof=1))


class RidgeStatic:
    """Constant-coefficient ridge regression (static, dense). Penalty is fixed, not tuned on test data."""
    name = "ridge"

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit_predict(self, X, y, x_new):
        # Ridge standardizes factors inside each training window.  The test row
        # uses those same training statistics, so no future information leaks in.
        mu_x, sd_x = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu_x) / sd_x
        yc = y - y.mean()
        n, p = Z.shape
        # Ridge uses one fixed beta for the full window.  Unlike DynamicBG, it
        # neither switches factors on/off nor lets coefficients drift over time.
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
        # The paper model has no intercept.  Centering y makes zero represent
        # the training-window average return; scaling keeps fixed priors usable.
        fit = fit_bg(X / xs, (y - ym) / ys, k0=self.k0, B_xi=self.B_xi, smooth=self.smooth, **self.kw)
        mu, sd, pi = forecast(fit, x_new / xs)
        # Save these next-period probabilities for switchboard diagnostics.
        self.last_pi = pi
        self.last_iters = fit["iters"]
        return ym + ys * mu, ys * sd
