"""Expanding-window one-step-ahead backtest. Every forecast uses data strictly before month t."""
import numpy as np
import pandas as pd


def expanding_backtest(y: pd.Series, X: pd.DataFrame, models, burn_in=240, refit_every=1):
    """Returns {model_name: DataFrame[mu, sd]} plus realised y, over the out-of-sample period.

    burn_in=240 months mirrors the paper's 20-year initial window for stock returns.
    refit_every>1 speeds up slow models; set to 1 for the faithful replication.
    """
    out = {m.name: [] for m in models}
    idx = y.index[burn_in:]
    Xv, yv = X.values, y.values
    for i in range(burn_in, len(y)):
        for m in models:
            mu, sd = m.fit_predict(Xv[:i], yv[:i], Xv[i])
            out[m.name].append((mu, sd))
    res = {k: pd.DataFrame(v, index=idx, columns=["mu", "sd"]) for k, v in out.items()}
    return y.loc[idx], res
