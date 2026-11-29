"""Expanding-window one-step-ahead backtest. Every forecast uses data strictly before month t."""
import numpy as np
import pandas as pd


def expanding_backtest(y: pd.Series, X: pd.DataFrame, models, burn_in=240, step=1):
    """Returns {model_name: DataFrame[mu, sd]} plus realised y, over the out-of-sample period.

    burn_in=240 months mirrors the paper's 20-year initial window for stock returns.
    step>1 forecasts only every step-th month (a speed-up that shrinks the evaluation sample);
    step=1 is the faithful replication. Each forecast is a full refit on data before that month.
    """
    out = {m.name: [] for m in models}
    pos = list(range(burn_in, len(y), step))
    idx = y.index[pos]
    Xv, yv = X.values, y.values
    for i in pos:
        for m in models:
            mu, sd = m.fit_predict(Xv[:i], yv[:i], Xv[i])
            out[m.name].append((mu, sd))
    res = {k: pd.DataFrame(v, index=idx, columns=["mu", "sd"]) for k, v in out.items()}
    return y.loc[idx], res
