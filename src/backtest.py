"""Expanding-window one-step-ahead backtest. Every forecast uses data strictly before month t."""
import numpy as np
import pandas as pd


def expanding_backtest(y: pd.Series, X: pd.DataFrame, models, burn_in=240, step=1,
                       collect_inclusion=False):
    """Return forecasts and, optionally, Dynamic BG inclusion probabilities."""
    out = {m.name: [] for m in models}
    inclusion = {m.name: [] for m in models if hasattr(m, "last_pi")}
    pos = list(range(burn_in, len(y), step))
    idx = y.index[pos]
    Xv, yv = X.values, y.values
    for i in pos:
        for m in models:
            mu, sd = m.fit_predict(Xv[:i], yv[:i], Xv[i])
            out[m.name].append((mu, sd))
            if collect_inclusion and m.name in inclusion:
                inclusion[m.name].append(np.asarray(m.last_pi, dtype=float).copy())
    res = {k: pd.DataFrame(v, index=idx, columns=["mu", "sd"]) for k, v in out.items()}
    if collect_inclusion:
        saved = {
            name: pd.DataFrame(values, index=idx, columns=X.columns)
            for name, values in inclusion.items() if values
        }
        return y.loc[idx], res, saved
    return y.loc[idx], res
