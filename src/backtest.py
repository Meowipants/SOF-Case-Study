"""Expanding-window one-step-ahead backtest. Every forecast uses data strictly before month t."""
import numpy as np
import pandas as pd


def expanding_backtest(y: pd.Series, X: pd.DataFrame, models, burn_in=240, step=1,
                       collect_inclusion=False):
    """Returns {model_name: DataFrame[mu, sd]} plus realised y, over the out-of-sample period.

    burn_in=240 months mirrors the paper's 20-year initial window for stock returns.
    step>1 forecasts only every step-th month (a speed-up that shrinks the evaluation sample);
    step=1 is the faithful replication. Each forecast is a full refit on data before that month.
    """
    out = {m.name: [] for m in models}
    inclusion = {m.name: [] for m in models if hasattr(m, "last_pi")}
    pos = list(range(burn_in, len(y), step))
    idx = y.index[pos]
    Xv, yv = X.values, y.values
    for i in pos:
        # At position i, rows [:i] are historical training data and Xv[i] is
        # genuinely unseen.  This is the out-of-sample forecasting discipline.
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


def rolling_backtest(y: pd.Series, X: pd.DataFrame, models, window, step=1,
                     collect_inclusion=False, progress_every=10):
    """One-step-ahead rolling-window backtest with full refits.

    ``step`` subsamples forecast dates; it does not substitute stale forecasts
    for skipped days.  This is necessary for the high-cost 153-factor daily
    model on a laptop.
    """
    if window < 2 or window >= len(y):
        raise ValueError("window must be at least 2 and smaller than the sample.")
    out = {m.name: [] for m in models}
    inclusion = {m.name: [] for m in models if hasattr(m, "last_pi")}
    pos = list(range(window, len(y), step))
    idx = y.index[pos]
    Xv, yv = X.values, y.values
    for count, i in enumerate(pos, start=1):
        # A rolling window forgets older data: helpful daily because a factor's
        # relationship with returns may change across market regimes.
        left = i - window
        for m in models:
            mu, sd = m.fit_predict(Xv[left:i], yv[left:i], Xv[i])
            out[m.name].append((mu, sd))
            if collect_inclusion and m.name in inclusion:
                inclusion[m.name].append(np.asarray(m.last_pi, dtype=float).copy())
        if progress_every and (count % progress_every == 0 or count == len(pos)):
            print(f"completed {count}/{len(pos)} daily refits through {idx[count - 1]:%Y-%m-%d}")
    res = {k: pd.DataFrame(v, index=idx, columns=["mu", "sd"]) for k, v in out.items()}
    if collect_inclusion:
        saved = {name: pd.DataFrame(values, index=idx, columns=X.columns)
                 for name, values in inclusion.items() if values}
        return y.loc[idx], res, saved
    return y.loc[idx], res
