"""Part one: replicate the stock-return exercise."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src import metrics as M
from src.backtest import expanding_backtest
from src.models import RecursiveMean, RidgeStatic, DynamicBG


def synthetic(n=480, p=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1985-01-31", periods=n, freq="ME")
    X = pd.DataFrame(rng.normal(0, .03, (n, p)), index=idx, columns=[f"f{j}" for j in range(p)])
    y = pd.Series(0.004 + 0.1 * X["f0"].values + rng.normal(0, .04, n), index=idx)
    return y.shift(-1).dropna(), X.iloc[:-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--burn-in", type=int, default=240)
    ap.add_argument("--step", type=int, default=1, help="forecast every k-th month")
    ap.add_argument("--no-bg", action="store_true", help="skip the slow dynamic models")
    ap.add_argument("--no-bgs", action="store_true", help="run BG but skip the slower BGS variant")
    ap.add_argument("--save-inclusion", action="store_true",
                    help="save a 153-factor rolling inclusion-probability switchboard")
    a = ap.parse_args()
    if a.synthetic:
        y, X = synthetic()
    else:
        from src.data import build_dataset
        y, X = build_dataset()
    models = [RecursiveMean(), RidgeStatic(lam=1.0)]
    if not a.no_bg:
        models.append(DynamicBG())
        if not a.no_bgs:
            models.append(DynamicBG(smooth=True))

    fitted = expanding_backtest(y, X, models, burn_in=a.burn_in, step=a.step,
                                collect_inclusion=a.save_inclusion)
    if a.save_inclusion:
        y_oos, res, inclusion = fitted
    else:
        y_oos, res = fitted
    benchmark = res["recursive_mean"]
    rows = []
    for name, result in res.items():
        if name == "recursive_mean":
            continue
        dm, p = M.diebold_mariano((y_oos - result.mu) ** 2, (y_oos - benchmark.mu) ** 2)
        rows.append(dict(model=name,
                         rel_msfe=M.rel_msfe(y_oos, result.mu, benchmark.mu),
                         oos_r2=M.oos_r2(y_oos, result.mu, benchmark.mu),
                         logscore_diff=M.avg_logscore_diff(y_oos, result.mu, result.sd, benchmark.mu, benchmark.sd),
                         dm_stat=dm, dm_p=p))
    out = pd.DataFrame(rows).set_index("model")
    Path("outputs").mkdir(exist_ok=True)
    out.to_csv("outputs/results.csv")
    if a.save_inclusion:
        from src.visuals import save_rolling_switchboard
        for name, probabilities in inclusion.items():
            maximum = save_rolling_switchboard(
                probabilities,
                f"outputs/{name}_rolling_switchboard.png",
                f"outputs/{name}_rolling_inclusion_paths.csv",
                f"outputs/{name}_rolling_inclusion_summary.csv",
            )
            print(f"{name}: saved rolling switchboard; largest inclusion probability = {maximum:.3f}")
    print(f"OOS months: {len(y_oos)}  ({y_oos.index[0]:%Y-%m} to {y_oos.index[-1]:%Y-%m})")
    print(out.round(4))


if __name__ == "__main__":
    main()
