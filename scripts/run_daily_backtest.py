"""Long-window daily JKP backtest with rolling refits.

The model remains daily; ``--step 21`` means it forecasts every 21st trading
day to make a full-history laptop run feasible.  Use ``--step 1`` only if you
are prepared for a substantially longer run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import metrics as M
from src.backtest import rolling_backtest
from src.data import build_daily_backtest_dataset
from src.models import DynamicBG, RecursiveMean, RidgeStatic
from src.trading import daily_long_cash_backtest, signal_diagnostics
from src.visuals import save_rolling_contrasts, save_rolling_switchboard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=504, help="trading days per rolling fit (default: about two years)")
    parser.add_argument("--step", type=int, default=21, help="refit/forecast every k trading days; 1 is every day")
    parser.add_argument("--cost-bps", type=float, default=5.0,
                        help="one-way cost for the optional daily long/cash extension")
    args = parser.parse_args()

    y, X = build_daily_backtest_dataset()
    print(f"Complete 153-factor daily span: {X.index[0]:%Y-%m-%d} to {X.index[-1]:%Y-%m-%d}; {len(X)} days")
    models = [RecursiveMean(), RidgeStatic(lam=1.0), DynamicBG()]
    y_oos, results, inclusion = rolling_backtest(y, X, models, window=args.window,
                                                   step=args.step, collect_inclusion=True)
    benchmark = results["recursive_mean"]
    rows = []
    for name, result in results.items():
        if name == "recursive_mean":
            continue
        dm, pvalue = M.diebold_mariano((y_oos - result.mu) ** 2, (y_oos - benchmark.mu) ** 2)
        rows.append({"model": name, "rel_msfe": M.rel_msfe(y_oos, result.mu, benchmark.mu),
                     "oos_r2": M.oos_r2(y_oos, result.mu, benchmark.mu),
                     "logscore_diff": M.avg_logscore_diff(y_oos, result.mu, result.sd, benchmark.mu, benchmark.sd),
                     "dm_stat": dm, "dm_p": pvalue})
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows).set_index("model")
    summary.to_csv(out / "jkp_daily_backtest_results.csv")

    # Save every out-of-sample forecast.  This makes the reported metrics and
    # the Part Two direction/trading extension reproducible from one CSV.
    forecasts = pd.DataFrame({"realized_excess_return": y_oos})
    for name, result in results.items():
        forecasts[f"{name}_mean"] = result.mu
        forecasts[f"{name}_sd"] = result.sd
    forecasts.to_csv(out / "jkp_daily_backtest_forecasts.csv")

    # A sampled run can honestly report signal accuracy.  It cannot honestly
    # compound a daily portfolio, because it has no forecast for skipped days.
    signal_rows = []
    for name, result in results.items():
        row = signal_diagnostics(y_oos, result.mu)
        row.name = name
        signal_rows.append(row)
    signal_summary = pd.DataFrame(signal_rows)
    signal_summary.to_csv(out / "jkp_daily_signal_diagnostics.csv")
    if args.step == 1:
        strategy, strategy_detail = daily_long_cash_backtest(y_oos, results["dynamic_bg"].mu,
                                                              cost_bps=args.cost_bps)
        strategy.to_csv(out / "jkp_daily_long_cash_strategy.csv", header=["value"])
        strategy_detail.to_csv(out / "jkp_daily_long_cash_daily_returns.csv")
    maximum = save_rolling_switchboard(inclusion["dynamic_bg"], out / "jkp_daily_rolling_switchboard.png",
                                       out / "jkp_daily_rolling_paths.csv", out / "jkp_daily_rolling_summary.csv")
    top_factors = save_rolling_contrasts(
        inclusion["dynamic_bg"],
        out / "jkp_daily_rolling_top_factor_paths.png",
        out / "jkp_daily_rolling_active_factor_counts.png",
    )
    print(f"OOS dates: {len(y_oos)} ({y_oos.index[0]:%Y-%m-%d} to {y_oos.index[-1]:%Y-%m-%d})")
    print(f"Largest rolling inclusion probability: {maximum:.3f}")
    print("Top factor paths plotted:", ", ".join(top_factors))
    print(summary.round(4))
    print("\nDirection-signal diagnostics (not a continuous trading return when --step > 1):")
    print(signal_summary.round(4))
    if args.step == 1:
        print("\nDaily long/cash extension for dynamic_bg:")
        print(strategy.round(4))


if __name__ == "__main__":
    main()


