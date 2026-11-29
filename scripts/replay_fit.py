"""Fit BG once and create diagnostic plots and an inclusion switchboard.

Usage: python scripts/replay_fit.py
The plots show variational posterior states, not stochastic MCMC draws.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_dataset
from src.dynamic_bg import fit_bg
from src.visuals import save_diagnostics, save_replay, save_switchboard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-months", type=int, default=240)
    parser.add_argument("--top", type=int, default=6, help="number of factor paths in the PNG")
    parser.add_argument("--frames", type=int, default=80, help="maximum GIF frames")
    parser.add_argument("--smooth", action="store_true", help="fit the slower BGS variant")
    args = parser.parse_args()

    y, X = build_dataset()
    if not 2 <= args.train_months < len(y):
        raise ValueError(f"--train-months must be between 2 and {len(y) - 1}")
    X_train, y_train = X.iloc[:args.train_months], y.iloc[:args.train_months]
    y_mean, y_sd = float(y_train.mean()), float(y_train.std(ddof=1))
    x_sd = X_train.std(axis=0).values + 1e-12
    fit = fit_bg(X_train.values / x_sd, (y_train.values - y_mean) / y_sd, smooth=args.smooth)

    out = Path("outputs")
    labels = list(X.columns)
    diagnostic_factors = save_diagnostics(
        fit, X_train.index, labels, out / "bg_diagnostics.png", top=args.top
    )
    replay_factors = save_replay(
        fit, X_train.index, labels, out / "bg_replay.gif", top=min(4, args.top), frames=args.frames
    )
    switchboard_factors = save_switchboard(
        fit, X_train.index, labels, out / "bg_switchboard.png", out / "bg_inclusion_paths.csv"
    )
    print(f"Fit through {X_train.index[-1]:%Y-%m}; CAVI iterations: {fit['iters']}")
    print("PNG:", out / "bg_diagnostics.png", "factors:", ", ".join(diagnostic_factors))
    print("GIF:", out / "bg_replay.gif", "factors:", ", ".join(replay_factors))
    print("Switchboard:", out / "bg_switchboard.png", f"({len(switchboard_factors)} factors)")
    print("Inclusion paths:", out / "bg_inclusion_paths.csv")


if __name__ == "__main__":
    main()
