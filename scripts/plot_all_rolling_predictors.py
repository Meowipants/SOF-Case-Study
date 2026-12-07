"""Draw all saved Dynamic BG rolling inclusion-probability paths.

This is a plotting-only script. It reads the completed rolling-backtest output
and does not refit any model or change any forecast result.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT = Path("outputs/jkp_daily_rolling_paths.csv")
OUTPUT = Path("outputs/jkp_daily_all_153_factor_paths.png")


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"{INPUT} was not found. Run scripts/run_daily_backtest.py first."
        )

    # The stored table has one factor per row and one forecast date per column.
    inclusion = pd.read_csv(INPUT, index_col=0).T
    inclusion.index = pd.to_datetime(inclusion.index)

    fig, ax = plt.subplots(figsize=(18, 9), layout="constrained")
    for factor in inclusion.columns:
        ax.plot(
            inclusion.index,
            inclusion[factor],
            color="tab:blue",
            linewidth=0.45,
            alpha=0.20,
        )

    ax.axhline(0.50, color="black", linestyle="--", linewidth=1.0,
               label="0.50 inclusion threshold")
    ax.set_title(f"Rolling Dynamic BG: all {inclusion.shape[1]} predictor inclusion paths")
    ax.set_xlabel("Backtest forecast date")
    ax.set_ylabel("Posterior inclusion probability")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.20)
    ax.legend(loc="upper right")

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(f"Saved: {OUTPUT}")
    print(f"Predictors plotted: {inclusion.shape[1]}")


if __name__ == "__main__":
    main()
