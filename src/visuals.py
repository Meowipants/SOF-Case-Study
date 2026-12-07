"""Visual diagnostics for a fitted dynamic Bernoulli-Gaussian model.

The BG algorithm is variational and deterministic: these figures show posterior
mean random-walk states and inclusion probabilities, not MCMC draws.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd


def _select(fit, top):
    """Select readable trajectories by mean absolute posterior coefficient."""
    beta = fit["mb"][:, 1:] * fit["mg"]
    order = np.argsort(np.mean(np.abs(beta), axis=1))[::-1]
    return order[: min(top, len(order))], beta


def save_diagnostics(fit, dates, factor_names, path, top=6):
    """Save coefficient, inclusion and volatility diagnostics as one PNG."""
    chosen, beta = _select(fit, top)
    dates = np.asarray(dates)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

    for j in chosen:
        axes[0].plot(dates, beta[j], lw=1.4, label=str(factor_names[j]))
        axes[1].plot(dates, fit["mg"][j], lw=1.4, label=str(factor_names[j]))
    axes[0].axhline(0, color="black", lw=0.7, alpha=0.5)
    axes[0].set_ylabel("Posterior mean beta")
    axes[0].set_title("Dynamic BG posterior state estimates (not realized random draws)")
    axes[0].legend(ncol=3, fontsize=8, loc="upper left")
    axes[1].set_ylabel("Inclusion probability")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].axhline(0.5, color="black", lw=0.7, ls="--", alpha=0.5)
    axes[2].plot(dates, np.exp(fit["mh"][1:] / 2), color="tab:purple", lw=1.5)
    axes[2].set_ylabel("Implied standardized residual SD")
    axes[2].set_xlabel("Time")
    for ax in axes:
        ax.grid(alpha=0.22)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [str(factor_names[j]) for j in chosen]


def save_replay(fit, dates, factor_names, path, top=4, frames=80):
    """Save a compact GIF replay of posterior random-walk trajectories.

    Frames reveal fitted trajectories through time. A GIF is used so the output
    works without ffmpeg or a browser server.
    """
    chosen, beta = _select(fit, top)
    dates = np.asarray(dates)
    n = len(dates)
    steps = np.unique(np.linspace(1, n, min(frames, n), dtype=int))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    coeff_lines, prob_lines = [], []
    for k, j in enumerate(chosen):
        color = colors[k % len(colors)]
        (line_b,) = axes[0].plot([], [], lw=1.7, color=color, label=str(factor_names[j]))
        (line_p,) = axes[1].plot([], [], lw=1.7, color=color, label=str(factor_names[j]))
        coeff_lines.append((line_b, j))
        prob_lines.append((line_p, j))
    lim = max(1e-8, float(np.max(np.abs(beta[chosen]))))
    axes[0].set_xlim(dates[0], dates[-1]); axes[0].set_ylim(-1.1 * lim, 1.1 * lim)
    axes[1].set_xlim(dates[0], dates[-1]); axes[1].set_ylim(-0.02, 1.02)
    axes[0].axhline(0, color="black", lw=0.7, alpha=0.5)
    axes[1].axhline(0.5, color="black", lw=0.7, ls="--", alpha=0.5)
    axes[0].set_ylabel("Posterior mean beta")
    axes[1].set_ylabel("Inclusion probability")
    axes[1].set_xlabel("Time")
    axes[0].legend(ncol=2, fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.22)
    title = fig.suptitle("")

    def update(stop):
        for line, j in coeff_lines:
            line.set_data(dates[:stop], beta[j, :stop])
        for line, j in prob_lines:
            line.set_data(dates[:stop], fit["mg"][j, :stop])
        # ``dates`` may arrive as a pandas index, NumPy datetime array, or
        # ISO strings depending on the caller/pandas version.
        title.set_text(f"Dynamic BG posterior state replay through {str(dates[stop - 1])[:7]}")
        return [line for line, _ in coeff_lines + prob_lines] + [title]

    animation = FuncAnimation(fig, update, frames=steps, interval=120, blit=False, repeat=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=8), dpi=110)
    plt.close(fig)
    return [str(factor_names[j]) for j in chosen]


def save_switchboard(fit, dates, factor_names, image_path, csv_path):
    """Save all factors' inclusion probabilities as a readable 0--1 heatmap."""
    import pandas as pd

    dates = np.asarray(dates)
    probabilities = np.asarray(fit["mg"])
    order = np.argsort(probabilities.max(axis=1))[::-1]
    ordered = probabilities[order]
    labels = [str(factor_names[j]) for j in order]

    fig, ax = plt.subplots(figsize=(14, 11), layout="constrained")
    heatmap = ax.imshow(
        ordered, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1
    )
    tick_count = min(8, len(dates))
    ticks = np.unique(np.linspace(0, len(dates) - 1, tick_count, dtype=int))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(dates[i])[:7] for i in ticks])
    ax.set_xlabel("Time in fitted training window")
    ax.set_ylabel("Factor (sorted by highest inclusion probability)")
    ax.set_title("Dynamic BG factor switchboard: posterior inclusion probability (0 = off, 1 = on)")
    colourbar = fig.colorbar(heatmap, ax=ax, pad=0.02)
    colourbar.set_label("Inclusion probability")
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=170)
    plt.close(fig)

    table = pd.DataFrame(ordered, index=labels, columns=pd.Index(dates, name="month"))
    table.index.name = "factor"
    table.to_csv(csv_path)
    return labels


def save_switchboard_contrast(fit, dates, factor_names, image_path):
    """Show small genuine probabilities clearly without changing their values.

    This is a visual aid only.  Its colour bar ends at the largest observed
    probability (rather than 1), so it must never be interpreted as a 0--1
    inclusion-probability chart.
    """
    dates = np.asarray(dates)
    probabilities = np.asarray(fit["mg"])
    order = np.argsort(probabilities.max(axis=1))[::-1]
    ordered = probabilities[order]
    maximum = float(ordered.max())
    vmax = max(maximum, 0.02)

    fig, ax = plt.subplots(figsize=(14, 11), layout="constrained")
    image = ax.imshow(ordered, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=vmax)
    ticks = np.unique(np.linspace(0, len(dates) - 1, min(8, len(dates)), dtype=int))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(dates[i])[:10] for i in ticks])
    ax.set_xlabel("Time in fitted training window")
    ax.set_ylabel("Factor (sorted by highest inclusion probability)")
    ax.set_title(f"Dynamic BG contrast view — maximum observed probability = {maximum:.3f}")
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label("Actual posterior inclusion probability (contrast scale)")
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=170)
    plt.close(fig)
    return maximum


def save_rolling_switchboard(inclusion, image_path, csv_path, summary_path):
    """Plot each factor's one-step-ahead inclusion probability across backtest dates.

    The left panel keeps the truthful 0--1 scale.  The right panel rescales only
    to the maximum observed probability so small changes remain visible; its
    colour bar is explicitly labelled with that maximum and must not be read as
    a probability of one.
    """
    probabilities = inclusion.T
    order = probabilities.max(axis=1).sort_values(ascending=False).index
    probabilities = probabilities.loc[order]
    max_probability = float(probabilities.to_numpy().max())
    relative_max = max(0.02, max_probability)

    fig, axes = plt.subplots(1, 2, figsize=(19, 11), sharey=True, layout="constrained")
    for ax, vmax, title in (
        (axes[0], 1.0, "Absolute scale (0 = off, 1 = on)"),
        (axes[1], relative_max, f"Contrast view (maximum observed probability = {max_probability:.3f})"),
    ):
        image = ax.imshow(probabilities.values, aspect="auto", interpolation="nearest",
                          cmap="viridis", vmin=0, vmax=vmax)
        tick_count = min(8, len(probabilities.columns))
        ticks = np.unique(np.linspace(0, len(probabilities.columns) - 1, tick_count, dtype=int))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(probabilities.columns[i])[:7] for i in ticks], rotation=30, ha="right")
        ax.set_xlabel("Backtest forecast month")
        ax.set_title(title)
        bar = fig.colorbar(image, ax=ax, pad=0.02)
        bar.set_label("Posterior inclusion probability")
    axes[0].set_ylabel("Factor (sorted by largest inclusion probability)")
    fig.suptitle("Dynamic BG rolling factor switchboard")
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=170)
    plt.close(fig)

    probabilities.to_csv(csv_path)
    summary = pd.DataFrame({
        "max_inclusion_probability": probabilities.max(axis=1),
        "mean_inclusion_probability": probabilities.mean(axis=1),
        "forecast_dates_at_or_above_0_5": (probabilities >= 0.5).sum(axis=1),
    }).sort_values("max_inclusion_probability", ascending=False)
    summary.to_csv(summary_path)
    return max_probability


def save_rolling_contrasts(inclusion, paths_path, counts_path, top=12):
    """Create two complementary views of the rolling inclusion probabilities.

    ``paths_path`` shows the most-included factors as labelled lines, which is
    much easier to read than 153 overlapping lines.  ``counts_path`` shows how
    many factors clear meaningful probability cutoffs over time.  Both use the
    original posterior probabilities; no values are boosted for display.
    """
    probabilities = inclusion.copy()
    top_names = probabilities.max().sort_values(ascending=False).head(top).index

    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    for name in top_names:
        ax.plot(probabilities.index, probabilities[name], lw=1.35, label=str(name))
    ax.axhline(0.5, color="black", lw=0.9, ls="--", alpha=0.6, label="0.50 threshold")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Rolling Dynamic BG: highest-inclusion factor paths")
    ax.set_xlabel("Backtest forecast date")
    ax.set_ylabel("Posterior inclusion probability")
    ax.grid(alpha=0.22)
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    paths_path = Path(paths_path)
    paths_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths_path, dpi=170)
    plt.close(fig)

    thresholds = (0.50, 0.25, 0.10)
    fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
    for threshold in thresholds:
        counts = (probabilities >= threshold).sum(axis=1)
        ax.plot(counts.index, counts, lw=1.7, label=f"P(included) ≥ {threshold:.2f}")
    ax.set_title("Rolling Dynamic BG: number of active factors at each threshold")
    ax.set_xlabel("Backtest forecast date")
    ax.set_ylabel("Number of factors")
    ax.grid(alpha=0.22)
    ax.legend()
    counts_path = Path(counts_path)
    fig.savefig(counts_path, dpi=170)
    plt.close(fig)
    return [str(name) for name in top_names]


def save_smoothed_rolling_paths(inclusion, image_path, top=8, span=6):
    """Draw an explicitly display-smoothed version of the top raw paths.

    This does not change any Dynamic BG estimate.  It applies an exponentially
    weighted average only after fitting, so readers can see broad movement in
    the rolling backtest while the raw CSV remains the source of record.
    ``span=6`` corresponds to roughly six months for 21-trading-day forecasts.
    """
    raw = inclusion.copy()
    top_names = raw.max().sort_values(ascending=False).head(top).index
    smoothed = raw.loc[:, top_names].ewm(span=span, adjust=False).mean()

    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for color, name in zip(colors, top_names):
        ax.plot(raw.index, raw[name], color=color, alpha=0.18, lw=0.8)
        ax.plot(smoothed.index, smoothed[name], color=color, lw=2.0, label=str(name))
    ax.axhline(0.5, color="black", lw=0.9, ls="--", alpha=0.6, label="0.50 threshold")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Display-smoothed rolling inclusion paths (EWMA span = {span} forecasts; raw paths faded)")
    ax.set_xlabel("Backtest forecast date")
    ax.set_ylabel("Posterior inclusion probability")
    ax.grid(alpha=0.22)
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=170)
    plt.close(fig)
    return [str(name) for name in top_names]
