"""Visual diagnostics for a fitted dynamic Bernoulli-Gaussian model.

The BG algorithm is variational and deterministic: these figures show posterior
mean random-walk states and inclusion probabilities, not MCMC draws.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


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
    axes[2].set_xlabel("Month")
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
    axes[1].set_xlabel("Month")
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
