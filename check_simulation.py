"""Sanity check of the dynamic BG implementation on a paper-style simulation with known truth.
Usage: python scripts/check_simulation.py
Expected: P(included | truly on) near 0.97, P(included | truly off) near 0.002, noise sd near 0.5."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.dynamic_bg import fit_bg


def sim(seed, p=50, n=200):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.zeros((n, p))
    beta[:, 0] = 1.0 + 0.3 * np.sin(np.linspace(0, 6, n))   # always on, drifting
    beta[60:140, 1] = -1.0                                    # on in the middle
    beta[:50, 2] = 0.8; beta[150:, 2] = 0.8                   # on at both ends
    return X, beta, (X * beta).sum(1) + rng.normal(0, 0.5, n)


for seed in (3, 4, 5):
    X, beta, y = sim(seed)
    f = fit_bg(X, y)
    mg, on = f["mg"], beta != 0
    est = (f["mb"][:, 1:] * mg).T
    print(f"seed {seed}: P(incl|on)={np.mean([mg[j][on[:, j]].mean() for j in range(3)]):.2f} "
          f"P(incl|off)={np.mean(mg.T[~on]):.3f} noise sd={np.exp(f['mh'][1:].mean() / 2):.2f} "
          f"MSE(beta)={np.mean((est - beta) ** 2):.4f} (all-zero model: {np.mean(beta ** 2):.4f})")
