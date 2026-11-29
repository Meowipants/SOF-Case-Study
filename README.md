# Dynamic variable selection for equity-premium forecasting (SOF case study)

Replication scaffold for Bernardi, Bianchi & Bianco, *Dynamic variable selection in
high-dimensional predictive regressions* (stock-return exercise), plus an extension.

## Status
- [x] Data loaders, expanding-window backtest, metrics (rel. MSFE, log score, Diebold-Mariano)
- [x] Baselines: recursive mean (paper's benchmark), static ridge
- [x] Dynamic BG model via CAVI (`src/dynamic_bg.py`, wrapped by `DynamicBG` in `src/models.py`), plus BGS smoothing (`smooth=True`)
- [ ] Part two: extension (see memo)

## Run
```
pip install -r requirements.txt
python scripts/run_backtest.py --synthetic   # pipeline smoke test, meaningless numbers
python scripts/check_simulation.py           # checks the BG model recovers known on/off signals
python scripts/run_backtest.py               # real data (needs data/jkp/, see below)
python scripts/run_backtest.py --step 6      # faster: forecast every 6th month only
python scripts/run_backtest.py --no-bg       # baselines only
python scripts/run_backtest.py --step 120 --no-bgs  # sparse real-data BG checkpoint; skips costly BGS smoothing
python scripts/replay_fit.py                 # BG diagnostic graph + animated posterior-state replay
```
Results are written to `outputs/results.csv`.
`replay_fit.py` additionally writes `outputs/bg_diagnostics.png` and `outputs/bg_replay.gif`.
They show posterior mean random-walk states and inclusion probabilities; BG uses deterministic
variational inference, so the GIF is not a replay of random MCMC draws.

## Data (not included; pull the same public sources)
- **Ken French** market excess return: downloaded automatically by `src/data.py`.
- **JKP factors** (jkpfactors.com): download USA, all factors, monthly, value-weighted
  capped, and place the CSV in `data/jkp/`. Check that column names match `load_jkp`.

## Design choices
- Predictors are lagged one month (`X.shift(1)`) so a forecast for month t uses only data before t.
- Expanding window, 240-month burn-in, as in the paper's equity application.
- The default dataset is restricted to 1971-11 through 2021-12 before missing-value screening. On the
  JKP download checked on 2026-11-29, this retains all 153 factors. Screening the whole 1926--present
  file would incorrectly leave only 45.
- Hyperparameters are fixed in advance (paper: A_xi=2, B_xi=5, other variance priors 0.01);
  nothing is tuned on the evaluation sample.

## Model notes
Implements Section 2 of the paper: mean-field variational Bayes (CAVI) for the dynamic
Bernoulli-Gaussian model with GMRF random walks for the weights, the inclusion logits and the
log-volatility. Q^-1 is never formed; tridiagonal recursions give the needed moments in O(n).
Choices the paper text I used does not specify (my assumptions, flagged in code):
- k0 = 10; y centred/scaled and X scaled using training data only; no intercept.
- Starting value E[1/eta^2] = 100. With 1 the fit collapsed to all-zeros in simulation (a local
  optimum), so the result is sensitive to initialisation. Treat this as a real limitation.
- Convergence tolerance 1e-3 / 150 iterations (about 2x faster than 1e-4 with the same simulation accuracy).
- Forecast uses the random-walk predictive for b, omega and h at the last fitted date.
A full refit at every month on ~150 factors takes roughly 10-40 s per model, so a monthly backtest is hours;
use --step to subsample.

## Known limitations
- The Ken French download and JKP loader were tested on 2026-11-29. The tested JKP file covers
  1926-01 through 2025-12 and contains 153 factor series; it is not the paper's archived data vintage.
- Because this JKP file is first complete in 1971-11 and predictors are lagged, a 240-month burn-in
  begins the code's first forecast in 1991-12, rather than the paper's reported 1991-01. Do not label
  the output as an exact numerical replication without the paper's original data vintage/alignment.
- BGS performs a separate B-spline optimization for every predictor in every CAVI iteration. It is much
  slower than BG at 153 factors; use `--no-bgs` for a BG-only checkpoint rather than interpreting an
  interrupted BGS run as a model result.
