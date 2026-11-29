# Dynamic variable selection for equity-premium forecasting (SOF case study)

Replication scaffold for Bernardi, Bianchi & Bianco, *Dynamic variable selection in
high-dimensional predictive regressions* (stock-return exercise), plus an extension.

## Status
- [x] Data loaders, expanding-window backtest, metrics (rel. MSFE, log score, Diebold-Mariano)
- [x] Baselines: recursive mean (paper's benchmark), static ridge
- [ ] Dynamic BG model via CAVI (`src/models.py::DynamicBG`)
- [ ] Part two: extension (see memo)

## Run
```
pip install -r requirements.txt
python scripts/run_backtest.py --synthetic   # pipeline smoke test, meaningless numbers
python scripts/run_backtest.py               # real data (needs data/jkp/, see below)
```
Results are written to `outputs/results.csv`.

## Data (not included; pull the same public sources)
- **Ken French** market excess return: downloaded automatically by `src/data.py`.
- **JKP factors** (jkpfactors.com): download USA, all factors, monthly, value-weighted
  capped, and place the CSV in `data/jkp/`. Check that column names match `load_jkp`.

## Design choices
- Predictors are lagged one month (`X.shift(1)`) so a forecast for month t uses only data before t.
- Expanding window, 240-month burn-in, as in the paper's equity application.
- Hyperparameters are fixed in advance (paper: A_xi=2, B_xi=5, other variance priors 0.01);
  nothing is tuned on the evaluation sample.

## Known limitations
- Data download paths were not tested in the build environment (no outbound access to those hosts).
- Factor set differs from the paper's if JKP has updated since 2023.
