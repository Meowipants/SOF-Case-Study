# Dynamic BG Market Forecasting

## What this project does

This is a partial replication and rolling-window extension of Bernardi, Bianchi,
and Bianco's Dynamic Bernoulli-Gaussian (Dynamic BG) approach to forecasting U.S.
market excess returns. It uses 153 Jensen, Kelly, and Pedersen (JKP) predictors
and market excess-return data from Kenneth French's Data Library.

Dynamic BG lets a predictor become relevant or irrelevant through time instead of
assuming every predictor always matters.

## Main results

Lower relative MSFE is better. A value below 1.00 means lower squared forecast
error than the historical-average benchmark.

| Design | Model | Relative MSFE | OOS R² | DM p-value | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| Part One: expanding monthly window | Ridge | 1.0340 | -0.0340 | 0.688 | Worse than the historical average |
| Part One: expanding monthly window | Dynamic BG | 0.9998 | 0.0002 | 0.400 | Essentially tied with the historical average |
| Part Two: 504-day rolling window, 21-day step | Ridge | 0.9837 | 0.0163 | 0.757 | 1.6% lower squared error |
| Part Two: 504-day rolling window, 21-day step | Dynamic BG | 0.8038 | 0.1962 | 0.186 | 19.6% lower squared error; not significant at 5% |

The rolling Dynamic BG result is promising but not proven. The 21-day step
produced 627 out-of-sample forecasts. This is a point-forecast comparison, not a
continuous daily trading strategy or evidence of guaranteed alpha.

### How MSFE is calculated

For every out-of-sample forecast date, the model's error is the realized market
excess return minus its forecast. The mean squared forecast error (MSFE) averages
those errors after squaring them:

$$
\mathrm{MSFE}_{\mathrm{model}}=\frac{1}{T}\sum_{t=1}^{T}(y_t-\widehat{y}_{\mathrm{model},t})^2
$$

The reported relative MSFE divides a model's MSFE by the historical-average
benchmark's MSFE:

$$
\mathrm{Relative\ MSFE}_{\mathrm{model}}=\frac{\mathrm{MSFE}_{\mathrm{model}}}{\mathrm{MSFE}_{\mathrm{historical\ average}}}
$$

A relative MSFE below 1.00 is better than the benchmark. For example, Dynamic
BG's rolling value of 0.8038 means its average squared forecast error was 80.38%
of the historical-average model's error, or about 19.6% lower.

## How it works

1. Uses predictor values from the prior period to forecast the next market return.
2. Gives each predictor an estimated inclusion probability between zero and one.
3. Lets its estimated effect size change over time.
4. Produces an out-of-sample forecast that is compared with the later realized return.

$$
y_t=\sum_{j=1}^{153}x_{j,t-1}\beta_{j,t}+\epsilon_t
$$

$$
\beta_{j,t}=b_{j,t}\gamma_{j,t}, \qquad b_{j,t}=b_{j,t-1}+v_{j,t}
$$

Here, $b_{j,t}$ is the estimated size and direction of a predictor's effect;
$\gamma_{j,t}$ is its on/off inclusion indicator. The model uses CAVI, a
fast variational approximation, to estimate these values.

## Dynamic BG versus Ridge

Both models use the same 153 predictors, but they treat their importance very
differently.

**Ridge regression** keeps all 153 predictors in the forecast. It gives each one
a single fixed amount of influence during the current training window. Ridge also
pushes every influence closer to zero, so one noisy predictor cannot dominate the
forecast. It does not decide that a factor is fully off, and it does not let that
factor's influence change inside the training window.

**Dynamic BG** is more flexible. It can estimate that a predictor matters in one
period but not another, and it lets the predictor's estimated influence move as
market conditions change. That flexibility can help if relationships genuinely
change over time, but it also makes Dynamic BG slower and more complicated to fit.

In short: Ridge is a simpler model that uses every factor cautiously. Dynamic BG
tries to learn which factors are useful right now and how their effects are
changing.

## Actual rolling-backtest visuals

The chart below shows the factors that reached the highest posterior inclusion
probabilities during the Part Two rolling backtest. These lines are estimated
probabilities of factor relevance, not realized stock returns.

![Top Dynamic BG factor inclusion paths](docs/figures/jkp_daily_rolling_top_factor_paths.png)

The [full 153-factor switchboard](docs/figures/jkp_daily_rolling_switchboard.png)
is also available. It is sorted by each factor's highest observed inclusion
probability and is intended as a detailed diagnostic rather than a trading signal.

## Run the project

First install the packages:

```powershell
pip install -r requirements.txt
```

### Part One — monthly expanding-window replication

Download the JKP **USA / all factors / monthly / value-weighted** CSV and place it
inside `data/jkp/`. Then run:

```powershell
python scripts/run_backtest.py
```

This reproduces the project's paper-style monthly expanding-window comparison of
the historical mean, Ridge, and Dynamic BG. Results are saved to
`outputs/results.csv`.

### Part Two — daily-data rolling-window extension

Download the JKP **USA / all factors / daily / value-weighted** CSV and place it
inside `data/jkp_daily/`. Then run:

```powershell
python scripts/run_daily_backtest.py --window 504 --step 21
```

This uses daily data and a 504-trading-day training window, but refits and
evaluates the model every 21 trading days. It is not a forecast-every-day run.
Results are written to `outputs/jkp_daily_backtest_results.csv` and related
forecast and inclusion-probability files.

### Plot all 153 Part Two predictor paths

After completing Part Two, run:

```powershell
python scripts/plot_all_rolling_predictors.py
```

This reads the saved Part Two results and draws all 153 inclusion-probability
paths. It does not refit the model.

## Data

Raw data are intentionally not included in this repository. The Ken French market
data are downloaded by the project data loader.

## Important limits

- The public JKP data vintage and the project alignment differ from the paper's
  archived sample, so Part One is not an exact numerical replication.
- A 504-trading-day rolling window and 21-trading-day refit interval were chosen
  for computational feasibility.
- Daily returns are difficult to predict; the Dynamic BG Part Two improvement has
  a Diebold-Mariano p-value of 0.186 and is not significant at the 5% level.
- This project does not test a fully daily cost-aware trading strategy, turnover,
  drawdowns, or Sharpe ratios.
- Dynamic BG had weaker density/log-score performance than Ridge in the rolling
  evaluation, despite stronger point-forecast accuracy.
