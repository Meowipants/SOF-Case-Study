"""Honest forecast-direction and long/cash strategy diagnostics.

This is a Part Two extension, not part of Bernardi, Bianchi and Bianco's
original forecast-evaluation exercise.  The input return is already market
*excess* return, so holding cash has an excess return of zero.
"""
import numpy as np
import pandas as pd


def signal_diagnostics(y: pd.Series, forecast_mean: pd.Series) -> pd.Series:
    """Evaluate a long-if-positive signal without calling it a portfolio return.

    This is valid even when forecast dates are sampled (for example, every 21
    trading days).  It reports whether the forecast gets the sign right and
    whether taking only positive forecasts would have selected better days.
    """
    y, forecast_mean = y.align(forecast_mean, join="inner")
    position = (forecast_mean > 0).astype(int)
    realized_positive = y > 0
    long = position == 1
    return pd.Series({
        "forecast_dates": len(y),
        "long_signal_share": long.mean(),
        "directional_accuracy": (long == realized_positive).mean(),
        "positive_return_rate_when_long": realized_positive[long].mean() if long.any() else np.nan,
        "mean_excess_return_when_long": y[long].mean() if long.any() else np.nan,
        "mean_excess_return_when_cash": y[~long].mean() if (~long).any() else np.nan,
    })


def daily_long_cash_backtest(y: pd.Series, forecast_mean: pd.Series, cost_bps=5.0):
    """Run a daily, next-period, long-market-or-cash strategy.

    The strategy holds the market only when the forecasted next-day excess
    return is positive.  A cost is charged whenever the position changes.
    This function must receive forecasts for consecutive trading dates; it
    raises an error instead of presenting sparse 21-day forecasts as a real
    continuously invested portfolio.
    """
    y, forecast_mean = y.align(forecast_mean, join="inner")
    if len(y) < 2:
        raise ValueError("Need at least two consecutive daily forecasts.")
    gaps = pd.Series(y.index).diff().dt.days.dropna()
    if gaps.max() > 5:  # weekends/holidays are fine; a long gap means sampling.
        raise ValueError("Portfolio results require daily consecutive forecasts; use signal_diagnostics for sampled runs.")

    position = (forecast_mean > 0).astype(float)
    # A 0→1 change is one buy; 1→0 is one sale.  Costs are in decimal return.
    turnover = position.diff().abs().fillna(position.iloc[0])
    costs = turnover * (cost_bps / 10_000.0)
    gross = position * y
    net = gross - costs
    wealth = (1.0 + net).cumprod()
    annual_return = wealth.iloc[-1] ** (252 / len(net)) - 1.0
    annual_vol = net.std(ddof=1) * np.sqrt(252)
    drawdown = wealth / wealth.cummax() - 1.0
    summary = pd.Series({
        "forecast_dates": len(net),
        "cost_bps_per_position_change": cost_bps,
        "long_signal_share": position.mean(),
        "directional_accuracy": ((position == 1) == (y > 0)).mean(),
        "annualized_net_excess_return": annual_return,
        "annualized_volatility": annual_vol,
        "sharpe_excess": annual_return / annual_vol if annual_vol > 0 else np.nan,
        "maximum_drawdown": drawdown.min(),
        "position_changes": turnover.sum(),
        "total_transaction_cost": costs.sum(),
    })
    detail = pd.DataFrame({"realized_excess_return": y, "forecast_mean": forecast_mean,
                           "position": position, "turnover": turnover, "cost": costs,
                           "net_excess_return": net, "wealth": wealth})
    return summary, detail


