"""Forecast evaluation, following the paper: relative MSFE, log-score difference, Diebold-Mariano."""
import numpy as np
from scipy import stats


def rel_msfe(y, f_model, f_bench):
    """MSFE(model)/MSFE(benchmark); < 1 means the model wins."""
    # The denominator is the recursive-mean benchmark.  Below one means the
    # candidate made smaller squared forecasting errors.
    return np.mean((y - f_model) ** 2) / np.mean((y - f_bench) ** 2)


def oos_r2(y, f_model, f_bench):
    return 1 - rel_msfe(y, f_model, f_bench)


def gauss_logscore(y, mu, sd):
    return stats.norm.logpdf(y, mu, sd)


def avg_logscore_diff(y, mu_m, sd_m, mu_b, sd_b):
    """Mean log score of model minus benchmark; > 0 means the model wins."""
    # This scores both accuracy and uncertainty: a narrow interval is penalized
    # if it is overconfident and misses the realized return badly.
    return np.mean(gauss_logscore(y, mu_m, sd_m) - gauss_logscore(y, mu_b, sd_b))


def diebold_mariano(loss_a, loss_b, h=1):
    """DM test on loss differentials d = loss_a - loss_b with Newey-West variance (lag h-1).
    Negative stat => A has lower loss. Returns (stat, two-sided p-value)."""
    # Test whether the average error gap is distinguishable from noise rather
    # than treating a small numerical difference as a real forecasting win.
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    var = dc @ dc / n
    for k in range(1, h):
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    stat = dbar / np.sqrt(var / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))
