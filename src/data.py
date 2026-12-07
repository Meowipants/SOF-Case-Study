"""Data loading. Raw data is NOT committed (see .gitignore); pull it with the steps in README.

Target:  one-month-ahead excess return on the aggregate US market (Ken French Mkt-RF).
Predictors: long-short characteristic-managed factor returns (JKP), lagged one month.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np
import requests

# Resolve data relative to the repository rather than the caller's current
# working directory. This makes `python scripts/run_backtest.py` reliable when
# launched from an IDE or another folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_CSV.zip")
FF_DAILY_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                "F-F_Research_Data_Factors_daily_CSV.zip")


def load_ff_market(cache=DATA_DIR / "ff_factors.csv") -> pd.Series:
    """Monthly Mkt-RF in decimal units, indexed by month-end."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(FF_URL, timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            raw = z.read(z.namelist()[0]).decode("latin-1")
        lines = raw.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip().startswith("Mkt-RF") or ",Mkt-RF" in l)
        rows = []
        for l in lines[start + 1:]:
            p = [x.strip() for x in l.split(",")]
            if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 6:
                break  # annual block / footer begins
            rows.append(p[:5])
        df = pd.DataFrame(rows, columns=["ym", "mkt_rf", "smb", "hml", "rf"])
        df.to_csv(cache, index=False)
    df = pd.read_csv(cache, dtype={"ym": str})
    df.index = pd.to_datetime(df["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
    return (df["mkt_rf"].astype(float) / 100).rename("mkt_rf")


def load_ff_market_daily(cache=DATA_DIR / "ff_factors_daily.csv") -> pd.Series:
    """Daily Ken French Mkt-RF in decimal units, indexed by trading date."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(FF_DAILY_URL, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            raw = z.read(z.namelist()[0]).decode("latin-1")
        lines = raw.splitlines()
        start = next(i for i, line in enumerate(lines) if "Mkt-RF" in line)
        rows = []
        for line in lines[start + 1:]:
            values = [x.strip() for x in line.split(",")]
            if len(values) < 5 or not values[0].isdigit() or len(values[0]) != 8:
                break
            rows.append(values[:5])
        pd.DataFrame(rows, columns=["ymd", "mkt_rf", "smb", "hml", "rf"]).to_csv(cache, index=False)
    df = pd.read_csv(cache, dtype={"ymd": str})
    df.index = pd.to_datetime(df["ymd"], format="%Y%m%d")
    return (df["mkt_rf"].astype(float) / 100).rename("mkt_rf")


def load_jkp(path=DATA_DIR / "jkp") -> pd.DataFrame:
    """Wide DataFrame (month-end x factor) of long-short factor returns, decimal units.

    Download manually from jkpfactors.com (USA, all factors, monthly, value-weighted
    capped) and put the CSV in data/jkp/. Expects the long format with columns
    `name`, `date`, `ret` (extra columns such as location/freq/weighting are ignored).
    VERIFY column names against your download; adjust here if they differ.
    """
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No CSV found in {path}. See README, 'Data' section.")
    df = pd.concat(pd.read_csv(f) for f in files)
    df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
    wide = df.pivot_table(index="date", columns="name", values="ret")
    if wide.abs().max().max() > 5:  # looks like percent, not decimal
        wide = wide / 100
    return wide.sort_index()


def load_jkp_daily(path=DATA_DIR / "jkp_daily") -> pd.DataFrame:
    """Daily USA JKP all-factor returns, kept outside Git.

    JKP serves daily archives through its interactive download page rather
    than a stable public file URL. Download its daily all-factors CSV manually
    and save it in ``data/jkp_daily/``.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    files = sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            "No daily JKP CSV found. On jkpfactors.com/data choose Factor Returns, "
            "United States, All 13 Themes, Daily, Capped Value Weighted; then unzip "
            "the download and put its CSV in data/jkp_daily/."
        )
    candidates = []
    for file in files:
        frame = pd.read_csv(file)
        if not {"date", "name", "ret"}.issubset(frame.columns):
            continue
        # A one-column market download is valid JKP data but not the requested
        # 153-factor panel.  Do not silently treat it as an all-factor file.
        if frame["name"].nunique() >= 100:
            candidates.append(frame)
    if not candidates:
        raise FileNotFoundError(
            "No JKP daily all-factor CSV found (need at least 100 distinct names). "
            "The current file is likely the one-column Market download; select "
            "All 153 Factors on jkpfactors.com/data and place that CSV here."
        )
    df = pd.concat(candidates)
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot_table(index="date", columns="name", values="ret")
    if wide.abs().max().max() > 5:
        wide = wide / 100
    return wide.sort_index()


def build_dataset(min_obs_frac=1.0, start="1971-11-30", end="2021-12-31"):
    """Build the paper-window dataset with strictly lagged predictors.

    The current JKP all-factors download has all 153 series available from
    November 1971. Restricting before screening missingness preserves that
    cross-section; screening the entire 1926--present history would retain
    only 45 factors. Pass ``start=None`` and/or ``end=None`` to use a
    different evaluation window explicitly.
    """
    y = load_ff_market()
    F = load_jkp()
    if start is not None:
        F = F.loc[pd.Timestamp(start):]
    if end is not None:
        F = F.loc[:pd.Timestamp(end)]
    F = F.loc[:, F.notna().mean() >= min_obs_frac]
    # PAPER TIMING: row t of X contains x_(t-1), never x_t.  This prevents
    # look-ahead bias: a forecast cannot use the return it is trying to predict.
    X = F.shift(1)
    df = pd.concat([y, X], axis=1, join="inner").dropna()
    return df["mkt_rf"], df.drop(columns="mkt_rf")


def build_daily_dataset(min_obs_frac=1.0, start=None, end=None, screen_days=510):
    """Daily one-trading-day-ahead market-return dataset for an explicit extension.

    This is not the paper's quarterly-inflation application.  Both the target
    and JKP predictors are daily, and predictors are lagged one trading day.
    """
    y = load_ff_market_daily()
    factors = load_jkp_daily()
    if start is not None:
        factors = factors.loc[pd.Timestamp(start):]
    if end is not None:
        factors = factors.loc[:pd.Timestamp(end)]
    # Daily JKP factors have different historical start dates.  Screening over
    # the entire 1926-present panel would retain only two old characteristics.
    # Instead, screen for complete availability over the recent window that the
    # daily diagnostic will actually fit (with a small lag buffer).
    common_dates = y.index.intersection(factors.index)
    if len(common_dates) < screen_days:
        raise ValueError(f"Need at least {screen_days} overlapping daily observations.")
    recent = common_dates[-screen_days:]
    factors = factors.loc[common_dates]
    keep = factors.loc[recent].notna().mean() >= min_obs_frac
    factors = factors.loc[:, keep]
    df = pd.concat([y.loc[common_dates], factors.shift(1)], axis=1).dropna()
    return df["mkt_rf"], df.drop(columns="mkt_rf")


def build_daily_backtest_dataset():
    """Longest trailing daily period in which all 153 JKP factors are observed.

    A daily state-space model should not silently bridge missing observations.
    This therefore finds the latest uninterrupted complete panel and reports
    only that defensible evaluation span.
    """
    y = load_ff_market_daily()
    factors = load_jkp_daily()
    dates = y.index.intersection(factors.index)
    panel = pd.concat([y.loc[dates], factors.loc[dates]], axis=1)
    # Keep only a continuous block where *every* factor exists.  Filling a
    # missing factor with zero would falsely tell the model that it was "off".
    complete = panel.notna().all(axis=1).to_numpy()
    breaks = np.flatnonzero(~complete)
    start_at = int(breaks[-1] + 1) if len(breaks) else 0
    panel = panel.iloc[start_at:]
    # The time-t forecast uses factor returns known through t-1.
    panel.loc[:, factors.columns] = panel.loc[:, factors.columns].shift(1)
    panel = panel.dropna()
    return panel["mkt_rf"], panel.drop(columns="mkt_rf")
