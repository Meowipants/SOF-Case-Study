"""Data loading. Raw data is NOT committed (see .gitignore); pull it with the steps in README.

Target:  one-month-ahead excess return on the aggregate US market (Ken French Mkt-RF).
Predictors: long-short characteristic-managed factor returns (JKP), lagged one month.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path("data")
FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_CSV.zip")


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


def build_dataset(min_obs_frac=0.9):
    """Aligned (y, X) where X at row t holds factor returns at t-1 (the paper's x_{t-1})."""
    y = load_ff_market()
    F = load_jkp()
    F = F.loc[:, F.notna().mean() >= min_obs_frac]
    X = F.shift(1)  # lag: only information known before month t
    df = pd.concat([y, X], axis=1, join="inner").dropna()
    return df["mkt_rf"], df.drop(columns="mkt_rf")
