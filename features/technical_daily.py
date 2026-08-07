"""
features/technical_daily.py

General-purpose daily feature engineering utilities for equity prediction projects.

Design goals
-----------
- Work with *any* ticker as long as you provide its close-price column name.
- Optional market benchmark (e.g., SPY) for relative-strength / correlation features.
- Pure functions, no hard-coded file paths.
- Safe numeric conversion and time sorting.

Typical usage
-------------
from features.technical_daily import read_daily_merged_csv, add_price_returns, build_daily_technical_features

df = read_daily_merged_csv("data/raw/final_merged_data_with_stocks.csv")
df = add_price_returns(df, tickers={"NVDA": "NVDA_CLOSE", "SPY": "SPY"})
feat = build_daily_technical_features(df, ticker="NVDA", benchmark="SPY")
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def read_daily_merged_csv(
    csv_path: str,
    date_col: str = "Date",
    sort_index: bool = True,
) -> pd.DataFrame:
    """Read a merged daily dataset with a DatetimeIndex and numeric columns where possible."""
    df = pd.read_csv(csv_path)
    if date_col not in df.columns:
        raise ValueError(
            f"Expected date column '{date_col}' in {csv_path}. "
            f"Found columns (first 30): {list(df.columns)[:30]}"
        )

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)

    # Convert everything possible to numeric (coerce errors to NaN)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if sort_index:
        df = df.sort_index()

    return df


def add_price_returns(
    df: pd.DataFrame,
    tickers: Dict[str, str],
    return_suffix: str = "_return",
) -> pd.DataFrame:
    """
    Adds daily percent-change returns for provided (ticker -> close_price_col) mappings.

    Parameters
    ----------
    df : pd.DataFrame
        Daily data (DatetimeIndex).
    tickers : dict
        Mapping like {"NVDA": "NVDA_CLOSE", "SPY": "SPY", "AAPL": "AAPL_CLOSE"}.
    return_suffix : str
        Return column name suffix. "NVDA" -> "NVDA_return" if suffix="_return".

    Returns
    -------
    pd.DataFrame
        Copy with added return columns (only for columns that exist).
    """
    out = df.copy()
    for tkr, price_col in tickers.items():
        if price_col not in out.columns:
            continue
        out[f"{tkr}{return_suffix}"] = out[price_col].pct_change()
    return out


def _rolling_sharpe(ret: pd.Series, window: int) -> pd.Series:
    mu = ret.rolling(window).mean()
    sig = ret.rolling(window).std()
    return mu / sig.replace(0.0, np.nan)


def _rsi_from_returns(ret: pd.Series, window: int = 14) -> pd.Series:
    up = ret.clip(lower=0.0)
    down = (-ret).clip(lower=0.0)
    roll_up = up.rolling(window).mean()
    roll_down = down.rolling(window).mean()
    rs = roll_up / roll_down.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_daily_technical_features(
    df: pd.DataFrame,
    ticker: str,
    benchmark: Optional[str] = None,
    return_suffix: str = "_return",
    windows: Sequence[int] = (10, 20),
    vol_windows: Sequence[int] = (10, 20),
    rsi_windows: Sequence[int] = (14, 30),
    prefix: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build a compact set of daily technical/momentum features for `ticker`.

    Requirements
    ------------
    - df must contain `{ticker}{return_suffix}` (e.g., "NVDA_return").
      Create it via `add_price_returns(...)`.

    Optional
    --------
    - If `benchmark` is provided and df contains `{benchmark}{return_suffix}`,
      compute rolling correlation and relative strength vs benchmark.

    Returns
    -------
    pd.DataFrame
        Copy of df with new engineered feature columns appended.

    Notes
    -----
    Feature names are prefixed by:
      - `prefix` if provided,
      - else `ticker` (e.g., "NVDA_return_MA_10").
    """
    ret_col = f"{ticker}{return_suffix}"
    if ret_col not in df.columns:
        raise ValueError(
            f"Missing return column '{ret_col}'. "
            f"Call add_price_returns(df, {{'{ticker}': '<close_col>'}}) first, "
            f"or provide '{ret_col}' in df."
        )

    out = df.copy()
    r = out[ret_col]
    pfx = prefix if prefix is not None else ticker

    for w in windows:
        out[f"{pfx}_return_MA_{w}"] = r.rolling(w).mean()

    for w in windows:
        out[f"{pfx}_momentum_{w}"] = (1.0 + r).rolling(w).apply(np.prod, raw=True) - 1.0
        out[f"{pfx}_cumret_{w}"] = (1.0 + r).rolling(w).apply(np.prod, raw=True) - 1.0

    for w in vol_windows:
        out[f"{pfx}_vol_{w}"] = r.rolling(w).std()
        out[f"{pfx}_sharpe_{w}"] = _rolling_sharpe(r, w)

    for w in rsi_windows:
        out[f"{pfx}_RSI_{w}"] = _rsi_from_returns(r, window=w)

    for w in windows:
        ma = r.rolling(w).mean()
        out[f"{pfx}_trend_{w}"] = ma.diff()

    for w in windows:
        out[f"{pfx}_up_ratio_{w}"] = (r > 0).rolling(w).mean()

    if benchmark is not None:
        bench_ret_col = f"{benchmark}{return_suffix}"
        if bench_ret_col in out.columns:
            br = out[bench_ret_col]
            for w in windows:
                out[f"{pfx}_corr_{benchmark}_{w}"] = r.rolling(w).corr(br)
                num = (1.0 + r).rolling(w).apply(np.prod, raw=True)
                den = (1.0 + br).rolling(w).apply(np.prod, raw=True)
                out[f"{pfx}_rel_strength_{benchmark}_{w}"] = (num / den) - 1.0

    return out
