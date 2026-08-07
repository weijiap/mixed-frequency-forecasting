"""
features/technical_monthly.py

General-purpose monthly feature engineering utilities.

Supports any ticker if you provide its daily price/volume series.
Includes helper readers for Stooq-style TXT or generic CSV.

Outputs a monthly dataset (month-start, first observation) with:
- monthly close, monthly volume
- rolling MA regimes (1/3/6)
- volume signals vs MA(3/6)
- monthly return

Also provides a merge helper: resample daily macro/factor data to monthly and
join with ticker monthly technicals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StooqCols:
    date: str = "<DATE>"
    close: str = "<CLOSE>"
    vol: str = "<VOL>"


def resample_to_month_start_first(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily data to month-start (MS) taking the first observation in each month."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Expected DatetimeIndex.")
    return df.resample("MS").first()


def read_stooq_txt(path: str, ticker: str, cols: StooqCols = StooqCols()) -> pd.DataFrame:
    """
    Read a Stooq-style txt file with columns like <DATE>, <CLOSE>, <VOL>.
    Returns daily df indexed by date with standardized columns:
      {ticker}_CLOSE, {ticker}_VOL
    """
    df = pd.read_csv(path)
    for required in (cols.date, cols.close, cols.vol):
        if required not in df.columns:
            raise ValueError(f"Missing column {required} in {path}. Found: {df.columns.tolist()}")

    df[cols.date] = pd.to_datetime(df[cols.date])
    df = df.set_index(cols.date).sort_index()

    close = pd.to_numeric(df[cols.close], errors="coerce")
    vol = pd.to_numeric(df[cols.vol], errors="coerce")

    return pd.DataFrame(
        {f"{ticker}_CLOSE": close, f"{ticker}_VOL": vol},
        index=df.index,
    )


def read_generic_price_volume_csv(
    path: str,
    date_col: str,
    close_col: str,
    vol_col: Optional[str] = None,
    ticker: str = "TICKER",
) -> pd.DataFrame:
    """
    Read a generic CSV and return daily df indexed by date with standardized columns:
      {ticker}_CLOSE and optionally {ticker}_VOL.
    """
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"Missing date_col={date_col} in {path}.")
    if close_col not in df.columns:
        raise ValueError(f"Missing close_col={close_col} in {path}.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    out = pd.DataFrame(index=df.index)
    out[f"{ticker}_CLOSE"] = pd.to_numeric(df[close_col], errors="coerce")
    if vol_col is not None:
        if vol_col not in df.columns:
            raise ValueError(f"Missing vol_col={vol_col} in {path}.")
        out[f"{ticker}_VOL"] = pd.to_numeric(df[vol_col], errors="coerce")
    return out


def build_ticker_monthly_technicals(
    ticker_daily: pd.DataFrame,
    ticker: str,
    price_col: Optional[str] = None,
    vol_col: Optional[str] = None,
    ma_windows: Tuple[int, int, int] = (1, 3, 6),
) -> pd.DataFrame:
    """
    Build monthly technical indicators for a ticker.
    """
    if price_col is None:
        price_col = f"{ticker}_CLOSE"
    if vol_col is None:
        vol_col = f"{ticker}_VOL"

    if price_col not in ticker_daily.columns:
        raise ValueError(f"Missing price column {price_col}.")
    if vol_col not in ticker_daily.columns:
        td = ticker_daily.copy()
        td[vol_col] = np.nan
        ticker_daily = td

    m = resample_to_month_start_first(ticker_daily[[price_col, vol_col]].copy())

    w1, w3, w6 = ma_windows
    m[f"{ticker}_MA_{w1}"] = m[price_col].rolling(w1).mean()
    m[f"{ticker}_MA_{w3}"] = m[price_col].rolling(w3).mean()
    m[f"{ticker}_MA_{w6}"] = m[price_col].rolling(w6).mean()

    m[f"{ticker}_MA_{w1}_{w3}"] = (m[f"{ticker}_MA_{w1}"] > m[f"{ticker}_MA_{w3}"]).astype(float)
    m[f"{ticker}_MA_{w3}_{w6}"] = (m[f"{ticker}_MA_{w3}"] > m[f"{ticker}_MA_{w6}"]).astype(float)
    m[f"{ticker}_MA_{w1}_{w6}"] = (m[f"{ticker}_MA_{w1}"] > m[f"{ticker}_MA_{w6}"]).astype(float)

    m[f"{ticker}_VOL_MA_{w3}"] = m[vol_col].rolling(w3).mean()
    m[f"{ticker}_VOL_MA_{w6}"] = m[vol_col].rolling(w6).mean()
    m[f"{ticker}_VOL_{w1}_{w3}"] = (m[vol_col] > m[f"{ticker}_VOL_MA_{w3}"]).astype(float)
    m[f"{ticker}_VOL_{w1}_{w6}"] = (m[vol_col] > m[f"{ticker}_VOL_MA_{w6}"]).astype(float)

    m[f"{ticker}_monthly_return"] = m[price_col].pct_change()

    return m


def build_monthly_dataset_with_ticker(
    daily_merged: pd.DataFrame,
    ticker_daily: pd.DataFrame,
    ticker: str,
    drop_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Resample daily_merged to month-start-first and join with ticker monthly technicals.
    """
    if drop_cols is None:
        drop_cols = []

    monthly_factors = daily_merged.copy()
    for c in drop_cols:
        if c in monthly_factors.columns:
            monthly_factors = monthly_factors.drop(columns=[c])
    monthly_factors = resample_to_month_start_first(monthly_factors)
    
    # Normalize index to date only (no time component)
    monthly_factors.index = pd.to_datetime(monthly_factors.index).normalize()

    ticker_monthly = build_ticker_monthly_technicals(ticker_daily, ticker=ticker)
    
    # Normalize index to date only (no time component)
    ticker_monthly.index = pd.to_datetime(ticker_monthly.index).normalize()

    # Drop overlapping columns from monthly_factors before join (keep ticker_monthly version)
    overlap_cols = monthly_factors.columns.intersection(ticker_monthly.columns)
    if len(overlap_cols) > 0:
        monthly_factors = monthly_factors.drop(columns=overlap_cols)

    # Debug: print date ranges
    print(f"monthly_factors date range: {monthly_factors.index.min()} to {monthly_factors.index.max()} ({len(monthly_factors)} rows)")
    print(f"ticker_monthly date range: {ticker_monthly.index.min()} to {ticker_monthly.index.max()} ({len(ticker_monthly)} rows)")
    
    result = monthly_factors.join(ticker_monthly, how="inner")
    print(f"Joined result: {len(result)} rows")
    
    return result
