# main.py
"""
Main entry point to prepare datasets for the project.

What it produces (in data/processed/):
- monthly_data_<TICKER>.csv
- daily_windows_<window>_X.npy
- daily_windows_<window>_y.npy
- daily_windows_<window>_dates.npy
- daily_windows_<window>_features.csv
- daily_windows_<window>_flat.npy  (flattened representation)

Assumptions:
- data/raw/final_merged_data_with_stocks.csv exists
- data/raw/<ticker>.us.txt exists (Stooq-style) OR you provide a generic price/volume CSV option (later)
- Your package-style imports work if you run from project root:
    python main.py --ticker NVDA --close-col NVDA_CLOSE --benchmark SPY
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
from pathlib import Path

import os
from pathlib import Path

# Get current directory
current_dir = Path(os.getcwd())

# If we're in experiments subfolder, go up one level to project root
if current_dir.name == 'experiments':
    project_root = current_dir.parent
    os.chdir(project_root)
    print(f"Changed directory to: {os.getcwd()}")
else:
    project_root = current_dir
    print(f"Already in project root: {os.getcwd()}")


from features.technical_daily import (
    read_daily_merged_csv,
    add_price_returns,
    build_daily_technical_features,
)
from features.technical_monthly import (
    read_stooq_txt,
    build_monthly_dataset_with_ticker,
)
from windows.build_daily_windows import (
    build_daily_windows_for_monthly_target,
    save_windows_npy,
)
from windows.flatten_windows import flatten_windows


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, required=True, help="Target ticker, e.g. NVDA, AAPL")
    parser.add_argument("--close-col", type=str, required=True, help="Close column in merged CSV, e.g. NVDA_CLOSE")
    parser.add_argument("--benchmark", type=str, default="SPY", help="Benchmark price column in merged CSV, e.g. SPY")
    parser.add_argument("--window", type=int, default=22, help="Daily window length (trading days)")
    parser.add_argument(
        "--raw-csv",
        type=str,
        default="data/raw/final_merged_data_with_stocks.csv",
        help="Path to merged daily CSV",
    )
    parser.add_argument(
        "--raw-stooq-txt",
        type=str,
        default=None,
        help="Path to Stooq txt for ticker. Default: data/raw/<ticker>.us.txt",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Output directory for processed files",
    )
    parser.add_argument(
        "--drop-cols-monthly",
        type=str,
        nargs="*",
        default=[],
        help="Columns to drop before resampling daily merged data to monthly",
    )
    parser.add_argument(
        "--include-daily-technicals",
        action="store_true",
        help="If set, append ticker daily technical features to daily predictors before windowing",
    )
    parser.add_argument(
        "--daily-predictor-drop",
        type=str,
        nargs="*",
        default=[],
        help="Columns to drop from daily predictors before windowing (after any feature engineering).",
    )

    args = parser.parse_args()

    ticker = args.ticker.upper()
    close_col = args.close_col
    benchmark_price_col = args.benchmark  # in merged CSV, benchmark is typically price-level "SPY"

    raw_csv = Path(args.raw_csv)
    processed_dir = Path(args.processed_dir)
    raw_dir = raw_csv.parent
    stooq_path = Path(args.raw_stooq_txt) if args.raw_stooq_txt else (raw_dir / f"{ticker.lower()}.us.txt")

    ensure_dirs(processed_dir)

    # -----------------------------
    # 1) Read daily merged dataset
    # -----------------------------
    daily = read_daily_merged_csv(str(raw_csv))

    # Add daily returns for ticker and benchmark (if available)
    # tickers mapping expects price column names
    daily = add_price_returns(
        daily,
        tickers={
            ticker: close_col,
            benchmark_price_col: benchmark_price_col,
        },
    )

    # Optionally add daily technical features for the target ticker
    if args.include_daily_technicals:
        daily = build_daily_technical_features(
            daily,
            ticker=ticker,
            benchmark=benchmark_price_col,
        )

    # Build daily predictors X (exclude the ticker close/benchmark price levels if you want)
    daily_X = daily.copy()

    # Drop user-specified columns from daily predictors
    for c in args.daily_predictor_drop:
        if c in daily_X.columns:
            daily_X = daily_X.drop(columns=[c])

    # Common sense drop: don't include the target close column itself unless you explicitly want it
    # (still OK if you keep it; just be consistent)
    # We'll keep it dropped by default here.
    if close_col in daily_X.columns:
        daily_X = daily_X.drop(columns=[close_col])

    # Also drop benchmark price level (keep benchmark return features if you created them)
    if benchmark_price_col in daily_X.columns:
        daily_X = daily_X.drop(columns=[benchmark_price_col])

    # -----------------------------
    # 2) Create monthly dataset with ticker monthly technicals
    # -----------------------------
    if not stooq_path.exists():
        raise FileNotFoundError(
            f"Could not find ticker file for {ticker}: {stooq_path}. "
            f"Provide --raw-stooq-txt or place it in data/raw/ as {ticker.lower()}.us.txt"
        )

    ticker_daily = read_stooq_txt(str(stooq_path), ticker=ticker)

    monthly = build_monthly_dataset_with_ticker(
        daily_merged=daily,
        ticker_daily=ticker_daily,
        ticker=ticker,
        drop_cols=args.drop_cols_monthly,
    )

    monthly_out = processed_dir / f"monthly_data_{ticker}.csv"
    monthly.to_csv(monthly_out)

    # -----------------------------
    # 3) Build daily windows to predict next-month ticker return
    # -----------------------------
    # Use ticker close series from merged CSV to define the monthly target
    if close_col not in daily.columns:
        raise ValueError(f"close-col '{close_col}' not found in merged daily CSV columns.")
    price_series = daily[close_col]
    price_series.index = pd.to_datetime(price_series.index)
    monthly_target = price_series.resample('MS').first().pct_change()

    result = build_daily_windows_for_monthly_target(
        daily_df=daily_X,
        monthly_target=monthly_target,
        window_size=args.window,
        shift_target_by=-1,  # next-month return
    )
    X_windows = result.X
    y = result.y
    y_dates = result.dates
    feature_names = result.feature_names

    out_prefix = processed_dir / f"daily_windows_{args.window}d"
    save_windows_npy(
        X_windows=X_windows,
        y=y,
        y_dates=y_dates,
        feature_names=feature_names,
        out_prefix=str(out_prefix),
    )

    # Also save a flattened representation (main method)
    X_flat = flatten_windows(X_windows, order="C")
    np.save(str(processed_dir / f"daily_windows_{args.window}d_flat.npy"), X_flat)

    # Optional: small manifest for convenience
    manifest = {
        "ticker": ticker,
        "close_col": close_col,
        "benchmark": benchmark_price_col,
        "window": args.window,
        "n_samples": int(X_windows.shape[0]),
        "n_features": int(X_windows.shape[2]),
        "processed_files": {
            "monthly_csv": str(monthly_out),
            "windows_X": str(out_prefix) + "_X.npy",
            "windows_y": str(out_prefix) + "_y.npy",
            "windows_dates": str(out_prefix) + "_dates.npy",
            "windows_features": str(out_prefix) + "_features.csv",
            "windows_flat": str(processed_dir / f"daily_windows_{args.window}d_flat.npy"),
        },
    }
    pd.Series(manifest).to_json(processed_dir / "manifest.json", indent=2)

    print("✅ Dataset preparation complete.")
    print(f"- Monthly dataset: {monthly_out}")
    print(f"- Daily windows prefix: {out_prefix}")
    print(f"- Flattened windows: {processed_dir / f'daily_windows_{args.window}d_flat.npy'}")
    print(f"- Manifest: {processed_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
