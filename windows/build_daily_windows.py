"""windows.build_daily_windows

Build rolling daily windows aligned to a *monthly* target.

Why this exists
--------------
Many predictors are daily, but the target (e.g., stock return) is monthly.
For each month-start date M, we take the *previous* `window_size` trading days of
predictors (strictly before M) to form X_window(M) with shape (window_size, n_features).
The label y(M) is the *next month's* return (or any monthly target you define).

Outputs (default)
-----------------
Saved under data/processed with the prefix: daily_windows_{window_size}d

- daily_windows_{w}d_X.npy      float32 array, shape (n_samples, w, n_features)
- daily_windows_{w}d_y.npy      float32 array, shape (n_samples,)
- daily_windows_{w}d_dates.npy  datetime64[ns] array, shape (n_samples,)
- daily_windows_{w}d_feat.npy   object array of strings (feature names)

The experiments load X/y/dates with allow_pickle=False.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from pathlib import Path
# -------------------------
# Config helpers
# -------------------------

def project_root() -> Path:
    # windows/ is at project_root/windows/
    return Path(__file__).resolve().parents[1]


def load_config(cfg_path: Optional[Path] = None) -> dict:
    if cfg_path is None:
        cfg_path = project_root() / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# -------------------------
# Core logic
# -------------------------

@dataclass
class WindowedMonthlyDataset:
    X: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    feature_names: list[str]


def _to_float32_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort conversion to numeric float32 (handles comma strings)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == "object":
            out[c] = (
                out[c]
                .astype(str)
                .str.replace(",", "", regex=False)
                .replace({"nan": np.nan, "None": np.nan})
            )
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.astype("float32")


def build_daily_windows_for_monthly_target(
    daily_df: pd.DataFrame,
    monthly_target: pd.Series,
    window_size: int,
    *,
    require_full_window: bool = True,
    shift_target_by: int = -1,
) -> WindowedMonthlyDataset:
    """Create (X_window, y, dates) aligned to monthly targets.

    Parameters
    ----------
    daily_df:
        Daily predictors indexed by daily timestamps.
    monthly_target:
        Monthly target indexed by month start timestamps (freq MS recommended).
    window_size:
        Number of daily rows in each window.
    require_full_window:
        If True, only keep months with at least `window_size` prior daily rows.
    shift_target_by:
        Shift monthly_target by this many months before alignment.
        Default -1 uses next month's target as label (common in forecasting).

    Returns
    -------
    WindowedMonthlyDataset
    """
    if daily_df.index.tz is not None:
        daily_df = daily_df.tz_convert(None)
    if monthly_target.index.tz is not None:
        monthly_target = monthly_target.tz_convert(None)

    daily_df = daily_df.copy()
    daily_df.index = pd.to_datetime(daily_df.index).normalize()

    monthly_target = monthly_target.copy()
    monthly_target.index = pd.to_datetime(monthly_target.index).normalize()

    # Ensure MS index on monthly target
    if monthly_target.index.freq is None:
        # try to coerce to month-start by resampling if daily-ish
        if (monthly_target.index.to_series().diff().dropna().dt.days <= 31).all():
            monthly_target = monthly_target.resample("MS").first()

    # Shift target so that label is next month by default
    mt_shifted = monthly_target.shift(shift_target_by)

    # Convert predictors to numeric float32
    daily_df = _to_float32_frame(daily_df)
    feature_names = list(daily_df.columns)

    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    d_list: list[np.datetime64] = []

    for month_start in monthly_target.index:
        # predictors strictly before the month start
        valid = daily_df.loc[daily_df.index < month_start]
        if require_full_window and len(valid) < window_size:
            continue

        window = valid.tail(window_size)
        if require_full_window and len(window) != window_size:
            continue

        y_val = mt_shifted.get(month_start, np.nan)
        if pd.isna(y_val):
            continue

        X_list.append(window.to_numpy(dtype=np.float32, copy=True))
        y_list.append(float(y_val))
        d_list.append(np.datetime64(month_start.to_datetime64()))

    if not X_list:
        raise ValueError(
            "No windows were created. Check window_size, date alignment, and NaNs in target."
        )

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    dates = np.asarray(d_list, dtype="datetime64[ns]")

    return WindowedMonthlyDataset(X=X, y=y, dates=dates, feature_names=feature_names)


def save_daily_windows(
    ds: WindowedMonthlyDataset,
    out_prefix: Path,
    *,
    save_feature_names: bool = True,
) -> Tuple[Path, Path, Path]:
    """Save the dataset to the four expected .npy files."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    x_path = Path(str(out_prefix) + "_X.npy")
    y_path = Path(str(out_prefix) + "_y.npy")
    d_path = Path(str(out_prefix) + "_dates.npy")

    np.save(x_path, ds.X, allow_pickle=False)
    np.save(y_path, ds.y, allow_pickle=False)
    np.save(d_path, ds.dates, allow_pickle=False)

    if save_feature_names:
        f_path = Path(str(out_prefix) + "_feat.npy")
        np.save(f_path, np.asarray(ds.feature_names, dtype=object), allow_pickle=True)

    return x_path, y_path, d_path


def save_windows_npy(
    X_windows: np.ndarray,
    y: np.ndarray,
    y_dates: np.ndarray,
    feature_names: list[str],
    out_prefix: str,
) -> None:
    """
    Save windowed data to .npy files (wrapper for compatibility with quick_run.py).
    
    Parameters
    ----------
    X_windows : np.ndarray
        Shape (n_samples, window_size, n_features)
    y : np.ndarray
        Shape (n_samples,)
    y_dates : np.ndarray
        Shape (n_samples,) datetime64
    feature_names : list[str]
        Feature names
    out_prefix : str
        Path prefix for output files (e.g., "data/processed/daily_windows_22d")
    """
    prefix_path = Path(out_prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save main arrays
    np.save(str(prefix_path) + "_X.npy", X_windows.astype(np.float32), allow_pickle=False)
    np.save(str(prefix_path) + "_y.npy", y.astype(np.float32), allow_pickle=False)
    np.save(str(prefix_path) + "_dates.npy", y_dates.astype("datetime64[ns]"), allow_pickle=False)
    
    # Save feature names as CSV for readability
    feat_df = pd.DataFrame({"feature": feature_names})
    feat_df.to_csv(str(prefix_path) + "_features.csv", index=False)


# -------------------------
# Convenience wrapper used by quick_run
# -------------------------

def build_and_save_from_processed_inputs(
    *,
    ticker: str,
    close_col: str,
    window_size: int,
    cfg_path: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """Load *prepared* daily predictors + monthly target, build windows, save .npy files.

    Assumes you already have a processed daily dataframe available (typically built from
    your earlier pipeline) and a monthly target series.

    This function is conservative: it reads from the canonical processed file if present:
        data/processed/daily_features_{ticker}.csv
    Otherwise it falls back to the raw merged CSV and uses all numeric columns except the target.

    NOTE: If you already have a dedicated feature set, prefer providing it explicitly.
    """
    cfg = load_config(cfg_path)
    root = project_root()
    processed_dir = root / cfg["paths"]["processed_dir"]
    raw_dir = root / cfg["paths"]["raw_dir"]

    merged_path = raw_dir / cfg["paths"]["merged_csv"]
    daily_feat_path = processed_dir / f"daily_features_{ticker}.csv"

    if daily_feat_path.exists():
        daily_df = pd.read_csv(daily_feat_path, parse_dates=["Date"]).set_index("Date")
    else:
        all_df = pd.read_csv(merged_path, parse_dates=["Date"]).set_index("Date")
        # Use all numeric columns except close_col (target's price) and any non-numeric ones
        # We'll compute returns from close_col and drop close_col itself.
        if close_col not in all_df.columns:
            raise KeyError(f"close_col '{close_col}' not in merged CSV columns")
        daily_df = all_df.copy()

    # Build monthly target: month-start return of the close column
    if close_col not in daily_df.columns:
        # if daily_features file dropped close_col, reload from merged
        all_df = pd.read_csv(merged_path, parse_dates=["Date"]).set_index("Date")
        if close_col not in all_df.columns:
            raise KeyError(f"close_col '{close_col}' not in merged CSV columns")
        price = all_df[close_col]
    else:
        price = daily_df[close_col]

    price.index = pd.to_datetime(price.index)
    monthly_target = price.resample("MS").first().pct_change()

    # Prepare predictors: drop obvious non-predictors
    predictors = daily_df.drop(columns=[c for c in [close_col] if c in daily_df.columns], errors="ignore")
    # keep numeric only
    predictors = predictors.select_dtypes(include=["number", "float", "int"]).copy()

    ds = build_daily_windows_for_monthly_target(
        predictors,
        monthly_target,
        window_size,
        require_full_window=True,
        shift_target_by=-1,
    )

    prefix = processed_dir / f"daily_windows_{window_size}d"
    return save_daily_windows(ds, prefix)
