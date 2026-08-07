"""
Baselines for forecasting.

- historical_mean: constant mean of training target
- ar1: AutoReg(1) baseline using statsmodels (fallbacks to mean if unavailable/too short)
"""

from __future__ import annotations
import numpy as np


def historical_mean_fit(y_train: np.ndarray) -> float:
    y_train = np.asarray(y_train, dtype=float)
    return float(np.nanmean(y_train))


def historical_mean_predict(mean_value: float, n: int) -> np.ndarray:
    return np.full(shape=(n,), fill_value=float(mean_value), dtype=float)


def ar1_forecast(y_train_val: np.ndarray, steps: int) -> np.ndarray:
    try:
        import warnings
        warnings.filterwarnings("ignore")
        import pandas as pd
        from statsmodels.tsa.ar_model import AutoReg

        y = pd.Series(np.asarray(y_train_val, dtype=float)).dropna()
        if len(y) < 10:
            mu = float(np.nanmean(y_train_val))
            return np.full((steps,), mu, dtype=float)

        model = AutoReg(y, lags=1, old_names=False).fit()
        fc = model.predict(start=len(y), end=len(y) + steps - 1, dynamic=False)
        return np.asarray(fc, dtype=float)
    except Exception:
        mu = float(np.nanmean(y_train_val))
        return np.full((steps,), mu, dtype=float)
