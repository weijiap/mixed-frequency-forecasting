"""
features/lasso_selection.py

Time-series aware Lasso feature selection (ticker-agnostic).

- Chronological train/val/test split
- Standardization (fit on train only)
- Grid-search alpha by validation MSE OR use LassoCV on train only
- Returns selected feature names and coefficients
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class SplitFractions:
    train: float = 0.6
    val: float = 0.15
    test: float = 0.25

    def validate(self) -> None:
        s = self.train + self.val + self.test
        if abs(s - 1.0) > 1e-9:
            raise ValueError(f"Split fractions must sum to 1. Got {s}.")


def time_split_indices(n: int, splits: SplitFractions) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    splits.validate()
    n_train = int(np.floor(n * splits.train))
    n_val = int(np.floor(n * splits.val))
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise ValueError("Test split ended up empty. Adjust split fractions or increase sample size.")
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def align_one_step_ahead(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Align predictors at t with target at t+1."""
    X_aligned = X.iloc[:-1].copy()
    y_aligned = y.iloc[1:].copy()
    y_aligned.index = X_aligned.index
    return X_aligned, y_aligned


def lasso_select_features(
    X: pd.DataFrame,
    y: pd.Series,
    splits: SplitFractions = SplitFractions(),
    alphas: Sequence[float] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
    fit_intercept: bool = True,
    max_iter: int = 20000,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Grid-search alpha by validation MSE (chronological split), then refit on train+val.
    """
    Xn, yn = X.copy(), y.copy()
    mask = Xn.notna().all(axis=1) & yn.notna()
    Xn, yn = Xn.loc[mask], yn.loc[mask]

    n = len(Xn)
    train_idx, val_idx, test_idx = time_split_indices(n, splits)

    X_train, y_train = Xn.iloc[train_idx], yn.iloc[train_idx]
    X_val, y_val = Xn.iloc[val_idx], yn.iloc[val_idx]
    X_test, y_test = Xn.iloc[test_idx], yn.iloc[test_idx]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    best_alpha = None
    best_mse = np.inf
    for a in alphas:
        model = Lasso(alpha=a, fit_intercept=fit_intercept, max_iter=max_iter, random_state=random_state)
        model.fit(X_train_s, y_train.values)
        pred_val = model.predict(X_val_s)
        mse = mean_squared_error(y_val.values, pred_val)
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(a)

    X_tv = pd.concat([X_train, X_val], axis=0)
    y_tv = pd.concat([y_train, y_val], axis=0)
    scaler_tv = StandardScaler().fit(X_tv)
    X_tv_s = scaler_tv.transform(X_tv)
    X_test_s2 = scaler_tv.transform(X_test)

    final = Lasso(alpha=float(best_alpha), fit_intercept=fit_intercept, max_iter=max_iter, random_state=random_state)
    final.fit(X_tv_s, y_tv.values)
    pred_test = final.predict(X_test_s2)
    test_mse = mean_squared_error(y_test.values, pred_test)

    coefs = pd.Series(final.coef_, index=X.columns)
    selected = coefs[coefs.abs() > 0].sort_values(key=lambda s: s.abs(), ascending=False)

    return {
        "best_alpha": best_alpha,
        "val_mse": best_mse,
        "test_mse": test_mse,
        "selected_features": selected.index.tolist(),
        "selected_coefficients": selected,
        "scaler": scaler_tv,
        "model": final,
    }


def lasso_cv_select_features(
    X: pd.DataFrame,
    y: pd.Series,
    splits: SplitFractions = SplitFractions(),
    n_alphas: int = 50,
    max_iter: int = 20000,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    LassoCV on train only, then refit on train+val with chosen alpha.
    """
    Xn, yn = X.copy(), y.copy()
    mask = Xn.notna().all(axis=1) & yn.notna()
    Xn, yn = Xn.loc[mask], yn.loc[mask]

    n = len(Xn)
    train_idx, val_idx, test_idx = time_split_indices(n, splits)

    X_train, y_train = Xn.iloc[train_idx], yn.iloc[train_idx]
    X_val, y_val = Xn.iloc[val_idx], yn.iloc[val_idx]
    X_test, y_test = Xn.iloc[test_idx], yn.iloc[test_idx]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)

    lcv = LassoCV(n_alphas=n_alphas, max_iter=max_iter, random_state=random_state)
    lcv.fit(X_train_s, y_train.values)
    alpha = float(lcv.alpha_)

    X_tv = pd.concat([X_train, X_val], axis=0)
    y_tv = pd.concat([y_train, y_val], axis=0)
    scaler_tv = StandardScaler().fit(X_tv)
    X_tv_s = scaler_tv.transform(X_tv)
    X_test_s = scaler_tv.transform(X_test)

    final = Lasso(alpha=alpha, max_iter=max_iter, random_state=random_state)
    final.fit(X_tv_s, y_tv.values)
    pred_test = final.predict(X_test_s)
    test_mse = mean_squared_error(y_test.values, pred_test)

    coefs = pd.Series(final.coef_, index=X.columns)
    selected = coefs[coefs.abs() > 0].sort_values(key=lambda s: s.abs(), ascending=False)

    return {
        "alpha": alpha,
        "test_mse": test_mse,
        "selected_features": selected.index.tolist(),
        "selected_coefficients": selected,
        "scaler": scaler_tv,
        "model": final,
    }
