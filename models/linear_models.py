"""
Linear / kernel models (scikit-learn).
"""

from __future__ import annotations
from typing import Sequence
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error


def fit_lasso_with_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Sequence[float],
    max_iter: int = 20000,
    random_state: int = 42,
) -> Lasso:
    best_mse = np.inf
    best_model = None
    for a in alphas:
        m = Lasso(alpha=float(a), max_iter=max_iter, random_state=random_state)
        m.fit(X_train, y_train)
        pred = m.predict(X_val)
        mse = mean_squared_error(y_val, pred)
        if mse < best_mse:
            best_mse = mse
            best_model = m
    return best_model


def fit_kernel_ridge_rbf(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0, gamma: float = 0.1) -> KernelRidge:
    m = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma)
    m.fit(X_train, y_train)
    return m


def fit_svr_rbf(X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> SVR:
    m = SVR(kernel="rbf", **kwargs)
    m.fit(X_train, y_train)
    return m
