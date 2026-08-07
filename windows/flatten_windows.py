"""
windows/flatten_windows.py

Flattening and pooling utilities for (n_samples, window_size, n_features) arrays.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


def flatten_windows(X_windows: np.ndarray, order: Literal["C", "F"] = "C") -> np.ndarray:
    if X_windows.ndim != 3:
        raise ValueError(f"Expected 3D array, got {X_windows.ndim}D.")
    n, t, p = X_windows.shape
    return X_windows.reshape(n, t * p, order=order)


def unflatten_windows(
    X_flat: np.ndarray,
    window_size: int,
    n_features: int,
    order: Literal["C", "F"] = "C",
) -> np.ndarray:
    if X_flat.ndim != 2:
        raise ValueError("Expected 2D array.")
    n = X_flat.shape[0]
    return X_flat.reshape(n, window_size, n_features, order=order)


def pool_windows(X_windows: np.ndarray, method: Literal["mean", "last"] = "mean") -> np.ndarray:
    if X_windows.ndim != 3:
        raise ValueError("Expected 3D array.")
    if method == "mean":
        return np.nanmean(X_windows, axis=1)
    if method == "last":
        return X_windows[:, -1, :]
    raise ValueError(f"Unknown method: {method}")
