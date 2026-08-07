"""
Tree-based models (scikit-learn).
"""

from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def fit_random_forest(X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> RandomForestRegressor:
    model = RandomForestRegressor(**kwargs)
    model.fit(X_train, y_train)
    return model


def fit_gradient_boosting(X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(**kwargs)
    model.fit(X_train, y_train)
    return model
