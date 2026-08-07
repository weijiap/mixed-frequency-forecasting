"""
Optuna-based hyperparameter tuning with TimeSeriesSplit (no leakage).

Usage in experiments:
- Create a tuning set (train+val, chronologically before test).
- For scale-sensitive models, standardize X before tuning.
- Call tune_sklearn_model_tss(model_key, X_tune, y_tune, cfg)
- Use returned .model to predict on test.

Requires:
  py -m pip install optuna
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

try:
    import optuna
except Exception:
    optuna = None

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from sklearn.base import clone

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor


@dataclass
class TuningResult:
    model: Any
    best_params: Dict[str, Any]
    best_value: float
    study: Any


def _require_optuna():
    if optuna is None:
        raise ModuleNotFoundError(
            "Optuna is not installed. Install with:\n"
            "  py -m pip install optuna\n"
            "or\n"
            "  python -m pip install optuna"
        )


def _opt_cfg(cfg: dict) -> dict:
    return cfg.get("optuna", {}) if isinstance(cfg, dict) else {}


def _suggest(trial, space: dict) -> dict:
    params = {}
    for name, spec in space.items():
        if not isinstance(spec, dict) or "type" not in spec:
            params[name] = spec
            continue
        t = spec["type"]
        if t == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), step=int(spec.get("step", 1)))
        elif t == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
        elif t == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        else:
            raise ValueError(f"Unknown space type for {name}: {t}")
    return params


def _default_space(model_key: str) -> Dict[str, dict]:
    if model_key == "rf":
        return {
            "n_estimators": {"type": "int", "low": 100, "high": 1000, "step": 50},
            "max_depth": {"type": "categorical", "choices": [None, 5, 8, 12, 16, 20]},
            "min_samples_split": {"type": "int", "low": 2, "high": 20, "step": 2},
            "min_samples_leaf": {"type": "int", "low": 1, "high": 10, "step": 1},
            "max_features": {"type": "categorical", "choices": ["sqrt", "log2", 0.5, 0.7, None]},
        }
    if model_key == "gbr":
        return {
            "n_estimators": {"type": "int", "low": 100, "high": 1000, "step": 50},
            "learning_rate": {"type": "float", "low": 0.005, "high": 0.15, "log": True},
            "max_depth": {"type": "int", "low": 2, "high": 8, "step": 1},
            "min_samples_split": {"type": "int", "low": 2, "high": 20, "step": 2},
            "min_samples_leaf": {"type": "int", "low": 1, "high": 10, "step": 1},
            "subsample": {"type": "float", "low": 0.6, "high": 1.0},
        }
    if model_key == "lasso":
        return {"alpha": {"type": "float", "low": 1e-6, "high": 10.0, "log": True}}
    if model_key == "krr":
        return {
            "alpha": {"type": "float", "low": 1e-5, "high": 100.0, "log": True},
            "gamma": {"type": "float", "low": 1e-5, "high": 1.0, "log": True},
        }
    if model_key == "svr_rbf":
        return {
            "C": {"type": "float", "low": 1e-2, "high": 1e3, "log": True},
            "epsilon": {"type": "float", "low": 1e-5, "high": 0.5, "log": True},
            "gamma": {"type": "categorical", "choices": ["scale", "auto"]},
        }
    if model_key == "svr_poly":
        return {
            "C": {"type": "float", "low": 1e-2, "high": 1e3, "log": True},
            "epsilon": {"type": "float", "low": 1e-5, "high": 0.5, "log": True},
            "degree": {"type": "int", "low": 2, "high": 4},
            "coef0": {"type": "float", "low": 0.0, "high": 1.0},
        }
    if model_key == "mlp":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(32,), (64,), (128,), (64, 32), (128, 64), (128, 64, 32), (256, 128, 64)]},
            "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
            "learning_rate_init": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        }
    if model_key == "nn2":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(64, 32), (128, 64), (256, 128)]},
            "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
            "learning_rate_init": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        }
    if model_key == "nn3":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(128, 64, 32), (256, 128, 64), (64, 32, 16)]},
            "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
            "learning_rate_init": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        }
    raise ValueError(f"No default space for model_key={model_key}")


def _build(model_key: str, base_params: Dict[str, Any], trial_params: Dict[str, Any]):
    p = dict(base_params)
    p.update(trial_params)

    # cleanup legacy keys
    p.pop("alphas", None)
    hidden_layers = p.pop("hidden_layers", None)
    max_iter = p.pop("max_iter", None)
    rs = p.pop("random_state", base_params.get("random_state", 42))

    if model_key == "rf":
        return RandomForestRegressor(random_state=rs, **p)
    if model_key == "gbr":
        return GradientBoostingRegressor(random_state=rs, **p)
    if model_key == "lasso":
        return Lasso(alpha=float(p.get("alpha", 1e-3)), max_iter=int(base_params.get("max_iter", 20000)), random_state=rs)
    if model_key == "krr":
        return KernelRidge(kernel="rbf", alpha=float(p.get("alpha", 1.0)), gamma=float(p.get("gamma", 0.1)))
    if model_key == "svr_rbf":
        return SVR(kernel="rbf", C=float(p.get("C", 10.0)), epsilon=float(p.get("epsilon", 0.01)), gamma=p.get("gamma", "scale"))
    if model_key == "svr_poly":
        return SVR(kernel="poly", C=float(p.get("C", 10.0)), epsilon=float(p.get("epsilon", 0.01)),
                   degree=int(p.get("degree", 3)), coef0=float(p.get("coef0", 0.0)))
    if model_key in ("mlp", "nn2", "nn3"):
        hls = p.get("hidden_layer_sizes", None)
        if hls is None:
            hls = tuple(hidden_layers) if hidden_layers is not None else (64, 32)
        return MLPRegressor(
            hidden_layer_sizes=hls,
            activation="relu",
            solver="adam",
            max_iter=int(max_iter) if max_iter is not None else int(base_params.get("max_iter", 2000)),
            random_state=rs,
            early_stopping=True,
            n_iter_no_change=20,
            alpha=float(p.get("alpha", 1e-4)),
            learning_rate_init=float(p.get("learning_rate_init", 1e-3)),
        )
    raise ValueError(f"Unknown model_key={model_key}")


def tune_sklearn_model_tss(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    n_splits: int = 5,
    n_trials: int = 50,
    timeout: Optional[int] = None,
    seed: int = 42,
) -> TuningResult:
    """
    Tune model_key using TimeSeriesSplit; refit best model on full X,y.
    """
    _require_optuna()
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)

    ocfg = _opt_cfg(cfg)
    n_splits = int(ocfg.get("n_splits", n_splits))
    n_trials = int(ocfg.get("n_trials", n_trials))
    seed = int(ocfg.get("seed", seed))

    spaces = ocfg.get("spaces", {}) or {}
    space = spaces.get(model_key, None) or _default_space(model_key)

    base_params = cfg.get("models", {}).get(model_key, {}) or {}

    tss = TimeSeriesSplit(n_splits=n_splits)
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial):
        trial_params = _suggest(trial, space)
        model = _build(model_key, base_params, trial_params)
        mses = []
        for tr, va in tss.split(X):
            m = clone(model)
            m.fit(X[tr], y[tr])
            pred = m.predict(X[va])
            mses.append(mean_squared_error(y[va], pred))
        return float(np.mean(mses))

    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    best_params = dict(study.best_params)
    best_model = _build(model_key, base_params, best_params)
    best_model.fit(X, y)

    return TuningResult(model=best_model, best_params=best_params, best_value=float(study.best_value), study=study)
