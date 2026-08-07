"""
HalvingRandomSearchCV-based hyperparameter tuning with TimeSeriesSplit.

This is the DEFAULT tuning method - much faster than Optuna while achieving
similar or better results through successive halving.

Key advantages:
- No external dependencies (uses sklearn)
- 2-3x faster than full RandomizedSearchCV
- Automatically eliminates poor configurations early
- Works seamlessly with TimeSeriesSplit

Usage in experiments:
- Create a tuning set (train+val, chronologically before test).
- For scale-sensitive models, standardize X before tuning.
- Call tune_sklearn_model_halving(model_key, X_tune, y_tune, cfg)
- Use returned .model to predict on test.

Requires:
  scikit-learn >= 0.24 (HalvingRandomSearchCV)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional
import warnings

import numpy as np

try:
    from sklearn.experimental import enable_halving_search_cv  # noqa
    from sklearn.model_selection import HalvingRandomSearchCV
    HALVING_AVAILABLE = True
except ImportError:
    HALVING_AVAILABLE = False
    HalvingRandomSearchCV = None

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.base import clone
from scipy.stats import uniform, randint, loguniform

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor


@dataclass
class TuningResult:
    model: Any
    best_params: Dict[str, Any]
    best_score: float
    cv_results: Dict[str, Any]
    n_splits_final: int


def _require_halving():
    if not HALVING_AVAILABLE:
        raise ModuleNotFoundError(
            "HalvingRandomSearchCV requires scikit-learn >= 0.24.\n"
            "Update with:\n"
            "  pip install --upgrade scikit-learn\n"
            "or\n"
            "  conda install scikit-learn>=0.24"
        )


def _get_param_distributions(model_key: str, cfg: dict) -> Dict[str, Any]:
    """Convert config space to scipy distributions for RandomizedSearchCV."""
    
    # Get space from config or use defaults
    spaces = cfg.get("tuning", {}).get("spaces", {})
    if not spaces:
        spaces = cfg.get("optuna", {}).get("spaces", {})  # Fallback to optuna spaces
    
    space = spaces.get(model_key, None)
    if not space:
        space = _default_space(model_key)
    
    distributions = {}
    
    for name, spec in space.items():
        if not isinstance(spec, dict) or "type" not in spec:
            # Fixed parameter
            distributions[name] = [spec]
            continue
        
        param_type = spec["type"]
        
        if param_type == "int":
            low, high = int(spec["low"]), int(spec["high"])
            distributions[name] = randint(low, high + 1)
            
        elif param_type == "float":
            low, high = float(spec["low"]), float(spec["high"])
            if spec.get("log", False):
                distributions[name] = loguniform(low, high)
            else:
                distributions[name] = uniform(low, high - low)
                
        elif param_type == "categorical":
            distributions[name] = list(spec["choices"])
            
        else:
            raise ValueError(f"Unknown parameter type for {name}: {param_type}")
    
    return distributions


def _default_space(model_key: str) -> Dict[str, dict]:
    """Default search spaces matching the improved optuna spaces."""
    
    if model_key == "rf":
        return {
            "n_estimators": {"type": "categorical", "choices": [100, 200, 300, 500]},
            "max_depth": {"type": "categorical", "choices": [8, 12, 16, 20]},
            "min_samples_leaf": {"type": "int", "low": 1, "high": 5},
            "max_features": {"type": "categorical", "choices": ["sqrt", "log2"]},
        }
    
    if model_key == "gbr":
        return {
            "n_estimators": {"type": "categorical", "choices": [100, 200, 300, 500]},
            "learning_rate": {"type": "categorical", "choices": [0.01, 0.05, 0.1]},
            "max_depth": {"type": "categorical", "choices": [3, 4, 5, 6]},
            "subsample": {"type": "categorical", "choices": [0.8, 1.0]},
        }
    
    if model_key == "lasso":
        return {"alpha": {"type": "categorical", "choices": [0.0001, 0.001, 0.01, 0.1, 0.8]}}
    
    if model_key == "krr":
        return {
            "alpha": {"type": "categorical", "choices": [0.001, 0.01, 0.1, 1.0, 10.0]},
            "gamma": {"type": "categorical", "choices": [0.0001, 0.001, 0.01, 0.1]},
        }
    
    if model_key == "svr_rbf":
        return {
            "C": {"type": "categorical", "choices": [0.1, 1.0, 10.0, 100.0]},
            "epsilon": {"type": "categorical", "choices": [0.001, 0.01, 0.1]},
            "gamma": {"type": "categorical", "choices": ["scale", "auto"]},
        }

    if model_key == "svr_poly":
        return {
            "C": {"type": "categorical", "choices": [0.1, 1.0, 10.0, 100.0]},
            "epsilon": {"type": "categorical", "choices": [0.001, 0.01, 0.1]},
            "degree": {"type": "categorical", "choices": [2, 3, 4]},
            "coef0": {"type": "categorical", "choices": [0.0, 0.1, 1.0]},
        }

    if model_key == "mlp":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(64,), (128,), (64, 32), (128, 64)]},
            "alpha": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
            "learning_rate_init": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
        }

    if model_key == "nn2":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(64, 32), (128, 64), (256, 128)]},
            "alpha": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
            "learning_rate_init": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
        }

    if model_key == "nn3":
        return {
            "hidden_layer_sizes": {"type": "categorical", "choices": [(128, 64, 32), (256, 128, 64), (64, 32, 16)]},
            "alpha": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
            "learning_rate_init": {"type": "categorical", "choices": [0.0001, 0.001, 0.01]},
        }

    raise ValueError(f"No default space for model_key={model_key}")


def _build_base_model(model_key: str, cfg: dict):
    """Build base estimator with fixed parameters from config."""
    
    base_params = cfg.get("models", {}).get(model_key, {}) or {}
    rs = base_params.get("random_state", 42)
    
    if model_key == "rf":
        return RandomForestRegressor(random_state=rs, n_jobs=-1)
    
    if model_key == "gbr":
        return GradientBoostingRegressor(random_state=rs)
    
    if model_key == "lasso":
        max_iter = base_params.get("max_iter", 20000)
        return Lasso(max_iter=max_iter, random_state=rs)
    
    if model_key == "krr":
        return KernelRidge(kernel="rbf")
    
    if model_key == "svr_rbf":
        return SVR(kernel="rbf")

    if model_key == "svr_poly":
        return SVR(kernel="poly")

    if model_key in ("mlp", "nn2", "nn3"):
        max_iter = base_params.get("max_iter", 2000)
        return MLPRegressor(
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            random_state=rs,
            early_stopping=False,  # Disabled during tuning - causes failures with small CV splits
            n_iter_no_change=20,
        )

    raise ValueError(f"Unknown model_key={model_key}")


def tune_sklearn_model_halving(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    n_splits: int = 3,
    n_candidates: int = 30,
    factor: int = 3,
    seed: int = 42,
    use_halving: bool = True,
) -> TuningResult:
    """
    Tune model using HalvingRandomSearchCV (default) or RandomizedSearchCV.
    
    HalvingRandomSearchCV progressively eliminates poor configurations:
    - Round 1: Evaluate many candidates on small CV subset
    - Round 2: Keep best 1/factor, evaluate on more data
    - Round 3: Keep best 1/factor, evaluate on all data
    
    This is 2-3x faster than evaluating all candidates on full CV.
    
    Parameters
    ----------
    model_key : str
        Model identifier ('rf', 'gbr', 'lasso', 'krr', 'svr_rbf', 'mlp')
    X : np.ndarray
        Training features
    y : np.ndarray
        Training targets
    cfg : dict
        Configuration dictionary
    n_splits : int, default=5
        Number of time series splits
    n_candidates : int, default=80
        Number of random candidates to try
    factor : int, default=3
        Elimination factor for halving
    seed : int, default=42
        Random seed
    use_halving : bool, default=True
        Use HalvingRandomSearchCV if True, else RandomizedSearchCV
        
    Returns
    -------
    TuningResult
        Contains fitted model, best params, score, cv results
    """
    
    X = np.asarray(X)
    y = np.asarray(y, dtype=float).ravel()
    
    # Get config settings
    tuning_cfg = cfg.get("tuning", {})
    n_splits = int(tuning_cfg.get("n_splits", n_splits))
    seed = int(tuning_cfg.get("seed", seed))
    
    if use_halving and HALVING_AVAILABLE:
        halving_cfg = tuning_cfg.get("halving", {})
        n_candidates = int(halving_cfg.get("n_candidates", n_candidates))
        factor = int(halving_cfg.get("factor", factor))
        aggressive = bool(halving_cfg.get("aggressive_elimination", False))
    else:
        random_cfg = tuning_cfg.get("random", {})
        n_candidates = int(random_cfg.get("n_iter", n_candidates))
    
    # Build base estimator and parameter distributions
    estimator = _build_base_model(model_key, cfg)
    param_distributions = _get_param_distributions(model_key, cfg)
    
    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Negative MSE scorer (higher is better)
    scorer = make_scorer(mean_squared_error, greater_is_better=False)
    
    # Choose search method
    if use_halving and HALVING_AVAILABLE:
        # min_resources=100 prevents tiny training sets that cause MLP/neural failures
        search = HalvingRandomSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_candidates=n_candidates,
            factor=factor,
            cv=tscv,
            scoring=scorer,
            random_state=seed,
            n_jobs=-1,
            verbose=0,
            aggressive_elimination=aggressive,
            min_resources=100,  # Prevent too-small training sets
            error_score=np.nan,  # Handle fit failures gracefully
        )
        search_method = "halving"
    else:
        if use_halving:
            warnings.warn(
                "HalvingRandomSearchCV not available (sklearn < 0.24). "
                "Falling back to RandomizedSearchCV.",
                UserWarning
            )
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_candidates,
            cv=tscv,
            scoring=scorer,
            random_state=seed,
            n_jobs=-1,
            verbose=0,
            error_score=np.nan,  # Handle fit failures gracefully
        )
        search_method = "random"
    
    # Fit
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        search.fit(X, y)
    
    # Extract results
    best_params = dict(search.best_params_)
    best_score = float(-search.best_score_)  # Convert back to MSE
    
    return TuningResult(
        model=search.best_estimator_,
        best_params=best_params,
        best_score=best_score,
        cv_results=search.cv_results_,
        n_splits_final=n_splits if search_method == "random" else search.n_resources_[-1],
    )


# Convenience function that auto-detects tuning method from config
def tune_sklearn_model(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
) -> TuningResult:
    """
    Auto-detect tuning method from config and tune accordingly.
    
    Checks cfg['tuning']['method']:
    - 'halving' (default): Use HalvingRandomSearchCV
    - 'optuna': Use Optuna (imports from tuning_optuna)
    - 'random': Use RandomizedSearchCV
    - 'grid': Use GridSearchCV
    - 'none': Skip tuning, use defaults
    """
    
    tuning_cfg = cfg.get("tuning", {})
    method = tuning_cfg.get("method", "halving").lower()
    
    if method == "optuna":
        # Check if optuna is enabled
        optuna_cfg = tuning_cfg.get("optuna", {})
        if optuna_cfg.get("enabled", False):
            from models.tuning_optuna import tune_sklearn_model_tss
            result = tune_sklearn_model_tss(model_key, X, y, cfg)
            # Convert to TuningResult format
            return TuningResult(
                model=result.model,
                best_params=result.best_params,
                best_score=result.best_value,
                cv_results={},
                n_splits_final=tuning_cfg.get("n_splits", 5),
            )
    
    if method in ["halving", "random"]:
        use_halving = (method == "halving")
        return tune_sklearn_model_halving(model_key, X, y, cfg, use_halving=use_halving)
    
    if method == "grid":
        raise NotImplementedError("GridSearchCV not yet implemented. Use 'halving' or 'optuna'.")
    
    if method == "none":
        # Return model with default params
        estimator = _build_base_model(model_key, cfg)
        estimator.fit(X, y)
        return TuningResult(
            model=estimator,
            best_params={},
            best_score=np.nan,
            cv_results={},
            n_splits_final=0,
        )
    
    raise ValueError(f"Unknown tuning method: {method}. Choose: halving, optuna, random, grid, none")
