"""
HalvingRandomSearchCV-based LSTM hyperparameter tuning with TimeSeriesSplit.

Successive halving for LSTM is particularly effective because:
- LSTM training is expensive
- Poor hyperparameters are evident early
- Can eliminate 2/3 of candidates after quick evaluation

This is ~3-5x faster than training all candidates fully.

Dependencies:
  scikit-learn >= 0.24
  tensorflow (or use a conda env)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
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
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin
from scipy.stats import uniform, randint, loguniform

try:
    import tensorflow as tf
except Exception:
    tf = None


@dataclass
class LSTMTuningResult:
    model: Any
    best_params: Dict[str, Any]
    best_score: float
    cv_results: Dict[str, Any]
    scaler: StandardScaler


def _require_tf():
    if tf is None:
        raise ModuleNotFoundError(
            "TensorFlow is not installed (required for LSTM tuning). Install with:\n"
            "  pip install tensorflow\n"
            "or use a conda tensorflow environment."
        )


def _set_seed(seed: int):
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


class LSTMWrapper(BaseEstimator, RegressorMixin):
    """Sklearn-compatible wrapper for LSTM model."""
    
    def __init__(
        self,
        seq_len: int = 22,
        n_features: int = 22,
        units: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
        recurrent_dropout: float = 0.1,
        lr: float = 1e-3,
        l2: float = 1e-6,
        batch_size: int = 16,
        max_epochs: int = 100,
        patience: int = 15,
        seed: int = 42,
    ):
        self.seq_len = seq_len
        self.n_features = n_features
        self.units = int(units)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.recurrent_dropout = float(recurrent_dropout)
        self.lr = float(lr)
        self.l2 = float(l2) if l2 else 0.0  # Ensure float, handle string from config
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.model_ = None
        self.history_ = None
    
    def _build_model(self):
        """Build LSTM model."""
        _require_tf()
        _set_seed(self.seed)
        
        # Ensure l2 is a float (may come as string from config)
        l2_val = float(self.l2) if self.l2 else 0
        reg = tf.keras.regularizers.l2(l2_val) if l2_val > 0 else None
        
        inputs = tf.keras.Input(shape=(self.seq_len, self.n_features))
        x = inputs
        
        for i in range(self.num_layers):
            return_seq = (i < self.num_layers - 1)
            x = tf.keras.layers.LSTM(
                self.units,
                return_sequences=return_seq,
                dropout=self.dropout,
                recurrent_dropout=self.recurrent_dropout,
                kernel_regularizer=reg,
            )(x)
        
        outputs = tf.keras.layers.Dense(1)(x)
        model = tf.keras.Model(inputs, outputs)
        
        opt = tf.keras.optimizers.Adam(learning_rate=self.lr)
        model.compile(optimizer=opt, loss="mse")
        
        return model
    
    def fit(self, X, y, validation_data=None):
        """Fit LSTM model."""
        _require_tf()
        
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        
        # Update shape params if needed
        if X.ndim == 3:
            self.seq_len, self.n_features = X.shape[1], X.shape[2]
        
        self.model_ = self._build_model()
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if validation_data else "loss",
                patience=self.patience,
                restore_best_weights=True,
                verbose=0,
            )
        ]
        
        # If no validation data provided, use 20% of training data
        if validation_data is None:
            val_split = 0.2
            val_data = None
        else:
            val_split = 0.0
            X_val, y_val = validation_data
            val_data = (np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.float32))
        
        self.history_ = self.model_.fit(
            X, y,
            validation_split=val_split,
            validation_data=val_data,
            epochs=self.max_epochs,
            batch_size=self.batch_size,
            verbose=0,
            callbacks=callbacks,
        )
        
        return self
    
    def predict(self, X):
        """Predict with LSTM model."""
        if self.model_ is None:
            raise RuntimeError("Model not fitted yet.")
        
        X = np.asarray(X, dtype=np.float32)
        return self.model_.predict(X, verbose=0).ravel()
    
    def score(self, X, y):
        """Return negative MSE (sklearn convention: higher is better)."""
        y_pred = self.predict(X)
        mse = mean_squared_error(y, y_pred)
        return -mse


def _get_lstm_param_distributions(cfg: dict) -> Dict[str, Any]:
    """Convert LSTM config space to scipy distributions."""
    
    tuning_cfg = cfg.get("tuning", {})
    spaces = tuning_cfg.get("spaces", {})
    
    if not spaces:
        # Fallback to optuna spaces
        spaces = cfg.get("optuna", {}).get("spaces", {})
    
    space = spaces.get("lstm", None)
    
    if not space:
        # Default LSTM space
        space = {
            "units": {"type": "int", "low": 32, "high": 128, "step": 16},
            "num_layers": {"type": "categorical", "choices": [1, 2]},
            "dropout": {"type": "float", "low": 0.0, "high": 0.4},
            "recurrent_dropout": {"type": "float", "low": 0.0, "high": 0.3},
            "lr": {"type": "float", "low": 5e-5, "high": 5e-3, "log": True},
            "l2": {"type": "float", "low": 1e-8, "high": 1e-3, "log": True},
            "batch_size": {"type": "categorical", "choices": [8, 16, 32]},
            "max_epochs": {"type": "categorical", "choices": [100, 150, 200]},
            "patience": {"type": "categorical", "choices": [15, 20, 30]},
        }
    
    distributions = {}
    
    for name, spec in space.items():
        if not isinstance(spec, dict) or "type" not in spec:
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
            raise ValueError(f"Unknown type for {name}: {param_type}")
    
    return distributions


def tune_lstm_halving(
    X_seq: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    n_splits: int = 3,
    n_candidates: int = 20,
    factor: int = 2,
    seed: int = 42,
    use_halving: bool = True,
) -> LSTMTuningResult:
    """
    Tune LSTM with HalvingRandomSearchCV or RandomizedSearchCV.
    
    Successive halving is especially effective for LSTM:
    - Round 1: Train many configs for few epochs on small CV
    - Round 2: Keep best 1/factor, train longer on more data
    - Round 3: Keep best 1/factor, train fully on all CV folds
    
    This can be 3-5x faster than full search.
    
    Parameters
    ----------
    X_seq : np.ndarray
        Sequence data, shape (n_samples, seq_len, n_features)
    y : np.ndarray
        Target values
    cfg : dict
        Configuration dictionary
    n_splits : int, default=5
        Number of time series splits
    n_candidates : int, default=40
        Number of random candidates (less than sklearn models due to cost)
    factor : int, default=2
        Elimination factor (2 is gentler for expensive LSTM)
    seed : int, default=42
        Random seed
    use_halving : bool, default=True
        Use HalvingRandomSearchCV if True, else RandomizedSearchCV
        
    Returns
    -------
    LSTMTuningResult
        Contains fitted model, best params, score, cv results, and scaler
    """
    
    _require_tf()
    
    X_seq = np.asarray(X_seq, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).ravel()
    n, seq_len, n_features = X_seq.shape
    
    # Get config settings
    tuning_cfg = cfg.get("tuning", {})
    n_splits = int(tuning_cfg.get("n_splits", n_splits))
    seed = int(tuning_cfg.get("seed", seed))
    
    if use_halving and HALVING_AVAILABLE:
        halving_cfg = tuning_cfg.get("halving", {})
        n_candidates = int(halving_cfg.get("n_candidates", n_candidates) // 2)  # LSTM is expensive, use half
        factor = int(halving_cfg.get("factor", factor))
    else:
        optuna_cfg = tuning_cfg.get("optuna", {})
        n_candidates = int(optuna_cfg.get("n_trials_lstm", n_candidates))
    
    # Scale X_seq
    scaler = StandardScaler().fit(X_seq.reshape(n, -1))
    X_seq_scaled = scaler.transform(X_seq.reshape(n, -1)).reshape(X_seq.shape)
    
    # Build base estimator
    estimator = LSTMWrapper(
        seq_len=seq_len,
        n_features=n_features,
        seed=seed,
    )
    
    # Get parameter distributions
    param_distributions = _get_lstm_param_distributions(cfg)
    
    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Negative MSE scorer
    scorer = make_scorer(mean_squared_error, greater_is_better=False)
    
    # Choose search method
    if use_halving and HALVING_AVAILABLE:
        search = HalvingRandomSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_candidates=n_candidates,
            factor=factor,
            cv=tscv,
            scoring=scorer,
            random_state=seed,
            n_jobs=1,  # LSTM uses internal parallelism
            verbose=0,
            min_resources="smallest",
        )
        search_method = "halving"
    else:
        if use_halving:
            warnings.warn(
                "HalvingRandomSearchCV not available. Falling back to RandomizedSearchCV.",
                UserWarning
            )
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_candidates,
            cv=tscv,
            scoring=scorer,
            random_state=seed,
            n_jobs=1,
            verbose=0,
        )
        search_method = "random"
    
    # Fit with suppressed warnings
    print(f"Tuning LSTM with {search_method} search ({n_candidates} candidates)...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        search.fit(X_seq_scaled, y)
    
    # Extract results
    best_params = dict(search.best_params_)
    best_score = float(-search.best_score_)  # Convert to MSE
    
    print(f"Best LSTM params: {best_params}")
    print(f"Best CV MSE: {best_score:.6f}")
    
    return LSTMTuningResult(
        model=search.best_estimator_,
        best_params=best_params,
        best_score=best_score,
        cv_results=search.cv_results_,
        scaler=scaler,
    )


def tune_lstm_sequence(
    X_seq: np.ndarray,
    y: np.ndarray,
    cfg: dict,
) -> LSTMTuningResult:
    """
    Auto-detect tuning method and tune LSTM accordingly.
    
    Checks cfg['tuning']['method']:
    - 'halving' (default): Use HalvingRandomSearchCV
    - 'optuna': Use Optuna
    - 'random': Use RandomizedSearchCV
    """
    
    tuning_cfg = cfg.get("tuning", {})
    method = tuning_cfg.get("method", "halving").lower()
    
    if method == "optuna":
        optuna_cfg = tuning_cfg.get("optuna", {})
        if optuna_cfg.get("enabled", False):
            from models.tuning_lstm_optuna import tune_lstm_sequence_tss
            result = tune_lstm_sequence_tss(X_seq, y, cfg)
            # Convert format
            return LSTMTuningResult(
                model=result.model,
                best_params=result.best_params,
                best_score=result.best_value,
                cv_results={},
                scaler=getattr(result.model, "_lstm_scaler", StandardScaler()),
            )
    
    if method in ["halving", "random"]:
        use_halving = (method == "halving")
        return tune_lstm_halving(X_seq, y, cfg, use_halving=use_halving)
    
    raise ValueError(f"Unknown tuning method: {method}. Choose: halving, optuna, random")
