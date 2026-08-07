"""
Optuna tuner for Keras LSTM regression with TimeSeriesSplit (no leakage).

Inputs are fixed-length sequences:
  X_seq shape: (n_samples, seq_len, n_features)
  y shape:     (n_samples,)

Procedure (per trial):
- TimeSeriesSplit on the tuning set (train+val).
- For each fold:
    - Fit StandardScaler on training fold (flattened), transform train/val, reshape back.
    - Build an LSTM model with trial-suggested hyperparams.
    - Train with EarlyStopping on val loss.
    - Compute val MSE.
- Objective = average fold MSE.
- Refit the best model on the full tuning set with an internal last-chunk validation
  for EarlyStopping, then return the fitted model.

Dependencies:
  py -m pip install optuna
  py -m pip install tensorflow   (or use a conda env)

Notes:
- Pruning is intentionally not used to avoid requiring optuna-integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import optuna
except Exception:
    optuna = None

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

try:
    import tensorflow as tf
except Exception:
    tf = None


@dataclass
class LSTMTuningResult:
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


def _require_tf():
    if tf is None:
        raise ModuleNotFoundError(
            "TensorFlow is not installed (required for LSTM tuning). Install with:\n"
            "  py -m pip install tensorflow\n"
            "or use a conda tensorflow environment."
        )


def _set_seed(seed: int):
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)


def _build_lstm_model(
    input_shape: Tuple[int, int],
    units: int,
    num_layers: int,
    dropout: float,
    recurrent_dropout: float,
    lr: float,
    l2: float,
) -> Any:
    _require_tf()
    seq_len, n_features = input_shape

    reg = tf.keras.regularizers.l2(l2) if l2 and l2 > 0 else None

    inputs = tf.keras.Input(shape=(seq_len, n_features))
    x = inputs
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        x = tf.keras.layers.LSTM(
            units,
            return_sequences=return_seq,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
            kernel_regularizer=reg,
        )(x)
    outputs = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inputs, outputs)

    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="mse")
    return model


def tune_lstm_sequence_tss(
    X_seq: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    n_splits: int = 5,
    n_trials: int = 30,
    timeout: Optional[int] = None,
    seed: int = 42,
) -> LSTMTuningResult:
    """
    Tune LSTM hyperparameters with TimeSeriesSplit on (X_seq, y), then refit on full set.

    Search space can be overridden in cfg['optuna']['spaces']['lstm'].
    You can also set cfg['optuna']['n_trials_lstm'] to use a different budget for LSTM.
    """
    _require_optuna()
    _require_tf()

    X_seq = np.asarray(X_seq, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    n, seq_len, n_features = X_seq.shape

    ocfg = (cfg or {}).get("optuna", {}) or {}
    n_splits = int(ocfg.get("n_splits", n_splits))
    n_trials = int(ocfg.get("n_trials_lstm", ocfg.get("n_trials", n_trials)))
    seed = int(ocfg.get("seed", seed))

    default_space = {
        "units": {"type": "int", "low": 32, "high": 128, "step": 16},
        "num_layers": {"type": "categorical", "choices": [1, 2]},
        "dropout": {"type": "float", "low": 0.0, "high": 0.4, "log": False},
        "recurrent_dropout": {"type": "float", "low": 0.0, "high": 0.3, "log": False},
        "lr": {"type": "float", "low": 5e-5, "high": 5e-3, "log": True},
        "l2": {"type": "float", "low": 1e-8, "high": 1e-3, "log": True},
        "batch_size": {"type": "categorical", "choices": [8, 16, 32]},
        "max_epochs": {"type": "categorical", "choices": [100, 150, 200]},
        "patience": {"type": "categorical", "choices": [15, 20, 30]},
    }

    spaces = ocfg.get("spaces", {}) or {}
    space = spaces.get("lstm", default_space)

    def suggest(trial, space_dict):
        params = {}
        for name, spec in space_dict.items():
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
                raise ValueError(f"Unknown type for {name}: {t}")
        return params

    tss = TimeSeriesSplit(n_splits=n_splits)
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial):
        _set_seed(seed)
        p = suggest(trial, space)

        mses = []
        for tr_idx, va_idx in tss.split(X_seq):
            Xtr, ytr = X_seq[tr_idx], y[tr_idx]
            Xva, yva = X_seq[va_idx], y[va_idx]

            scaler = StandardScaler().fit(Xtr.reshape(len(Xtr), -1))
            Xtr_s = scaler.transform(Xtr.reshape(len(Xtr), -1)).reshape(Xtr.shape)
            Xva_s = scaler.transform(Xva.reshape(len(Xva), -1)).reshape(Xva.shape)

            model = _build_lstm_model(
                input_shape=(seq_len, n_features),
                units=int(p["units"]),
                num_layers=int(p["num_layers"]),
                dropout=float(p["dropout"]),
                recurrent_dropout=float(p["recurrent_dropout"]),
                lr=float(p["lr"]),
                l2=float(p["l2"]),
            )

            es = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=int(p["patience"]),
                restore_best_weights=True,
                verbose=0,
            )

            model.fit(
                Xtr_s, ytr,
                validation_data=(Xva_s, yva),
                epochs=int(p["max_epochs"]),
                batch_size=int(p["batch_size"]),
                verbose=0,
                callbacks=[es],
            )

            pred = model.predict(Xva_s, verbose=0).reshape(-1)
            mses.append(mean_squared_error(yva, pred))

            tf.keras.backend.clear_session()

        return float(np.mean(mses))

    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    best_params = dict(study.best_params)

    # Refit best model on full tuning set with internal last-chunk validation (last 20%)
    _set_seed(seed)
    n_val_int = max(1, int(0.2 * n))
    tr_end = n - n_val_int
    Xtr, ytr = X_seq[:tr_end], y[:tr_end]
    Xva, yva = X_seq[tr_end:], y[tr_end:]

    scaler = StandardScaler().fit(Xtr.reshape(len(Xtr), -1))
    Xtr_s = scaler.transform(Xtr.reshape(len(Xtr), -1)).reshape(Xtr.shape)
    Xva_s = scaler.transform(Xva.reshape(len(Xva), -1)).reshape(Xva.shape)

    model = _build_lstm_model(
        input_shape=(seq_len, n_features),
        units=int(best_params["units"]),
        num_layers=int(best_params["num_layers"]),
        dropout=float(best_params["dropout"]),
        recurrent_dropout=float(best_params["recurrent_dropout"]),
        lr=float(best_params["lr"]),
        l2=float(best_params["l2"]),
    )

    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=int(best_params["patience"]),
        restore_best_weights=True,
        verbose=0,
    )

    model.fit(
        Xtr_s, ytr,
        validation_data=(Xva_s, yva),
        epochs=int(best_params["max_epochs"]),
        batch_size=int(best_params["batch_size"]),
        verbose=0,
        callbacks=[es],
    )

    # Attach scaler for convenience in experiments (optional)
    model._lstm_scaler = scaler  # type: ignore[attr-defined]

    return LSTMTuningResult(model=model, best_params=best_params, best_value=float(study.best_value), study=study)
