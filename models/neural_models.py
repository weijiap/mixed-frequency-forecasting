"""
Neural models.

- MLPRegressor (fast, sklearn)
- Keras LSTM (optional; requires tensorflow)
"""

from __future__ import annotations
from typing import List
import numpy as np
from sklearn.neural_network import MLPRegressor


def fit_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_layers: List[int] = [64, 32],
    max_iter: int = 2000,
    random_state: int = 42,
) -> MLPRegressor:
    m = MLPRegressor(
        hidden_layer_sizes=tuple(hidden_layers),
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        random_state=random_state,
        early_stopping=True,
        n_iter_no_change=20,
    )
    m.fit(X_train, y_train)
    return m


def fit_lstm_sequence(
    X_train_seq: np.ndarray,
    y_train: np.ndarray,
    X_val_seq: np.ndarray,
    y_val: np.ndarray,
    lstm_units: int = 32,
    dense_units: int = 16,
    epochs: int = 50,
    batch_size: int = 16,
    patience: int = 10,
    random_state: int = 42,
):
    import os
    os.environ["PYTHONHASHSEED"] = str(random_state)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(random_state)
    from tensorflow.keras import layers, models, callbacks

    model = models.Sequential([
        layers.Input(shape=(X_train_seq.shape[1], X_train_seq.shape[2])),
        layers.LSTM(lstm_units),
        layers.Dense(dense_units, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    model.fit(
        X_train_seq, y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[es],
    )
    return model
