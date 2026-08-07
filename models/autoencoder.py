"""
Autoencoder for dimensionality reduction on flattened windows.

- fit_autoencoder: trains AE to reconstruct input
- encode: returns latent representation
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class AutoencoderResult:
    autoencoder: object
    encoder: object
    history: object


def fit_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    encoding_dim: int = 20,
    epochs: int = 50,
    batch_size: int = 16,
    patience: int = 10,
    random_state: int = 42,
) -> AutoencoderResult:
    import os
    os.environ["PYTHONHASHSEED"] = str(random_state)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(random_state)
    from tensorflow.keras import layers, models, callbacks

    input_dim = X_train.shape[1]
    enc_dim = int(min(encoding_dim, max(2, input_dim // 2)))

    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(max(enc_dim * 2, 8), activation="relu")(inp)
    latent = layers.Dense(enc_dim, activation="relu", name="latent")(x)
    x = layers.Dense(max(enc_dim * 2, 8), activation="relu")(latent)
    out = layers.Dense(input_dim, activation="linear")(x)

    auto = models.Model(inp, out)
    encoder = models.Model(inp, latent)

    auto.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)

    hist = auto.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[es],
    )
    return AutoencoderResult(autoencoder=auto, encoder=encoder, history=hist)


def encode(encoder, X: np.ndarray) -> np.ndarray:
    return np.asarray(encoder.predict(X, verbose=0))
