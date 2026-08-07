"""Autoencoder + downstream prediction with Lasso feature pre-selection.

Pipeline (starts from raw daily data, similar to exp_daily_to_monthly.py):
1. Load raw daily data
2. Lasso feature selection on daily data (train period only) → select subset of features
3. Build daily windows using only selected features
4. Flatten windows → (n_samples, window_size * n_selected_features)
5. Autoencoder on flattened selected features → latent representation
6. Forecast using latent features

Outputs:
- results/predictions/autoencoder_predictions.csv
- results/metrics/autoencoder_metrics.csv
- results/metrics/autoencoder_best_params.json
- results/metrics/autoencoder_selected_features.json
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from experiments._config import load_config
from features.technical_daily import read_daily_merged_csv, add_price_returns, build_daily_technical_features
from windows.build_daily_windows import build_daily_windows_for_monthly_target
from windows.flatten_windows import flatten_windows
from evaluation.metrics import regression_metrics
from evaluation.subperiod_eval import eval_by_subperiod

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from models.autoencoder import fit_autoencoder, encode

# New default tuning (HalvingRandomSearchCV)
from models.tuning_halving import tune_sklearn_model

# Legacy optuna (kept for compatibility)
from models.tuning_optuna import tune_sklearn_model_tss

from models.neural_models import fit_lstm_sequence

# LSTM tuning (HalvingRandomSearchCV)
from models.tuning_lstm_halving import tune_lstm_sequence as tune_lstm_halving_method

# Legacy LSTM tuning (Optuna)
from models.tuning_lstm_optuna import tune_lstm_sequence_tss


def _time_splits(n: int, train: float, val: float):
    n_train = int(np.floor(n * train))
    n_val = int(np.floor(n * val))
    return np.arange(0, n_train), np.arange(n_train, n_train + n_val), np.arange(n_train + n_val, n)


def _clip_preds(yhat: np.ndarray, lo: float = -0.5, hi: float = 0.5) -> np.ndarray:
    return np.clip(np.asarray(yhat, dtype=float), lo, hi)


def lasso_select_features_daily(
    daily_X: pd.DataFrame,
    monthly_target: pd.Series,
    train_end_date: pd.Timestamp,
    alpha: float = None,
    n_alphas: int = 50,
    max_iter: int = 20000,
    random_state: int = 42,
) -> dict:
    """
    Select features using Lasso on daily data aligned with monthly target.
    
    Parameters
    ----------
    daily_X : pd.DataFrame
        Daily predictor matrix with DatetimeIndex
    monthly_target : pd.Series
        Monthly target with month-start DatetimeIndex
    train_end_date : pd.Timestamp
        End of training period (for time-series split)
    alpha : float, optional
        If provided, use this alpha. Otherwise, use LassoCV to find optimal.
    
    Returns
    -------
    dict with:
        - selected_features: list of selected feature column names
        - alpha: the alpha used
        - n_selected: number of selected features
        - coefficients: Lasso coefficients for selected features
    """
    # Align daily data with monthly target for Lasso
    # For each month, use the mean of daily features in that month
    daily_X_numeric = daily_X.apply(pd.to_numeric, errors='coerce')
    
    # Resample daily to monthly (mean aggregation)
    X_monthly = daily_X_numeric.resample('MS').mean()
    
    # Align with target (shift target by -1 as we predict next month)
    y_aligned = monthly_target.shift(-1)
    
    # Get common dates
    common_dates = X_monthly.index.intersection(y_aligned.dropna().index)
    X_aligned = X_monthly.loc[common_dates]
    y_aligned = y_aligned.loc[common_dates]
    
    # Drop any remaining NaN
    mask = X_aligned.notna().all(axis=1) & y_aligned.notna()
    X_aligned = X_aligned.loc[mask]
    y_aligned = y_aligned.loc[mask]
    
    # Train/test split based on date
    train_mask = X_aligned.index <= train_end_date
    X_train = X_aligned.loc[train_mask]
    y_train = y_aligned.loc[train_mask]
    
    print(f"Lasso training data: {len(X_train)} months, {X_train.shape[1]} features")
    
    if len(X_train) < 10:
        raise ValueError(f"Not enough training data for Lasso: {len(X_train)} samples")
    
    # Standardize for Lasso
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    
    # Find optimal alpha if not provided
    if alpha is None:
        lcv = LassoCV(n_alphas=n_alphas, max_iter=max_iter, random_state=random_state, cv=5)
        lcv.fit(X_train_s, y_train.values)
        alpha = float(lcv.alpha_)
        print(f"LassoCV selected alpha = {alpha:.6f}")
    
    # Fit Lasso with chosen alpha
    lasso = Lasso(alpha=alpha, max_iter=max_iter, random_state=random_state)
    lasso.fit(X_train_s, y_train.values)
    
    # Get selected feature names (non-zero coefficients)
    coefs = pd.Series(lasso.coef_, index=X_train.columns)
    selected_mask = coefs.abs() > 0
    selected_features = coefs[selected_mask].index.tolist()
    
    if len(selected_features) == 0:
        print(f"Warning: Lasso selected 0 features with alpha={alpha}. Using top 10 by |coef|.")
        top_k = min(10, len(coefs))
        selected_features = coefs.abs().nlargest(top_k).index.tolist()
    
    # Get coefficients for selected features
    selected_coefs = {name: float(coefs[name]) for name in selected_features}
    
    print(f"Lasso selected {len(selected_features)} / {len(coefs)} features")
    
    return {
        "selected_features": selected_features,
        "alpha": alpha,
        "n_selected": len(selected_features),
        "coefficients": selected_coefs,
        "scaler": scaler,
        "model": lasso,
    }


def run():
    cfg = load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = res_dir / "predictions"
    met_dir = res_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    ticker = cfg["data"]["ticker"]
    close_col = cfg["data"]["close_col"]
    benchmark = cfg["data"]["benchmark"]
    window_size = int(cfg["data"]["window_size"])

    # =========================================================================
    # STEP 1: Load raw daily data
    # =========================================================================
    print("\n=== Step 1: Load Daily Data ===")
    
    daily = read_daily_merged_csv(cfg["paths"]["raw_csv"])
    daily = add_price_returns(daily, tickers={ticker: close_col, benchmark: benchmark})
    daily = build_daily_technical_features(daily, ticker=ticker, benchmark=benchmark)
    
    print(f"Daily data shape: {daily.shape}")
    print(f"Date range: {daily.index.min()} to {daily.index.max()}")
    
    # Build predictor matrix (drop close columns to avoid leakage)
    close_cols = [col for col in daily.columns if col.endswith("_CLOSE")]
    drop_cols = [close_col, benchmark] + [c for c in close_cols if c != close_col]
    daily_X = daily.drop(columns=[c for c in drop_cols if c in daily.columns], errors="ignore")
    daily_X = daily_X.apply(pd.to_numeric, errors='coerce')
    
    # Build monthly target
    daily_price = daily[close_col]
    daily_price.index = pd.to_datetime(daily_price.index)
    monthly_target = daily_price.resample('MS').first().pct_change()
    
    print(f"Predictor matrix shape: {daily_X.shape}")
    print(f"Monthly target shape: {monthly_target.dropna().shape}")
    
    # =========================================================================
    # STEP 2: Determine train end date for Lasso selection
    # =========================================================================
    # First build windows with ALL features to get date alignment
    print("\n=== Step 2: Build Initial Windows (for date alignment) ===")
    
    result_full = build_daily_windows_for_monthly_target(
        daily_df=daily_X,
        monthly_target=monthly_target,
        window_size=window_size,
        require_full_window=True,
        shift_target_by=-1,
    )
    
    n = len(result_full.y)
    train_idx, val_idx, test_idx = _time_splits(n, cfg["splits"]["train"], cfg["splits"]["val"])
    
    # Get train end date from window dates
    train_dates = result_full.dates[train_idx]
    train_end_date = pd.Timestamp(train_dates[-1])
    
    print(f"Total samples: {n}")
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print(f"Train end date: {train_end_date}")
    
    # =========================================================================
    # STEP 3: Lasso feature selection on daily data (train period only)
    # =========================================================================
    print("\n=== Step 3: Lasso Feature Selection ===")
    
    lasso_cfg = cfg.get("lasso_selection", {})
    lasso_alpha = lasso_cfg.get("alpha", None)
    
    lasso_result = lasso_select_features_daily(
        daily_X=daily_X,
        monthly_target=monthly_target,
        train_end_date=train_end_date,
        alpha=lasso_alpha,
    )
    
    selected_features = lasso_result["selected_features"]
    print(f"Selected features: {selected_features[:10]}..." if len(selected_features) > 10 else f"Selected features: {selected_features}")
    
    # =========================================================================
    # STEP 4: Filter daily data to selected features and rebuild windows
    # =========================================================================
    print("\n=== Step 4: Build Windows with Selected Features ===")
    
    daily_X_selected = daily_X[selected_features]
    print(f"Filtered daily data shape: {daily_X_selected.shape}")
    
    # Rebuild windows with only selected features
    result = build_daily_windows_for_monthly_target(
        daily_df=daily_X_selected,
        monthly_target=monthly_target,
        window_size=window_size,
        require_full_window=True,
        shift_target_by=-1,
    )
    
    Xw = result.X
    y = result.y
    dates = result.dates
    feature_names = result.feature_names
    
    print(f"Windows shape: {Xw.shape} (samples, window_size, n_selected_features)")
    
    # =========================================================================
    # STEP 5: Flatten windows
    # =========================================================================
    print("\n=== Step 5: Flatten Windows ===")
    
    X_flat = flatten_windows(Xw)
    print(f"Flattened shape: {X_flat.shape}")
    
    # Handle NaN
    valid_mask = ~np.isnan(X_flat).any(axis=1) & ~np.isnan(y)
    X_flat = X_flat[valid_mask]
    y = y[valid_mask]
    dates = dates[valid_mask]
    Xw = Xw[valid_mask]
    
    print(f"After NaN removal: {X_flat.shape}")
    
    # Re-split after NaN removal
    n = len(y)
    train_idx, val_idx, test_idx = _time_splits(n, cfg["splits"]["train"], cfg["splits"]["val"])
    
    X_train, y_train = X_flat[train_idx], y[train_idx]
    X_val, y_val = X_flat[val_idx], y[val_idx]
    X_test, y_test = X_flat[test_idx], y[test_idx]
    d_test = dates[test_idx]

    # =========================================================================
    # STEP 6: Autoencoder on flattened selected features
    # =========================================================================
    print("\n=== Step 6: Autoencoder ===")
    
    # Autoencoder preprocessing
    mm = MinMaxScaler().fit(X_train)
    X_train_mm, X_val_mm, X_test_mm = mm.transform(X_train), mm.transform(X_val), mm.transform(X_test)

    ae_cfg = cfg["models"]["autoencoder"]
    
    # Adjust encoding_dim based on input size
    input_dim = X_flat.shape[1]
    encoding_dim = min(ae_cfg.get("encoding_dim", 32), max(8, input_dim // 4))
    print(f"Input dim: {input_dim}, Encoding dim: {encoding_dim}")
    
    ae_res = fit_autoencoder(
        X_train_mm, X_val_mm,
        encoding_dim=encoding_dim,
        epochs=ae_cfg["epochs"],
        batch_size=ae_cfg["batch_size"],
        patience=ae_cfg["patience"],
        random_state=ae_cfg["random_state"],
    )

    Z_train = encode(ae_res.encoder, X_train_mm)
    Z_val = encode(ae_res.encoder, X_val_mm)
    Z_test = encode(ae_res.encoder, X_test_mm)
    
    print(f"Latent shape: {Z_train.shape}")

    z_scaler = StandardScaler().fit(Z_train)
    Z_train_s, Z_val_s, Z_test_s = z_scaler.transform(Z_train), z_scaler.transform(Z_val), z_scaler.transform(Z_test)

    Z_tune = np.concatenate([Z_train, Z_val], axis=0)
    Z_tune_s = np.concatenate([Z_train_s, Z_val_s], axis=0)
    y_tune = np.concatenate([y_train, y_val], axis=0)

    # =========================================================================
    # STEP 7: Forecast using latent features
    # =========================================================================
    print("\n=== Step 7: Forecast ===")
    
    # Determine tuning method
    tuning_cfg = cfg.get("tuning", {})
    tuning_method = tuning_cfg.get("method", "halving")
    use_optuna = (tuning_method == "optuna") or bool(cfg.get("optuna", {}).get("enabled", False))
    best_params_out = {}

    preds = pd.DataFrame({"date": pd.to_datetime(d_test), "y_true": y_test})
    results = []

    # RF latent
    print("Training RF...")
    if use_optuna:
        tr = tune_sklearn_model_tss("rf", Z_tune, y_tune, cfg)
        best_params_out["rf_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["rf_latent"] = tr.model.predict(Z_test)
    elif tuning_method != "none":
        tr = tune_sklearn_model("rf", Z_tune, y_tune, cfg)
        best_params_out["rf_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["rf_latent"] = tr.model.predict(Z_test)
    else:
        from models.tree_models import fit_random_forest
        rf = fit_random_forest(Z_train, y_train, **cfg["models"]["rf"])
        preds["rf_latent"] = rf.predict(Z_test)
    results.append({"model": "rf_latent", **regression_metrics(y_test, preds["rf_latent"].values)})

    # GBR latent
    print("Training GBR...")
    if use_optuna:
        tr = tune_sklearn_model_tss("gbr", Z_tune, y_tune, cfg)
        best_params_out["gbr_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["gbr_latent"] = tr.model.predict(Z_test)
    elif tuning_method != "none":
        tr = tune_sklearn_model("gbr", Z_tune, y_tune, cfg)
        best_params_out["gbr_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["gbr_latent"] = tr.model.predict(Z_test)
    else:
        from models.tree_models import fit_gradient_boosting
        gbr = fit_gradient_boosting(Z_train, y_train, **cfg["models"]["gbr"])
        preds["gbr_latent"] = gbr.predict(Z_test)
    results.append({"model": "gbr_latent", **regression_metrics(y_test, preds["gbr_latent"].values)})

    # Lasso latent
    print("Training Lasso...")
    if use_optuna:
        tr = tune_sklearn_model_tss("lasso", Z_tune_s, y_tune, cfg)
        best_params_out["lasso_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["lasso_latent"] = tr.model.predict(Z_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("lasso", Z_tune_s, y_tune, cfg)
        best_params_out["lasso_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["lasso_latent"] = tr.model.predict(Z_test_s)
    else:
        from sklearn.linear_model import Lasso as LassoReg
        lasso_pred = LassoReg(alpha=0.001, max_iter=20000, random_state=42)
        lasso_pred.fit(Z_train_s, y_train)
        preds["lasso_latent"] = lasso_pred.predict(Z_test_s)
    results.append({"model": "lasso_latent", **regression_metrics(y_test, preds["lasso_latent"].values)})

    # KRR latent
    print("Training KRR...")
    if use_optuna:
        tr = tune_sklearn_model_tss("krr", Z_tune_s, y_tune, cfg)
        best_params_out["krr_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["krr_latent"] = tr.model.predict(Z_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("krr", Z_tune_s, y_tune, cfg)
        best_params_out["krr_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["krr_latent"] = tr.model.predict(Z_test_s)
    else:
        from models.linear_models import fit_kernel_ridge_rbf
        krr_cfg = cfg["models"]["krr"]
        krr = fit_kernel_ridge_rbf(Z_train_s, y_train, alpha=krr_cfg["alpha"], gamma=krr_cfg["gamma"])
        preds["krr_latent"] = krr.predict(Z_test_s)
    results.append({"model": "krr_latent", **regression_metrics(y_test, preds["krr_latent"].values)})

    # SVR latent
    print("Training SVR...")
    if use_optuna:
        tr = tune_sklearn_model_tss("svr_rbf", Z_tune_s, y_tune, cfg)
        best_params_out["svr_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["svr_latent"] = tr.model.predict(Z_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("svr_rbf", Z_tune_s, y_tune, cfg)
        best_params_out["svr_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["svr_latent"] = tr.model.predict(Z_test_s)
    else:
        from models.linear_models import fit_svr_rbf
        svr = fit_svr_rbf(Z_train_s, y_train, **cfg["models"]["svr_rbf"])
        preds["svr_latent"] = svr.predict(Z_test_s)
    results.append({"model": "svr_latent", **regression_metrics(y_test, preds["svr_latent"].values)})

    # SVR Poly latent
    print("Training SVR Poly...")
    if use_optuna:
        tr = tune_sklearn_model_tss("svr_poly", Z_tune_s, y_tune, cfg)
        best_params_out["svr_poly_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["svr_poly_latent"] = tr.model.predict(Z_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("svr_poly", Z_tune_s, y_tune, cfg)
        best_params_out["svr_poly_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["svr_poly_latent"] = tr.model.predict(Z_test_s)
    else:
        from sklearn.svm import SVR
        svr_p = SVR(kernel="poly", **{k: v for k, v in cfg["models"]["svr_poly"].items() if k != "gamma"})
        svr_p.fit(Z_train_s, y_train)
        preds["svr_poly_latent"] = svr_p.predict(Z_test_s)
    results.append({"model": "svr_poly_latent", **regression_metrics(y_test, preds["svr_poly_latent"].values)})

    # NN2 latent (2-layer, scale y)
    print("Training NN2...")
    try:
        y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tune_s = y_scaler.transform(y_tune.reshape(-1, 1)).ravel()

        if use_optuna:
            tr = tune_sklearn_model_tss("nn2", Z_tune_s, y_tune_s, cfg)
            best_params_out["nn2_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
            yhat_s = tr.model.predict(Z_test_s)
        elif tuning_method != "none":
            tr = tune_sklearn_model("nn2", Z_tune_s, y_tune_s, cfg)
            best_params_out["nn2_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
            yhat_s = tr.model.predict(Z_test_s)
        else:
            from models.neural_models import fit_mlp
            nn2_cfg = cfg["models"]["nn2"]
            y_train_s = y_scaler.transform(y_train.reshape(-1, 1)).ravel()
            mlp = fit_mlp(Z_train_s, y_train_s, hidden_layers=nn2_cfg["hidden_layers"], max_iter=nn2_cfg["max_iter"], random_state=nn2_cfg["random_state"])
            yhat_s = mlp.predict(Z_test_s)

        yhat = y_scaler.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["nn2_latent"] = _clip_preds(yhat)
        results.append({"model": "nn2_latent", **regression_metrics(y_test, preds["nn2_latent"].values)})
    except Exception as e:
        preds["nn2_latent"] = np.nan
        results.append({"model": "nn2_latent", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # NN3 latent (3-layer, scale y)
    print("Training NN3...")
    try:
        y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tune_s = y_scaler.transform(y_tune.reshape(-1, 1)).ravel()

        if use_optuna:
            tr = tune_sklearn_model_tss("nn3", Z_tune_s, y_tune_s, cfg)
            best_params_out["nn3_latent"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
            yhat_s = tr.model.predict(Z_test_s)
        elif tuning_method != "none":
            tr = tune_sklearn_model("nn3", Z_tune_s, y_tune_s, cfg)
            best_params_out["nn3_latent"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
            yhat_s = tr.model.predict(Z_test_s)
        else:
            from models.neural_models import fit_mlp
            nn3_cfg = cfg["models"]["nn3"]
            y_train_s = y_scaler.transform(y_train.reshape(-1, 1)).ravel()
            mlp = fit_mlp(Z_train_s, y_train_s, hidden_layers=nn3_cfg["hidden_layers"], max_iter=nn3_cfg["max_iter"], random_state=nn3_cfg["random_state"])
            yhat_s = mlp.predict(Z_test_s)

        yhat = y_scaler.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["nn3_latent"] = _clip_preds(yhat)
        results.append({"model": "nn3_latent", **regression_metrics(y_test, preds["nn3_latent"].values)})
    except Exception as e:
        preds["nn3_latent"] = np.nan
        results.append({"model": "nn3_latent", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # LSTM on selected-feature windows (scale y, tune if enabled)
    print("Training LSTM...")
    try:
        Xw_train, Xw_val, Xw_test = Xw[train_idx], Xw[val_idx], Xw[test_idx]
        Xw_tune = np.concatenate([Xw_train, Xw_val], axis=0)
        y_tune_seq = np.concatenate([y_train, y_val], axis=0)

        y_scaler_lstm = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tune_ls = y_scaler_lstm.transform(y_tune_seq.reshape(-1, 1)).ravel()

        xw_scaler = StandardScaler().fit(Xw_tune.reshape(len(Xw_tune), -1))
        Xw_tune_s = xw_scaler.transform(Xw_tune.reshape(len(Xw_tune), -1)).reshape(Xw_tune.shape)
        Xw_test_s = xw_scaler.transform(Xw_test.reshape(len(Xw_test), -1)).reshape(Xw_test.shape)

        if use_optuna:
            tr = tune_lstm_sequence_tss(Xw_tune_s, y_tune_ls, cfg)
            best_params_out["lstm"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        elif tuning_method != "none":
            tr = tune_lstm_halving_method(Xw_tune_s, y_tune_ls, cfg)
            best_params_out["lstm"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}

        if use_optuna or tuning_method != "none":
            # For optuna, need to refit; for halving, model is ready
            if use_optuna:
                n_t = len(Xw_tune_s)
                n_val_int = max(1, int(0.2 * n_t))
                Xtr_s, Xva_s = Xw_tune_s[:-n_val_int], Xw_tune_s[-n_val_int:]
                ytr_s, yva_s = y_tune_ls[:-n_val_int], y_tune_ls[-n_val_int:]

                lstm = fit_lstm_sequence(
                    Xtr_s, ytr_s,
                    Xva_s, yva_s,
                    epochs=int(tr.best_params.get("max_epochs", ae_cfg.get("epochs", 50))),
                    batch_size=int(tr.best_params.get("batch_size", ae_cfg.get("batch_size", 16))),
                    patience=int(tr.best_params.get("patience", ae_cfg.get("patience", 10))),
                )
            else:
                # Halving already has fitted model
                lstm = tr.model

            yhat_s = lstm.predict(Xw_test_s).reshape(-1)
        else:
            # No tuning: use fixed config params
            Xw_train_s = Xw_tune_s[:len(Xw_train)]
            Xw_val_s = Xw_tune_s[len(Xw_train):]
            y_train_ls = y_scaler_lstm.transform(y_train.reshape(-1, 1)).ravel()
            y_val_ls = y_scaler_lstm.transform(y_val.reshape(-1, 1)).ravel()
            lstm = fit_lstm_sequence(Xw_train_s, y_train_ls, Xw_val_s, y_val_ls,
                                    epochs=int(ae_cfg.get("epochs", 50)),
                                    batch_size=int(ae_cfg.get("batch_size", 16)),
                                    patience=int(ae_cfg.get("patience", 10)))
            yhat_s = lstm.predict(Xw_test_s, verbose=0).reshape(-1)

        yhat = y_scaler_lstm.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["lstm"] = _clip_preds(yhat)
        results.append({"model": "lstm", **regression_metrics(y_test, preds["lstm"].values)})
    except Exception as e:
        preds["lstm"] = np.nan
        results.append({"model": "lstm", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # =========================================================================
    # Save results
    # =========================================================================
    print("\n=== Saving Results ===")
    
    preds_path = pred_dir / "autoencoder_predictions.csv"
    preds.to_csv(preds_path, index=False)
    print(f"Predictions saved to {preds_path}")

    # Subperiod evaluation
    sub_eval = {}
    model_cols = ["rf_latent", "gbr_latent", "lasso_latent", "krr_latent", "svr_latent",
                  "svr_poly_latent", "nn2_latent", "nn3_latent", "lstm"]
    for m in model_cols:
        if m in preds.columns:
            if preds[m].isna().any():
                print(f"Warning: Skipping {m} subperiod eval - contains {preds[m].isna().sum()} NaN values")
                sub_eval[m] = {"error": "NaN predictions"}
            else:
                sub_eval[m] = eval_by_subperiod(y_test, preds[m].values, d_test, cfg["evaluation"]["subperiods"])

    # Build metrics with full + subperiod rows
    all_rows = []
    for r in results:
        all_rows.append({"period": "full", **r})
    for m in model_cols:
        if m in sub_eval and isinstance(sub_eval[m], dict) and "error" not in sub_eval[m]:
            for period_name, metrics_dict in sub_eval[m].items():
                all_rows.append({"period": period_name, "model": m, **metrics_dict})

    met = pd.DataFrame(all_rows).sort_values(["model", "period"])
    met_path = met_dir / "autoencoder_metrics.csv"
    met.to_csv(met_path, index=False)
    print(f"Metrics saved to {met_path}")

    with open(met_dir / "autoencoder_subperiod.json", "w", encoding="utf-8") as f:
        json.dump(sub_eval, f, indent=2, default=str)

    # Save selected features info
    n_original = len(daily_X.columns)
    selected_features_info = {
        "alpha": lasso_result["alpha"],
        "n_selected": lasso_result["n_selected"],
        "n_original": n_original,
        "selected_features": lasso_result["selected_features"],
        "coefficients": lasso_result["coefficients"],
        "flattened_dim_before": window_size * n_original,
        "flattened_dim_after": X_flat.shape[1],
        "encoding_dim": encoding_dim,
    }
    with open(met_dir / "autoencoder_selected_features.json", "w", encoding="utf-8") as f:
        json.dump(selected_features_info, f, indent=2, default=str)
    print(f"Selected features saved to {met_dir / 'autoencoder_selected_features.json'}")

    if best_params_out:
        with open(met_dir / "autoencoder_best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params_out, f, indent=2, default=str)

    return preds_path, met_path


if __name__ == "__main__":
    run()
