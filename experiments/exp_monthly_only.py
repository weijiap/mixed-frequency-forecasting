"""Monthly-only prediction using monthly_data_<TICKER>.csv, with Optuna+TimeSeriesSplit tuning + LSTM baseline.

Adds:
- LSTM trained on sequences of length `seq_len_monthly` (default 12 months),
  predicting next-month return.
Outputs:
- results/predictions/monthly_only_predictions.csv
- results/metrics/monthly_only_metrics.csv
- results/metrics/monthly_only_best_params.json (if optuna enabled)
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from experiments._config import load_config
from evaluation.metrics import regression_metrics
from evaluation.subperiod_eval import eval_by_subperiod
from models.baselines import historical_mean_fit, historical_mean_predict, ar1_forecast
from models.tree_models import fit_random_forest, fit_gradient_boosting
from models.linear_models import fit_lasso_with_val, fit_kernel_ridge_rbf, fit_svr_rbf
from models.neural_models import fit_mlp, fit_lstm_sequence

# New default tuning (HalvingRandomSearchCV)
from models.tuning_halving import tune_sklearn_model

# LSTM tuning (HalvingRandomSearchCV)
from models.tuning_lstm_halving import tune_lstm_sequence as tune_lstm_halving_method

# Legacy tuning (Optuna)
from models.tuning_optuna import tune_sklearn_model_tss
from models.tuning_lstm_optuna import tune_lstm_sequence_tss

from sklearn.preprocessing import StandardScaler


def _time_splits(n: int, train: float, val: float):
    n_train = int(np.floor(n * train))
    n_val = int(np.floor(n * val))
    return np.arange(0, n_train), np.arange(n_train, n_train + n_val), np.arange(n_train + n_val, n)


def _build_monthly_sequences(X: np.ndarray, y: np.ndarray, dates: np.ndarray, seq_len: int):
    """
    X: (T, p) monthly features
    y: (T,) target aligned with X rows (next-month return already shifted)
    Returns:
      X_seq: (T-seq_len+1, seq_len, p)
      y_seq: (T-seq_len+1,)
      d_seq: dates aligned to the END of each input sequence (i.e., prediction date index)
    """
    T = X.shape[0]
    if T <= seq_len:
        raise ValueError(f"Not enough monthly observations ({T}) for seq_len={seq_len}.")
    X_seq = np.stack([X[i-seq_len+1:i+1] for i in range(seq_len-1, T)], axis=0)
    y_seq = y[seq_len-1:]
    d_seq = dates[seq_len-1:]
    return X_seq, y_seq, d_seq


def run():
    cfg = load_config()
    ticker = cfg["data"]["ticker"]
    close_col = cfg["data"]["close_col"]

    res_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = res_dir / "predictions"
    met_dir = res_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Load raw daily data and resample to monthly (like exp_autoencoder.py)
    # =========================================================================
    print("=== Loading and resampling daily data to monthly ===")
    
    from features.technical_daily import read_daily_merged_csv
    
    daily = read_daily_merged_csv(cfg["paths"]["raw_csv"])
    daily = daily.apply(pd.to_numeric, errors='coerce')
    
    # Resample to monthly (first observation of each month)
    df = daily.resample('MS').first()
    
    # Create monthly return target
    if close_col not in df.columns:
        raise ValueError(f"close_col '{close_col}' not found in daily data.")
    
    target_col = f"{ticker}_monthly_return"
    df[target_col] = df[close_col].pct_change()
    
    # Drop close columns to avoid leakage
    close_cols = [c for c in df.columns if c.endswith("_CLOSE")]
    df = df.drop(columns=[c for c in close_cols if c in df.columns], errors="ignore")
    
    print(f"Monthly data shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")

    # predict next-month return
    y = df[target_col].shift(-1)
    X = df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce")
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[mask], y.loc[mask]
    dates = X.index.to_numpy()

    X_arr = X.values
    y_arr = y.values.astype(float)
    
    print(f"After NaN removal: {len(y_arr)} samples, {X_arr.shape[1]} features")

    n = len(y_arr)
    train_idx, val_idx, test_idx = _time_splits(n, cfg["splits"]["train"], cfg["splits"]["val"])

    X_train, y_train = X_arr[train_idx], y_arr[train_idx]
    X_val, y_val = X_arr[val_idx], y_arr[val_idx]
    X_test, y_test = X_arr[test_idx], y_arr[test_idx]
    d_test = dates[test_idx]

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_val_s, X_test_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    X_tune = np.concatenate([X_train, X_val], axis=0)
    y_tune = np.concatenate([y_train, y_val], axis=0)
    X_tune_s = np.concatenate([X_train_s, X_val_s], axis=0)

    # Determine tuning method
    tuning_cfg = cfg.get("tuning", {})
    tuning_method = tuning_cfg.get("method", "halving")
    use_optuna = (tuning_method == "optuna") or bool(cfg.get("optuna", {}).get("enabled", False))
    best_params_out = {}

    preds = pd.DataFrame({"date": pd.to_datetime(d_test), "y_true": y_test})
    results = []

    # Baselines
    mu = historical_mean_fit(y_train)
    preds["hist_mean"] = historical_mean_predict(mu, len(y_test))
    results.append({"model": "hist_mean", **regression_metrics(y_test, preds["hist_mean"].values)})

    preds["ar1"] = ar1_forecast(np.concatenate([y_train, y_val]), steps=len(y_test))
    results.append({"model": "ar1", **regression_metrics(y_test, preds["ar1"].values)})

    # RF (unscaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("rf", X_tune, y_tune, cfg)
        best_params_out["rf"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["rf"] = tr.model.predict(X_test)
    elif tuning_method != "none":
        tr = tune_sklearn_model("rf", X_tune, y_tune, cfg)
        best_params_out["rf"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["rf"] = tr.model.predict(X_test)
    else:
        rf = fit_random_forest(X_train, y_train, **cfg["models"]["rf"])
        preds["rf"] = rf.predict(X_test)
    results.append({"model": "rf", **regression_metrics(y_test, preds["rf"].values)})

    # GBR (unscaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("gbr", X_tune, y_tune, cfg)
        best_params_out["gbr"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["gbr"] = tr.model.predict(X_test)
    elif tuning_method != "none":
        tr = tune_sklearn_model("gbr", X_tune, y_tune, cfg)
        best_params_out["gbr"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["gbr"] = tr.model.predict(X_test)
    else:
        gbr = fit_gradient_boosting(X_train, y_train, **cfg["models"]["gbr"])
        preds["gbr"] = gbr.predict(X_test)
    results.append({"model": "gbr", **regression_metrics(y_test, preds["gbr"].values)})

    # Lasso (scaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("lasso", X_tune_s, y_tune, cfg)
        best_params_out["lasso"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["lasso"] = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("lasso", X_tune_s, y_tune, cfg)
        best_params_out["lasso"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["lasso"] = tr.model.predict(X_test_s)
    else:
        lasso = fit_lasso_with_val(X_train_s, y_train, X_val_s, y_val, alphas=cfg["models"]["lasso"]["alphas"])
        preds["lasso"] = lasso.predict(X_test_s)
    results.append({"model": "lasso", **regression_metrics(y_test, preds["lasso"].values)})

    # KRR (scaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("krr", X_tune_s, y_tune, cfg)
        best_params_out["krr"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["krr_rbf"] = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("krr", X_tune_s, y_tune, cfg)
        best_params_out["krr"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["krr_rbf"] = tr.model.predict(X_test_s)
    else:
        krr_cfg = cfg["models"]["krr"]
        krr = fit_kernel_ridge_rbf(X_train_s, y_train, alpha=krr_cfg["alpha"], gamma=krr_cfg["gamma"])
        preds["krr_rbf"] = krr.predict(X_test_s)
    results.append({"model": "krr_rbf", **regression_metrics(y_test, preds["krr_rbf"].values)})

    # SVR (scaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("svr_rbf", X_tune_s, y_tune, cfg)
        best_params_out["svr_rbf"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["svr_rbf"] = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("svr_rbf", X_tune_s, y_tune, cfg)
        best_params_out["svr_rbf"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["svr_rbf"] = tr.model.predict(X_test_s)
    else:
        svr = fit_svr_rbf(X_train_s, y_train, **cfg["models"]["svr_rbf"])
        preds["svr_rbf"] = svr.predict(X_test_s)
    results.append({"model": "svr_rbf", **regression_metrics(y_test, preds["svr_rbf"].values)})

    # SVR Poly (scaled)
    if use_optuna:
        tr = tune_sklearn_model_tss("svr_poly", X_tune_s, y_tune, cfg)
        best_params_out["svr_poly"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        preds["svr_poly"] = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("svr_poly", X_tune_s, y_tune, cfg)
        best_params_out["svr_poly"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        preds["svr_poly"] = tr.model.predict(X_test_s)
    else:
        from sklearn.svm import SVR
        svr_p = SVR(kernel="poly", **{k: v for k, v in cfg["models"]["svr_poly"].items() if k != "gamma"})
        svr_p.fit(X_train_s, y_train)
        preds["svr_poly"] = svr_p.predict(X_test_s)
    results.append({"model": "svr_poly", **regression_metrics(y_test, preds["svr_poly"].values)})

    # NN2 (2-layer, scaled features AND scaled target)
    y_scaler_nn = StandardScaler().fit(y_train.reshape(-1, 1))
    y_tune_s = y_scaler_nn.transform(y_tune.reshape(-1, 1)).ravel()
    y_train_s_nn = y_scaler_nn.transform(y_train.reshape(-1, 1)).ravel()

    if use_optuna:
        tr = tune_sklearn_model_tss("nn2", X_tune_s, y_tune_s, cfg)
        best_params_out["nn2"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        yhat_s = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("nn2", X_tune_s, y_tune_s, cfg)
        best_params_out["nn2"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        yhat_s = tr.model.predict(X_test_s)
    else:
        nn2_cfg = cfg["models"]["nn2"]
        mlp = fit_mlp(X_train_s, y_train_s_nn, hidden_layers=nn2_cfg["hidden_layers"], max_iter=nn2_cfg["max_iter"], random_state=nn2_cfg["random_state"])
        yhat_s = mlp.predict(X_test_s)
    preds["nn2"] = y_scaler_nn.inverse_transform(yhat_s.reshape(-1, 1)).ravel()
    results.append({"model": "nn2", **regression_metrics(y_test, preds["nn2"])})

    # NN3 (3-layer, scaled features AND scaled target)
    if use_optuna:
        tr = tune_sklearn_model_tss("nn3", X_tune_s, y_tune_s, cfg)
        best_params_out["nn3"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
        yhat_s = tr.model.predict(X_test_s)
    elif tuning_method != "none":
        tr = tune_sklearn_model("nn3", X_tune_s, y_tune_s, cfg)
        best_params_out["nn3"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
        yhat_s = tr.model.predict(X_test_s)
    else:
        nn3_cfg = cfg["models"]["nn3"]
        mlp = fit_mlp(X_train_s, y_train_s_nn, hidden_layers=nn3_cfg["hidden_layers"], max_iter=nn3_cfg["max_iter"], random_state=nn3_cfg["random_state"])
        yhat_s = mlp.predict(X_test_s)
    preds["nn3"] = y_scaler_nn.inverse_transform(yhat_s.reshape(-1, 1)).ravel()
    results.append({"model": "nn3", **regression_metrics(y_test, preds["nn3"])})

    # ---- LSTM on monthly sequences (with tuning) ----
    seq_len = int(cfg.get("data", {}).get("seq_len_monthly", 12))
    try:
        X_seq, y_seq, d_seq = _build_monthly_sequences(X_arr, y_arr, dates, seq_len=seq_len)

        # split on sequence index (still time-ordered)
        nseq = len(y_seq)
        tr_i, va_i, te_i = _time_splits(nseq, cfg["splits"]["train"], cfg["splits"]["val"])

        Xtr, ytr = X_seq[tr_i], y_seq[tr_i]
        Xva, yva = X_seq[va_i], y_seq[va_i]
        Xte, yte = X_seq[te_i], y_seq[te_i]
        dte = d_seq[te_i]

        # scale features using train only (flatten -> scale -> reshape)
        p = Xtr.shape[2]
        ss = StandardScaler().fit(Xtr.reshape(len(Xtr), -1))
        Xtr_s = ss.transform(Xtr.reshape(len(Xtr), -1)).reshape(len(Xtr), seq_len, p)
        Xva_s = ss.transform(Xva.reshape(len(Xva), -1)).reshape(len(Xva), seq_len, p)
        Xte_s = ss.transform(Xte.reshape(len(Xte), -1)).reshape(len(Xte), seq_len, p)

        # Combine train + val for tuning
        X_tune_seq = np.concatenate([Xtr_s, Xva_s], axis=0)
        y_tune_seq = np.concatenate([ytr, yva], axis=0)

        ae_cfg = cfg["models"]["autoencoder"]  # reuse epochs/patience defaults

        if use_optuna:
            tr = tune_lstm_sequence_tss(X_tune_seq, y_tune_seq, cfg)
            best_params_out["lstm"] = {"best_value_mse": tr.best_value, "best_params": tr.best_params}
            # Refit with best params
            n_t = len(X_tune_seq)
            n_val_int = max(1, int(0.2 * n_t))
            Xtr_refit, Xva_refit = X_tune_seq[:-n_val_int], X_tune_seq[-n_val_int:]
            ytr_refit, yva_refit = y_tune_seq[:-n_val_int], y_tune_seq[-n_val_int:]
            lstm = fit_lstm_sequence(
                Xtr_refit, ytr_refit,
                Xva_refit, yva_refit,
                epochs=int(tr.best_params.get("max_epochs", ae_cfg.get("epochs", 50))),
                batch_size=int(tr.best_params.get("batch_size", ae_cfg.get("batch_size", 16))),
                patience=int(tr.best_params.get("patience", ae_cfg.get("patience", 10))),
            )
            p_lstm = lstm.predict(Xte_s, verbose=0).reshape(-1)  # Keras model needs verbose
        elif tuning_method != "none":
            tr = tune_lstm_halving_method(X_tune_seq, y_tune_seq, cfg)
            best_params_out["lstm"] = {"best_value_mse": tr.best_score, "best_params": tr.best_params}
            lstm = tr.model  # Halving already has fitted model (LSTMWrapper)
            p_lstm = lstm.predict(Xte_s).reshape(-1)  # LSTMWrapper doesn't need verbose
        else:
            lstm = fit_lstm_sequence(
                Xtr_s, ytr,
                Xva_s, yva,
                epochs=int(ae_cfg.get("epochs", 50)),
                batch_size=int(ae_cfg.get("batch_size", 16)),
                patience=int(ae_cfg.get("patience", 10)),
            )
            p_lstm = lstm.predict(Xte_s, verbose=0).reshape(-1)  # Keras model needs verbose

        # Align LSTM test dates to the same d_test index set:
        # We'll merge by date; for dates not in LSTM test (because of seq_len), leave NaN.
        lstm_df = pd.DataFrame({"date": pd.to_datetime(dte), "lstm": p_lstm})
        preds = preds.merge(lstm_df, on="date", how="left")
        # metrics computed on overlap only
        mask_lstm = preds["lstm"].notna()
        results.append({"model": "lstm", **regression_metrics(preds.loc[mask_lstm, "y_true"].values, preds.loc[mask_lstm, "lstm"].values)})
    except Exception as e:
        preds["lstm"] = np.nan
        results.append({"model": "lstm", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    preds_path = pred_dir / "monthly_only_predictions.csv"
    preds.to_csv(preds_path, index=False)

    # Subperiod evaluation
    sub_eval = {}
    model_cols = ["hist_mean", "ar1", "rf", "gbr", "lasso", "krr_rbf", "svr_rbf", "svr_poly", "nn2", "nn3", "lstm"]
    for m in model_cols:
        if m in preds.columns:
            if preds[m].isna().any():
                print(f"Warning: Skipping {m} subperiod eval - contains NaN values")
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
    met_path = met_dir / "monthly_only_metrics.csv"
    met.to_csv(met_path, index=False)

    with open(met_dir / "monthly_only_subperiod.json", "w", encoding="utf-8") as f:
        json.dump(sub_eval, f, indent=2, default=str)

    if best_params_out:
        with open(met_dir / "monthly_only_best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params_out, f, indent=2, default=str)

    return preds_path, met_path


if __name__ == "__main__":
    run()
