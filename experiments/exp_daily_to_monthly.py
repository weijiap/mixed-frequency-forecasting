"""Daily -> Monthly prediction using flattened windows.

Fixes:
- Rolling 1-step AR(1) baseline (avoids flat multi-step forecast artifact).
- Scale target y for MLP and LSTM (and inverse-transform predictions).
- Clip neural predictions to a reasonable monthly-return range.

Tuning:
- Sklearn models tuned by Optuna + TimeSeriesSplit when optuna.enabled=true.
- LSTM tuned by Optuna + TimeSeriesSplit when optuna.enabled=true.

Outputs:
- results/predictions/daily_to_monthly_predictions.csv
- results/metrics/daily_to_monthly_metrics.csv
- results/metrics/daily_to_monthly_best_params.json (if optuna enabled)
- results/metrics/daily_to_monthly_subperiod.json
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from experiments._config import load_config
from windows.flatten_windows import flatten_windows
from evaluation.metrics import regression_metrics
from evaluation.subperiod_eval import eval_by_subperiod

from sklearn.preprocessing import StandardScaler
from models.baselines import historical_mean_fit, historical_mean_predict
from models.tree_models import fit_random_forest, fit_gradient_boosting
from models.linear_models import fit_lasso_with_val, fit_kernel_ridge_rbf, fit_svr_rbf
from models.neural_models import fit_mlp, fit_lstm_sequence

# New default tuning method (HalvingRandomSearchCV - faster!)
from models.tuning_halving import tune_sklearn_model
from models.tuning_lstm_halving import tune_lstm_sequence as tune_lstm_halving_method

# Legacy optuna methods (kept for compatibility)
from models.tuning_optuna import tune_sklearn_model_tss
from models.tuning_lstm_optuna import tune_lstm_sequence_tss


def _time_splits(n: int, train: float, val: float):
    n_train = int(np.floor(n * train))
    n_val = int(np.floor(n * val))
    return np.arange(0, n_train), np.arange(n_train, n_train + n_val), np.arange(n_train + n_val, n)


def rolling_ar1_one_step(y_train_val: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """Rolling one-step-ahead AR(1) baseline."""
    y_hist = list(np.asarray(y_train_val, dtype=float).reshape(-1))
    y_test = np.asarray(y_test, dtype=float).reshape(-1)
    preds = np.zeros_like(y_test)

    try:
        from statsmodels.tsa.ar_model import AutoReg  # type: ignore
        for i in range(len(y_test)):
            yy = np.asarray(y_hist, dtype=float)
            if len(yy) < 10 or np.allclose(np.nanstd(yy), 0):
                preds[i] = float(np.nanmean(yy))
            else:
                model = AutoReg(yy, lags=1, old_names=False).fit()
                preds[i] = float(model.predict(start=len(yy), end=len(yy))[0])
            y_hist.append(float(y_test[i]))
        return preds
    except Exception:
        for i in range(len(y_test)):
            yy = np.asarray(y_hist, dtype=float)
            if len(yy) < 10 or np.allclose(np.nanstd(yy), 0):
                preds[i] = float(np.nanmean(yy))
            else:
                y1 = yy[1:]
                x1 = yy[:-1]
                X = np.column_stack([np.ones_like(x1), x1])
                beta, *_ = np.linalg.lstsq(X, y1, rcond=None)
                a, b = float(beta[0]), float(beta[1])
                preds[i] = a + b * float(yy[-1])
            y_hist.append(float(y_test[i]))
        return preds


def _clip_preds(yhat: np.ndarray, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    return np.clip(np.asarray(yhat, dtype=float), lo, hi)


def run():
    cfg = load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    pred_dir = res_dir / "predictions"
    met_dir = res_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    w = int(cfg["data"]["window_size"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    prefix = proc_dir / f"daily_windows_{w}d"

    Xw = np.load(str(prefix) + "_X.npy", allow_pickle=False)
    y = np.load(str(prefix) + "_y.npy", allow_pickle=False)
    dates = np.load(str(prefix) + "_dates.npy", allow_pickle=False)

    X_flat = flatten_windows(Xw)
    n = len(y)
    train_idx, val_idx, test_idx = _time_splits(n, cfg["splits"]["train"], cfg["splits"]["val"])

    X_train, y_train = X_flat[train_idx], y[train_idx]
    X_val, y_val = X_flat[val_idx], y[val_idx]
    X_test, y_test = X_flat[test_idx], y[test_idx]
    d_test = dates[test_idx]

    x_scaler = StandardScaler().fit(X_train)
    X_train_s, X_val_s, X_test_s = x_scaler.transform(X_train), x_scaler.transform(X_val), x_scaler.transform(X_test)

    X_tune = np.concatenate([X_train, X_val], axis=0)
    y_tune = np.concatenate([y_train, y_val], axis=0)
    X_tune_s = np.concatenate([X_train_s, X_val_s], axis=0)

    # Determine tuning method from config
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

    preds["ar1"] = rolling_ar1_one_step(np.concatenate([y_train, y_val]), y_test)
    results.append({"model": "ar1", **regression_metrics(y_test, preds["ar1"].values)})

    # RF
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

    # GBR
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

    # Lasso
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

    # KRR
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

    # SVR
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

    # SVR Poly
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

    # NN2 (2-layer, scale y)
    try:
        y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tune_s = y_scaler.transform(y_tune.reshape(-1, 1)).ravel()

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
            mlp = fit_mlp(X_train_s, y_scaler.transform(y_train.reshape(-1, 1)).ravel(),
                          hidden_layers=nn2_cfg["hidden_layers"], max_iter=nn2_cfg["max_iter"],
                          random_state=nn2_cfg["random_state"])
            yhat_s = mlp.predict(X_test_s)

        yhat = y_scaler.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["nn2"] = _clip_preds(yhat)
        results.append({"model": "nn2", **regression_metrics(y_test, preds["nn2"].values)})
    except Exception as e:
        preds["nn2"] = np.nan
        results.append({"model": "nn2", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # NN3 (3-layer, scale y)
    try:
        y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tune_s = y_scaler.transform(y_tune.reshape(-1, 1)).ravel()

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
            mlp = fit_mlp(X_train_s, y_scaler.transform(y_train.reshape(-1, 1)).ravel(),
                          hidden_layers=nn3_cfg["hidden_layers"], max_iter=nn3_cfg["max_iter"],
                          random_state=nn3_cfg["random_state"])
            yhat_s = mlp.predict(X_test_s)

        yhat = y_scaler.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["nn3"] = _clip_preds(yhat)
        results.append({"model": "nn3", **regression_metrics(y_test, preds["nn3"].values)})
    except Exception as e:
        preds["nn3"] = np.nan
        results.append({"model": "nn3", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # LSTM (scale y, tune if enabled)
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

            # For optuna, need to refit; for halving, model is ready
            if use_optuna:
                n_t = len(Xw_tune_s)
                n_val_int = max(1, int(0.2 * n_t))
                Xtr_s, Xva_s = Xw_tune_s[:-n_val_int], Xw_tune_s[-n_val_int:]
                ytr_s, yva_s = y_tune_ls[:-n_val_int], y_tune_ls[-n_val_int:]

                ae_cfg = cfg["models"]["autoencoder"]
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
            Xw_train_s = Xw_tune_s[:len(Xw_train)]
            Xw_val_s = Xw_tune_s[len(Xw_train):]
            y_train_ls = y_scaler_lstm.transform(y_train.reshape(-1, 1)).ravel()
            y_val_ls = y_scaler_lstm.transform(y_val.reshape(-1, 1)).ravel()
            ae_cfg = cfg["models"]["autoencoder"]
            lstm = fit_lstm_sequence(Xw_train_s, y_train_ls, Xw_val_s, y_val_ls,
                                    epochs=int(ae_cfg.get("epochs", 50)),
                                    batch_size=int(ae_cfg.get("batch_size", 16)),
                                    patience=int(ae_cfg.get("patience", 10)))
            yhat_s = lstm.predict(Xw_test_s, verbose=0).reshape(-1)  # Keras model needs verbose

        yhat = y_scaler_lstm.inverse_transform(np.asarray(yhat_s).reshape(-1, 1)).ravel()
        preds["lstm"] = _clip_preds(yhat)
        results.append({"model": "lstm", **regression_metrics(y_test, preds["lstm"].values)})
    except Exception as e:
        preds["lstm"] = np.nan
        results.append({"model": "lstm", "mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan, "error": str(e)})

    # Save predictions first (before subperiod eval that might fail)
    preds_path = pred_dir / "daily_to_monthly_predictions.csv"
    preds.to_csv(preds_path, index=False)
    print(f"Predictions saved to {preds_path}")

    # Subperiod evaluation (with NaN handling)
    sub_eval = {}
    model_cols = ["hist_mean", "ar1", "rf", "gbr", "lasso", "svr_rbf", "svr_poly", "krr_rbf", "nn2", "nn3", "lstm"]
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
    met_path = met_dir / "daily_to_monthly_metrics.csv"
    met.to_csv(met_path, index=False)

    with open(met_dir / "daily_to_monthly_subperiod.json", "w", encoding="utf-8") as f:
        json.dump(sub_eval, f, indent=2, default=str)

    if best_params_out:
        with open(met_dir / "daily_to_monthly_best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params_out, f, indent=2, default=str)

    return preds_path, met_path


if __name__ == "__main__":
    run()
