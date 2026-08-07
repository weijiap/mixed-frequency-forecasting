"""Daily multi-horizon → diagonal aggregation → monthly prediction.

Procedure (adapted from reference notebook):
1. For each horizon h=1..H, train model to predict: X[t] → y[t+h]
2. Tune hyperparameters at h=1 only (halving), reuse for h=2..H
3. Collect test predictions into array (n_days × H horizons)
4. Diagonal aggregation: for each target day, average all predictions
   from different (past_date, horizon) combos that forecast that day
5. Sum aggregated daily forecasts per month → monthly prediction
6. Compare to actual monthly return (sum of daily returns in month)

Outputs:
- results/predictions/daily_multihorizon_monthly.csv
- results/metrics/daily_multihorizon_metrics.csv
- results/metrics/daily_multihorizon_best_params.json
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from experiments._config import load_config
from features.technical_daily import read_daily_merged_csv, add_price_returns
from evaluation.metrics import regression_metrics
from evaluation.subperiod_eval import eval_by_subperiod
from models.tuning_halving import tune_sklearn_model
from models.tuning_lstm_halving import tune_lstm_sequence as tune_lstm_halving
from models.neural_models import fit_lstm_sequence

# Daily return clip range — prevents extreme predictions from accumulating
_CLIP_LO, _CLIP_HI = -0.15, 0.15

def _clip(x):
    return np.clip(np.asarray(x, dtype=float), _CLIP_LO, _CLIP_HI)


# -- Diagonal aggregation (from reference notebook) -----------------------

def _diagonal_to_monthly(pred_df, H):
    """For each target day, average all (past_row, horizon) predictions
    that forecast that day's return, then sum per calendar month."""
    df = pred_df.copy()
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    daily_fc = {}
    for _, grp in df.groupby([df.index.year, df.index.month]):
        for k, date in enumerate(reversed(grp.index.tolist())):
            r = df.index.get_loc(date)
            vals = []
            for i in range(k + 1):
                ri, ci = r - H + i, H - 1 - i
                if 0 <= ri < len(df) and 0 <= ci < H:
                    v = df.iloc[ri, ci]
                    if not np.isnan(v):
                        vals.append(v)
            daily_fc[date] = np.mean(vals) if vals else np.nan

    return pd.Series(daily_fc).sort_index().resample("MS").sum(min_count=1)


# -- Main -----------------------------------------------------------------

def run(H=22):
    cfg = load_config()
    ticker    = cfg["data"]["ticker"]
    close_col = cfg["data"]["close_col"]
    benchmark = cfg["data"]["benchmark"]
    seq_len   = int(cfg["data"].get("seq_len_daily", 22))

    res_dir  = Path(cfg["paths"]["results_dir"])
    pred_dir = res_dir / "predictions"
    met_dir  = res_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load & prepare ───────────────────────────────────────────
    daily = read_daily_merged_csv(cfg["paths"]["raw_csv"])
    daily = add_price_returns(daily,
                              tickers={ticker: close_col, benchmark: benchmark})

    target_col = f"{ticker}_return"
    Xdf   = daily.drop(columns=[close_col, benchmark], errors="ignore")
    Xdf   = Xdf.apply(pd.to_numeric, errors="coerce")
    y_ser = pd.to_numeric(daily[target_col], errors="coerce")

    mask = Xdf.notna().all(axis=1) & y_ser.notna()
    Xdf, y_ser = Xdf[mask], y_ser[mask]
    X     = Xdf.values.astype(float)
    y     = y_ser.values.astype(float)
    dates = pd.to_datetime(Xdf.index).to_numpy()
    n     = len(X)

    # ── 2. Split ────────────────────────────────────────────────────
    n_train    = int(n * cfg["splits"]["train"])
    n_val      = int(n * cfg["splits"]["val"])
    test_start = n_train + n_val

    # ── 3. Tune every model at h=1 ─────────────────────────────────
    #   h=1 pairs: X[t] → y[t+1],  t ∈ [0, test_start-2]
    X_tune    = X[:test_start - 1]
    y_tune    = y[1:test_start]
    sc_tune   = StandardScaler().fit(X_tune)
    X_tune_s  = sc_tune.transform(X_tune)
    scy_tune  = StandardScaler().fit(y_tune.reshape(-1, 1))
    y_tune_s  = scy_tune.transform(y_tune.reshape(-1, 1)).ravel()

    # (tune_key, output_name, scale_X, scale_y)
    MODELS = [
        ("lasso",    "lasso",    True,  False),
        ("rf",       "rf",       False, False),
        ("gbr",      "gbr",     False, False),
        ("krr",      "krr_rbf", True,  False),
        ("svr_rbf",  "svr_rbf", True,  False),
        ("svr_poly", "svr_poly", True,  False),
        ("nn2",      "nn2",     True,  False),
        ("nn3",      "nn3",     True,  False),
    ]

    print(f"[daily_multihorizon] Tuning at h=1 ({len(X_tune)} samples) ...")
    best_params, base_models = {}, {}
    for key, _, sx, sy in MODELS:
        tr = tune_sklearn_model(key,
                                X_tune_s if sx else X_tune,
                                y_tune_s if sy else y_tune, cfg)
        best_params[key]  = tr.best_params
        base_models[key]  = tr.model

    # LSTM tuning at h=1 (single-output)
    Xw_tune   = np.stack([X[t - seq_len + 1 : t + 1]
                          for t in range(seq_len - 1, test_start - 1)])
    yw_tune   = y[seq_len : test_start]
    xwsc_tune = StandardScaler().fit(Xw_tune.reshape(len(Xw_tune), -1))
    Xw_tune_s = xwsc_tune.transform(
        Xw_tune.reshape(len(Xw_tune), -1)).reshape(Xw_tune.shape)
    tr_lstm = tune_lstm_halving(Xw_tune_s, yw_tune, cfg)
    best_params["lstm"] = tr_lstm.best_params

    with open(met_dir / "daily_multihorizon_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    print("  Tuning done.")

    # ── 4. Per-horizon predictions (sklearn + baselines) ────────────
    pred_start = max(0, test_start - H)        # warmup for diagonal
    n_pred     = n - pred_start
    pred_dates = dates[pred_start:]

    model_names = (["hist_mean", "ar1"]
                   + [out for _, out, _, _ in MODELS]
                   + ["lstm"])
    all_preds = {m: np.full((n_pred, H), np.nan) for m in model_names}

    print(f"  Predicting h=1..{H} for {n_pred} days ...")
    for h in range(1, H + 1):
        train_end = test_start - h       # X[0..train_end-1] → y[h..test_start-1]
        if train_end < 50:
            continue

        X_tr  = X[:train_end]
        y_tr  = y[h : test_start]        # len == train_end

        sc     = StandardScaler().fit(X_tr)
        X_tr_s = sc.transform(X_tr)
        scy    = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_tr_s = scy.transform(y_tr.reshape(-1, 1)).ravel()

        X_pred   = X[pred_start:]
        X_pred_s = sc.transform(X_pred)

        # -- baselines --
        all_preds["hist_mean"][:, h - 1] = y_tr.mean()

        # direct AR(h): y_{t+h} ≈ a + b·y_t
        yt  = y[:train_end]
        yth = y[h : test_start]
        b   = np.cov(yt, yth)[0, 1] / (np.var(yt) + 1e-12)
        a   = yth.mean() - b * yt.mean()
        all_preds["ar1"][:, h - 1] = a + b * y[pred_start:]

        # -- sklearn models (clone tuned model → refit on shifted target) --
        for key, out, sx, sy in MODELS:
            m = clone(base_models[key])
            m.fit(X_tr_s if sx else X_tr,
                  y_tr_s if sy else y_tr)
            pred = m.predict(X_pred_s if sx else X_pred)
            if sy:
                pred = scy.inverse_transform(pred.reshape(-1, 1)).ravel()
            all_preds[out][:, h - 1] = _clip(pred)

        if h % 5 == 0:
            print(f"    h={h}/{H}")

    # ── 5. LSTM – multi-output (all H horizons in one model) ────────
    import tensorflow as tf

    n_lstm_tr = test_start - H - seq_len + 1
    if n_lstm_tr > 50:
        Xw_tr = np.stack([X[i : i + seq_len] for i in range(n_lstm_tr)])
        yw_tr = np.stack([y[i + seq_len : i + seq_len + H]
                          for i in range(n_lstm_tr)])

        # scale sequences
        xwsc    = StandardScaler().fit(Xw_tr.reshape(len(Xw_tr), -1))
        Xw_tr_s = xwsc.transform(
            Xw_tr.reshape(len(Xw_tr), -1)).reshape(Xw_tr.shape)

        # scale targets (all daily returns share one scaler)
        yw_mean, yw_std = yw_tr.mean(), yw_tr.std() + 1e-12
        yw_tr_s = (yw_tr - yw_mean) / yw_std

        n_tr = int(0.8 * len(Xw_tr_s))
        lp   = best_params["lstm"]

        lstm = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(seq_len, X.shape[1])),
            tf.keras.layers.LSTM(int(lp.get("units", 64)),
                                 dropout=float(lp.get("dropout", 0.1))),
            tf.keras.layers.Dense(H),
        ])
        lstm.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=float(lp.get("lr", 1e-3))),
            loss="mse")
        lstm.fit(
            Xw_tr_s[:n_tr], yw_tr_s[:n_tr],
            validation_data=(Xw_tr_s[n_tr:], yw_tr_s[n_tr:]),
            epochs=int(lp.get("max_epochs", lp.get("epochs", 50))),
            batch_size=int(lp.get("batch_size", 16)),
            callbacks=[tf.keras.callbacks.EarlyStopping(
                patience=int(lp.get("patience", 10)),
                restore_best_weights=True)],
            verbose=0,
        )

        # prediction sequences
        seq_start = max(seq_len - 1, pred_start)
        Xw_pred   = np.stack([X[t - seq_len + 1 : t + 1]
                              for t in range(seq_start, n)])
        Xw_pred_s = xwsc.transform(
            Xw_pred.reshape(len(Xw_pred), -1)).reshape(Xw_pred.shape)

        pred_raw  = lstm.predict(Xw_pred_s, verbose=0)
        pred_lstm = _clip(pred_raw * yw_std + yw_mean)  # inverse-scale + clip

        rows  = np.arange(seq_start, n) - pred_start
        valid = (rows >= 0) & (rows < n_pred)
        all_preds["lstm"][rows[valid]] = pred_lstm[valid]
        print("  LSTM done.")

    # ── 6. Diagonal aggregation → monthly ───────────────────────────
    test_dates     = dates[test_start:]
    actual_daily   = pd.Series(y[test_start:],
                               index=pd.to_datetime(test_dates))
    actual_monthly = actual_daily.resample("MS").sum()

    preds_monthly = pd.DataFrame({"y_true": actual_monthly})
    for name in model_names:
        df_h = pd.DataFrame(all_preds[name],
                            index=pd.to_datetime(pred_dates))
        mfc    = _diagonal_to_monthly(df_h, H)
        common = actual_monthly.index.intersection(mfc.index)
        preds_monthly.loc[common, name] = mfc.loc[common].values

    preds_monthly = preds_monthly.dropna(subset=["y_true"])

    # ── 7. Metrics & save ───────────────────────────────────────────
    preds_path = pred_dir / "daily_multihorizon_monthly.csv"
    preds_monthly.to_csv(preds_path)

    month_dates = preds_monthly.index.to_numpy()
    y_true_arr  = preds_monthly["y_true"].values
    subperiods  = cfg["evaluation"]["subperiods"]

    # Full-sample + subperiod metrics in one table
    results = []
    sub_eval = {}
    for name in model_names:
        if name not in preds_monthly.columns:
            continue
        v = preds_monthly[["y_true", name]].dropna()
        if len(v) == 0:
            continue
        yt, yp = v["y_true"].values, v[name].values
        d_arr  = v.index.to_numpy()

        row = {"model": name, "period": "full", **regression_metrics(yt, yp)}
        results.append(row)

        sp = eval_by_subperiod(yt, yp, d_arr, subperiods)
        sub_eval[name] = sp
        for sp_name, sp_met in sp.items():
            results.append({"model": name, "period": sp_name, **sp_met})

    met = pd.DataFrame(results).sort_values(["model", "period"])
    met_path = met_dir / "daily_multihorizon_metrics.csv"
    met.to_csv(met_path, index=False)

    with open(met_dir / "daily_multihorizon_subperiod.json", "w") as f:
        json.dump(sub_eval, f, indent=2, default=str)

    print(f"  Done. {len(preds_monthly)} months → {met_path}")
    return preds_path, met_path


if __name__ == "__main__":
    run()
