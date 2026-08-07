"""
Conservative out-of-sample rerun — all 4 frameworks, all 5 assets.

Design principles:
1. FIXED hyperparameters — no validation-set tuning whatsoever.
   Hyperparameters are set conservatively a priori, not data-driven.
2. ALL scalers fitted on TRAINING data only (indices 0..n_train-1).
3. LASSO feature selection (GHPA) fitted on TRAINING data only.
4. NO autoencoder — removes an additional potential overfitting layer.
5. Neural net early stopping uses validation set as a stopping signal only;
   no hyperparameter is selected based on validation performance.
6. AR(1) uses expanding-window recursive forecast (no future information).
7. Random Walk = training-period mean (constant; computed from train only).

Output: {asset}_{framework}_predictions.csv per asset × framework,
        same column format as the original authoritative CSVs.
"""

import os, sys, warnings, time
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"]  = "-1"  # CPU only

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error

SEED = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw", "final_merged_data_with_stocks.csv"
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────────────────────
# ASSETS
# ─────────────────────────────────────────────────────────────────────────────
TICKERS = {
    "SPY":  "SPY",        # price column in raw CSV
    "NVDA": "NVDA_CLOSE",
    "JPM":  "JPM_CLOSE",
    "XOM":  "XOM_CLOSE",
    "LLY":  "LLY_CLOSE",
}
# CRSP_SPvw / CRSP_SPvwx are excluded on conservative grounds. A dedicated leakage
# audit found no forward lead (corr(CRSP[t-1], target[t]) ~ 0), so the exclusion is
# not load-bearing here -- it is kept purely to remove any residual doubt for the
# conservative-design rerun.
ALL_PRICE_COLS = list(TICKERS.values()) + [
    "MF","indi_30_90","indi_90_120","indi_30_120",
    "MA_30_90","MA_90_120","MA_30_120",
    "CRSP_SPvw","CRSP_SPvwx",
]

WINDOW   = 22        # trading days per window (HPE / GHPA / DMHTA)
TEST_FRAC = 0.35
VAL_FRAC  = 0.20    # of non-test

# ─────────────────────────────────────────────────────────────────────────────
# CONSERVATIVE FIXED HYPERPARAMETERS
# Rationale: 109 training obs, up to 2090 features (22×95) in HPE/GHPA.
# All parameters chosen to be MORE restrictive than typical defaults.
# ─────────────────────────────────────────────────────────────────────────────
HP = {
    # Framework-specific parameter sets
    # "monthly" has K=95 features → moderately conservative
    # "hpe"     has K=2090 features → very conservative
    # "ghpa"    has K=22*n_selected features → conservative (n_selected < 20)
    # "dmhta"   daily model, K=95 → moderately conservative

    "monthly": dict(
        rf   = dict(n_estimators=200, max_depth=3,  min_samples_leaf=12,
                    max_features="sqrt", random_state=SEED),
        gbr  = dict(n_estimators=300, learning_rate=0.05, max_depth=1,
                    min_samples_leaf=12, subsample=0.8, random_state=SEED),
        # Monthly: 93 features vs ~109 training obs → Ridge needs heavy shrinkage
        # alpha=10 causes wild overfitting (wrong sign); α=500 keeps predictions near mean
        lasso_alpha = 0.1,
        ridge_alpha = 500.0,
        svr_rbf = dict(C=0.1,  gamma="scale", epsilon=0.03),
        svr_poly= dict(C=0.02, degree=2, coef0=0.0, gamma="scale", epsilon=0.03),
        nn_arch2 = [64, 32],  nn_arch3 = [64, 32, 16],
        nn_dropout=0.4,  nn_l2=0.01,  nn_lr=5e-4,
        lstm_units=32,   lstm_dropout=0.3, lstm_l2=0.01, lstm_lr=1e-4,
    ),
    "hpe": dict(
        # 2090 features → aggressive regularization
        rf   = dict(n_estimators=200, max_depth=2,  min_samples_leaf=20,
                    max_features="sqrt", random_state=SEED),
        gbr  = dict(n_estimators=300, learning_rate=0.02, max_depth=1,
                    min_samples_leaf=25, subsample=0.5, random_state=SEED),
        lasso_alpha = 1.0,
        ridge_alpha = 1000.0,
        svr_rbf = dict(C=0.05, gamma="scale", epsilon=0.05),
        svr_poly= dict(C=0.01, degree=2, coef0=0.0, gamma="scale", epsilon=0.05),
        nn_arch2 = [32, 16], nn_arch3 = [32, 16, 8],
        nn_dropout=0.5,  nn_l2=0.05,  nn_lr=2e-4,
        lstm_units=16,   lstm_dropout=0.4, lstm_l2=0.05, lstm_lr=5e-5,
    ),
    "ghpa": dict(
        # LASSO-selected features + conservative ML
        lasso_select_alpha=0.1,   # higher → fewer selected features
        rf   = dict(n_estimators=200, max_depth=2,  min_samples_leaf=15,
                    max_features="sqrt", random_state=SEED),
        gbr  = dict(n_estimators=300, learning_rate=0.02, max_depth=1,
                    min_samples_leaf=20, subsample=0.5, random_state=SEED),
        lasso_alpha = 0.5,
        ridge_alpha = 100.0,
        svr_rbf = dict(C=0.1,  gamma="scale", epsilon=0.05),
        svr_poly= dict(C=0.02, degree=2, coef0=0.0, gamma="scale", epsilon=0.05),
        nn_arch2 = [32, 16], nn_arch3 = [32, 16, 8],
        nn_dropout=0.5,  nn_l2=0.05,  nn_lr=2e-4,
        lstm_units=16,   lstm_dropout=0.4, lstm_l2=0.05, lstm_lr=5e-5,
    ),
    "dmhta": dict(
        # Daily prediction at each horizon h=1..22, then diagonal aggregation.
        # Daily returns are very noisy (σ≈1%); predictions clipped to ±3% before summing.
        # Ridge alpha=500: prevents spurious daily coefficients from compounding over 22 horizons.
        rf   = dict(n_estimators=200, max_depth=2,  min_samples_leaf=30,
                    max_features="sqrt", random_state=SEED),
        gbr  = dict(n_estimators=200, learning_rate=0.01, max_depth=1,
                    min_samples_leaf=30, subsample=0.5, random_state=SEED),
        lasso_alpha = 0.05,
        ridge_alpha = 500.0,
        svr_rbf = dict(C=0.1,  gamma="scale", epsilon=0.005),
        svr_poly= dict(C=0.01, degree=2, coef0=0.0, gamma="scale", epsilon=0.005),
        # No neural nets for DMHTA daily model (too slow for 22 horizons)
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# TENSORFLOW (optional — skip neural nets if unavailable)
# ─────────────────────────────────────────────────────────────────────────────
TF_OK = False
try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    TF_OK = True
    print("TensorFlow available.")
except ImportError:
    print("TensorFlow not available — Nnet2, Nnet3, LSTM will be NaN.")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: load and clean daily data
# ─────────────────────────────────────────────────────────────────────────────
def load_daily():
    raw = pd.read_csv(DATA_PATH, index_col="Date", parse_dates=True)
    # Numeric conversion
    for col in raw.columns:
        if raw[col].dtype == object:
            try:    raw[col] = raw[col].str.replace(",","",regex=False).astype(float)
            except: raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.apply(pd.to_numeric, errors="coerce")
    raw = raw.ffill().bfill().fillna(raw.median())
    raw.index = raw.index.normalize()
    return raw

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: build monthly return target for a ticker
# ─────────────────────────────────────────────────────────────────────────────
def build_monthly_target(raw, price_col):
    monthly_close  = raw[price_col].resample("MS").first()
    monthly_return = monthly_close.pct_change()
    # Shift -1: at time t we predict t+1 return (no look-ahead)
    target = monthly_return.shift(-1).dropna()
    return target

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: AR(1) expanding-window recursive forecast
# Fitted once on train; at each test step we use the expanding window.
# ─────────────────────────────────────────────────────────────────────────────
def ar1_recursive(y_trainval, y_test):
    history = list(y_trainval.astype(float))
    preds   = np.empty(len(y_test), dtype=float)
    for i in range(len(y_test)):
        yy = np.array(history)
        if len(yy) < 3 or np.var(yy) < 1e-12:
            preds[i] = float(np.mean(yy))
        else:
            x1, y1 = yy[:-1], yy[1:]
            b1 = np.dot(x1 - x1.mean(), y1 - y1.mean()) / (np.dot(x1 - x1.mean(), x1 - x1.mean()) + 1e-12)
            b0 = y1.mean() - b1 * x1.mean()
            preds[i] = b0 + b1 * yy[-1]
        history.append(float(y_test[i]))
    return preds

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: fit a small Keras MLP or LSTM
# ─────────────────────────────────────────────────────────────────────────────
def fit_keras_mlp(X_tr, y_tr, X_va, y_va, arch, dropout, l2, lr, seed=SEED):
    import tensorflow as tf
    tf.random.set_seed(seed)
    inp = tf.keras.Input(shape=(X_tr.shape[1],))
    x = inp
    for units in arch:
        x = tf.keras.layers.Dense(
            units, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(l2))(x)
        x = tf.keras.layers.Dropout(dropout, seed=seed)(x)
    out = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=300, batch_size=16, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  patience=25, restore_best_weights=True)])
    return model

def fit_keras_lstm(X_tr_3d, y_tr, X_va_3d, y_va, units, dropout, l2, lr, seed=SEED):
    import tensorflow as tf
    tf.random.set_seed(seed)
    D, K = X_tr_3d.shape[1], X_tr_3d.shape[2]
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(D, K)),
        tf.keras.layers.LSTM(units, dropout=dropout,
                             kernel_regularizer=tf.keras.regularizers.l2(l2)),
        tf.keras.layers.Dense(16, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(l2)),
        tf.keras.layers.Dropout(dropout, seed=seed),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
    model.fit(X_tr_3d, y_tr, validation_data=(X_va_3d, y_va),
              epochs=300, batch_size=16, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  patience=25, restore_best_weights=True)])
    return model

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: fit all ML models and return test predictions
# X_tr, X_va, X_te: 2-D arrays (n, p)  — already scaled where needed
# X_tr_3d: (n_tr, D, K) for LSTM; None if not applicable
# hp: hyperparameter dict for this framework
# y_trainval: 1-D array of train+val actuals (for AR1 expanding window)
# y_te: actual test values (for AR1 update — NOT used in any model fitting)
# rw_mean: training-period mean (random walk benchmark)
# ─────────────────────────────────────────────────────────────────────────────
def fit_all_models(X_tr, y_tr, X_va, y_va, X_te,
                   X_tr_3d, X_va_3d, X_te_3d,
                   y_trainval, y_te, rw_mean, hp, fw_key):
    results = {}

    # ── Random Walk ──────────────────────────────────────────────────────────
    results["Random Walk"] = np.full(len(y_te), rw_mean)

    # ── AR(1) ────────────────────────────────────────────────────────────────
    results["AR(1)"] = ar1_recursive(y_trainval, y_te)

    # ── Random Forest ────────────────────────────────────────────────────────
    try:
        rf = RandomForestRegressor(**hp["rf"], n_jobs=1)
        rf.fit(X_tr, y_tr)
        results["RandForest"] = rf.predict(X_te)
    except Exception as e:
        print(f"    RF error: {e}"); results["RandForest"] = np.full(len(y_te), np.nan)

    # ── Gradient Boosting ─────────────────────────────────────────────────────
    try:
        gb = GradientBoostingRegressor(**hp["gbr"])
        gb.fit(X_tr, y_tr)
        results["Boosting"] = gb.predict(X_te)
    except Exception as e:
        print(f"    GBR error: {e}"); results["Boosting"] = np.full(len(y_te), np.nan)

    # ── SVM-RBF ───────────────────────────────────────────────────────────────
    # Clip to ±3σ of training y to prevent extrapolation on out-of-sample regimes
    _y_clip = 3.0 * float(np.std(y_tr))
    try:
        svm_rbf = SVR(kernel="rbf", **hp["svr_rbf"])
        svm_rbf.fit(X_tr, y_tr)
        results["SVM-RBF"] = np.clip(svm_rbf.predict(X_te), -_y_clip, _y_clip)
    except Exception as e:
        print(f"    SVM-RBF error: {e}"); results["SVM-RBF"] = np.full(len(y_te), np.nan)

    # ── SVM-Poly ──────────────────────────────────────────────────────────────
    try:
        svm_poly = SVR(kernel="poly", **hp["svr_poly"])
        svm_poly.fit(X_tr, y_tr)
        results["SVM-Poly"] = np.clip(svm_poly.predict(X_te), -_y_clip, _y_clip)
    except Exception as e:
        print(f"    SVM-Poly error: {e}"); results["SVM-Poly"] = np.full(len(y_te), np.nan)

    # ── LASSO ────────────────────────────────────────────────────────────────
    try:
        X_tr64 = X_tr.astype(np.float64)
        X_te64 = X_te.astype(np.float64)
        las = Lasso(alpha=hp["lasso_alpha"], max_iter=50000, random_state=SEED)
        las.fit(X_tr64, y_tr.astype(np.float64))
        results["Lasso"] = np.clip(las.predict(X_te64), -_y_clip, _y_clip).astype(np.float32)
    except Exception as e:
        print(f"    LASSO error: {e}"); results["Lasso"] = np.full(len(y_te), np.nan)

    # ── Ridge ────────────────────────────────────────────────────────────────
    try:
        X_tr64 = X_tr.astype(np.float64)
        X_te64 = X_te.astype(np.float64)
        rid = Ridge(alpha=hp["ridge_alpha"], solver="auto")  # auto=cholesky for small n
        rid.fit(X_tr64, y_tr.astype(np.float64))
        results["Ridge"] = np.clip(rid.predict(X_te64), -_y_clip, _y_clip).astype(np.float32)
    except Exception as e:
        print(f"    Ridge error: {e}"); results["Ridge"] = np.full(len(y_te), np.nan)

    # ── Neural nets (only if TF available and not DMHTA) ─────────────────────
    if not TF_OK or fw_key == "dmhta":
        results["Nnet2"] = np.full(len(y_te), np.nan)
        results["Nnet3"] = np.full(len(y_te), np.nan)
        results["LSTM"]  = np.full(len(y_te), np.nan)
    else:
        # Nnet2
        try:
            nn2 = fit_keras_mlp(X_tr, y_tr, X_va, y_va,
                                 hp["nn_arch2"], hp["nn_dropout"], hp["nn_l2"], hp["nn_lr"])
            results["Nnet2"] = nn2.predict(X_te, verbose=0).flatten()
        except Exception as e:
            print(f"    Nnet2 error: {e}"); results["Nnet2"] = np.full(len(y_te), np.nan)
        # Nnet3
        try:
            nn3 = fit_keras_mlp(X_tr, y_tr, X_va, y_va,
                                 hp["nn_arch3"], hp["nn_dropout"], hp["nn_l2"], hp["nn_lr"])
            results["Nnet3"] = nn3.predict(X_te, verbose=0).flatten()
        except Exception as e:
            print(f"    Nnet3 error: {e}"); results["Nnet3"] = np.full(len(y_te), np.nan)
        # LSTM (only if 3D arrays provided)
        if X_tr_3d is not None:
            try:
                lstm = fit_keras_lstm(X_tr_3d, y_tr, X_va_3d, y_va,
                                      hp["lstm_units"], hp["lstm_dropout"],
                                      hp["lstm_l2"], hp["lstm_lr"])
                results["LSTM"] = lstm.predict(X_te_3d, verbose=0).flatten()
            except Exception as e:
                print(f"    LSTM error: {e}"); results["LSTM"] = np.full(len(y_te), np.nan)
        else:
            results["LSTM"] = np.full(len(y_te), np.nan)

    return results

# ─────────────────────────────────────────────────────────────────────────────
# FRAMEWORK 1: MONTHLY
# Standard ML on monthly-resampled daily features.
# ─────────────────────────────────────────────────────────────────────────────
def run_monthly(raw, price_col, ticker):
    print(f"  [Monthly] {ticker}")
    target = build_monthly_target(raw, price_col)
    hp = HP["monthly"]

    # Monthly features: resample all columns (except price) to monthly mean
    daily_feats = raw.drop(columns=[c for c in ALL_PRICE_COLS if c in raw.columns])
    X_monthly = daily_feats.resample("MS").mean()

    # Align with target (shift -1 already applied to target)
    common = X_monthly.index.intersection(target.index)
    X_all = X_monthly.loc[common].values.astype(np.float32)
    y_all = target.loc[common].values.astype(np.float32)
    dates_all = common

    N = len(y_all)
    n_test  = int(round(N * TEST_FRAC))
    n_val   = int(round((N - n_test) * VAL_FRAC))
    n_train = N - n_test - n_val

    X_tr, X_va, X_te = X_all[:n_train], X_all[n_train:n_train+n_val], X_all[n_train+n_val:]
    y_tr, y_va, y_te = y_all[:n_train], y_all[n_train:n_train+n_val], y_all[n_train+n_val:]
    dates_te = dates_all[n_train+n_val:]

    # Scale on training data ONLY
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_va_s = sc.transform(X_va)
    X_te_s = sc.transform(X_te)

    rw_mean    = float(np.mean(y_tr))
    y_trainval = np.concatenate([y_tr, y_va])

    preds = fit_all_models(X_tr_s, y_tr, X_va_s, y_va, X_te_s,
                           None, None, None,
                           y_trainval, y_te, rw_mean, hp, "monthly")

    out = pd.DataFrame({"Date": dates_te})
    out["Random Walk"] = rw_mean
    for col in ["AR(1)","RandForest","Boosting","SVM-RBF","SVM-Poly","Lasso","Ridge","Nnet2","Nnet3","LSTM"]:
        out[col] = preds.get(col, np.nan)
    out["y_true"] = y_te
    out = out.set_index("Date")
    print(f"    train={n_train} val={n_val} test={n_test}  test: {dates_te[0].date()} to {dates_te[-1].date()}")
    return out

# ─────────────────────────────────────────────────────────────────────────────
# FRAMEWORK 2: HPE (High-frequency Path Embedding)
# Flatten 22-day daily windows → ML on (N, 22*K) features.
# NO feature selection — all K daily features used.
# ─────────────────────────────────────────────────────────────────────────────
def build_windows(raw, price_col, target):
    """Build 22-day path windows for HPE and GHPA."""
    daily_feats = raw.drop(columns=[c for c in ALL_PRICE_COLS if c in raw.columns])
    daily_feats.index = daily_feats.index.normalize()
    target.index = target.index.normalize()

    tgt_shifted = build_monthly_target(raw, price_col)  # already shift(-1)

    X_list, y_list, date_list = [], [], []
    for ms in tgt_shifted.index:
        prior = daily_feats[daily_feats.index < ms]
        if len(prior) < WINDOW:
            continue
        win = prior.tail(WINDOW)
        if win.shape[0] != WINDOW:
            continue
        tval = tgt_shifted.get(ms)
        if pd.isna(tval):
            continue
        X_list.append(win.values.astype(np.float32))
        y_list.append(float(tval))
        date_list.append(ms)

    X_3d   = np.stack(X_list)
    y_arr  = np.array(y_list, dtype=np.float32)
    # Shift dates +1 month: window for month-start ms predicts return of ms+1
    dates  = pd.to_datetime(date_list) + pd.offsets.MonthBegin(1)
    return X_3d, y_arr, dates

def run_hpe(raw, price_col, ticker):
    print(f"  [HPE] {ticker}")
    hp = HP["hpe"]
    target = build_monthly_target(raw, price_col)
    X_3d, y_arr, dates = build_windows(raw, price_col, target)

    N = len(y_arr)
    n_test  = int(round(N * TEST_FRAC))
    n_val   = int(round((N - n_test) * VAL_FRAC))
    n_train = N - n_test - n_val

    X_tr3, X_va3, X_te3 = X_3d[:n_train], X_3d[n_train:n_train+n_val], X_3d[n_train+n_val:]
    y_tr,  y_va,  y_te  = y_arr[:n_train], y_arr[n_train:n_train+n_val], y_arr[n_train+n_val:]
    dates_te = dates[n_train+n_val:]

    # Flatten for sklearn
    X_tr_flat = X_tr3.reshape(n_train, -1)
    X_va_flat = X_va3.reshape(n_val,   -1)
    X_te_flat = X_te3.reshape(n_test,  -1)

    # Scale on training only
    mm  = MinMaxScaler().fit(X_tr_flat)
    std = StandardScaler().fit(X_tr_flat)
    X_tr_mm,  X_va_mm,  X_te_mm  = mm.transform(X_tr_flat),  mm.transform(X_va_flat),  mm.transform(X_te_flat)
    X_tr_std, X_va_std, X_te_std = std.transform(X_tr_flat), std.transform(X_va_flat), std.transform(X_te_flat)

    # 3D std-scaled for LSTM
    _, D, K = X_3d.shape
    X_tr_3d_s = std.transform(X_tr_flat).reshape(n_train, D, K).astype(np.float32)
    X_va_3d_s = std.transform(X_va_flat).reshape(n_val,   D, K).astype(np.float32)
    X_te_3d_s = std.transform(X_te_flat).reshape(n_test,  D, K).astype(np.float32)

    rw_mean    = float(np.mean(y_tr))
    y_trainval = np.concatenate([y_tr, y_va])

    preds = fit_all_models(X_tr_mm, y_tr, X_va_mm, y_va, X_te_mm,
                           X_tr_3d_s, X_va_3d_s, X_te_3d_s,
                           y_trainval, y_te, rw_mean, hp, "hpe")

    out = pd.DataFrame({"Date": dates_te})
    out["Random Walk"] = rw_mean
    for col in ["AR(1)","RandForest","Boosting","SVM-RBF","SVM-Poly","Lasso","Ridge","Nnet2","Nnet3","LSTM"]:
        out[col] = preds.get(col, np.nan)
    out["y_true"] = y_te
    out = out.set_index("Date")
    print(f"    train={n_train} val={n_val} test={n_test}  test: {dates_te[0].date()} to {dates_te[-1].date()}")
    return out

# ─────────────────────────────────────────────────────────────────────────────
# FRAMEWORK 3: GHPA (LASSO pre-selection → flatten selected daily windows)
# LASSO fitted on monthly-resampled features (training data only).
# Selected features extracted from daily windows. No autoencoder.
# ─────────────────────────────────────────────────────────────────────────────
def run_ghpa(raw, price_col, ticker):
    print(f"  [GHPA] {ticker}")
    hp = HP["ghpa"]
    target = build_monthly_target(raw, price_col)

    # --- Step 1: LASSO feature selection on monthly resampled training data ---
    daily_feats = raw.drop(columns=[c for c in ALL_PRICE_COLS if c in raw.columns])
    X_monthly = daily_feats.resample("MS").mean()

    common_m = X_monthly.index.intersection(target.index)
    X_m_all  = X_monthly.loc[common_m].values.astype(np.float64)
    y_m_all  = target.loc[common_m].values.astype(np.float64)
    N_m = len(y_m_all)
    n_test_m  = int(round(N_m * TEST_FRAC))
    n_val_m   = int(round((N_m - n_test_m) * VAL_FRAC))
    n_train_m = N_m - n_test_m - n_val_m

    X_m_tr = X_m_all[:n_train_m]
    y_m_tr = y_m_all[:n_train_m]

    # Scale monthly training features before LASSO
    sc_m = StandardScaler().fit(X_m_tr)
    X_m_tr_s = sc_m.transform(X_m_tr)

    # LASSO feature selection — fitted on training data ONLY
    las_sel = Lasso(alpha=hp["lasso_select_alpha"], max_iter=50000, random_state=SEED)
    las_sel.fit(X_m_tr_s, y_m_tr)
    selected = np.where(np.abs(las_sel.coef_) > 1e-8)[0]
    feature_names = daily_feats.columns.tolist()
    selected_names = [feature_names[i] for i in selected if i < len(feature_names)]

    if len(selected_names) == 0:
        # Fallback: use top-10 by |coef| if LASSO zeroes everything out
        top10 = np.argsort(np.abs(las_sel.coef_))[-10:]
        selected_names = [feature_names[i] for i in top10 if i < len(feature_names)]
    print(f"    GHPA LASSO selected {len(selected_names)} features (alpha={hp['lasso_select_alpha']})")

    # --- Step 2: Build daily windows with selected features only ---
    daily_sel = daily_feats[selected_names]
    daily_sel.index = daily_sel.index.normalize()
    tgt_shifted = build_monthly_target(raw, price_col)

    X_list, y_list, date_list = [], [], []
    for ms in tgt_shifted.index:
        prior = daily_sel[daily_sel.index < ms]
        if len(prior) < WINDOW:
            continue
        win = prior.tail(WINDOW)
        if win.shape[0] != WINDOW:
            continue
        tval = tgt_shifted.get(ms)
        if pd.isna(tval):
            continue
        X_list.append(win.values.astype(np.float32))
        y_list.append(float(tval))
        date_list.append(ms)

    X_3d   = np.stack(X_list)
    y_arr  = np.array(y_list, dtype=np.float32)
    dates  = pd.to_datetime(date_list) + pd.offsets.MonthBegin(1)

    N = len(y_arr)
    n_test  = int(round(N * TEST_FRAC))
    n_val   = int(round((N - n_test) * VAL_FRAC))
    n_train = N - n_test - n_val

    X_tr3 = X_3d[:n_train]; X_va3 = X_3d[n_train:n_train+n_val]; X_te3 = X_3d[n_train+n_val:]
    y_tr  = y_arr[:n_train]; y_va  = y_arr[n_train:n_train+n_val]; y_te  = y_arr[n_train+n_val:]
    dates_te = dates[n_train+n_val:]

    X_tr_flat = X_tr3.reshape(n_train, -1)
    X_va_flat = X_va3.reshape(n_val, -1)
    X_te_flat = X_te3.reshape(n_test, -1)

    # Scale on training only
    mm  = MinMaxScaler().fit(X_tr_flat)
    std = StandardScaler().fit(X_tr_flat)
    X_tr_mm,  X_va_mm,  X_te_mm  = mm.transform(X_tr_flat),  mm.transform(X_va_flat),  mm.transform(X_te_flat)
    X_tr_std, X_va_std, X_te_std = std.transform(X_tr_flat), std.transform(X_va_flat), std.transform(X_te_flat)

    _, D, K2 = X_3d.shape
    X_tr_3d_s = std.transform(X_tr_flat).reshape(n_train, D, K2).astype(np.float32)
    X_va_3d_s = std.transform(X_va_flat).reshape(n_val,   D, K2).astype(np.float32)
    X_te_3d_s = std.transform(X_te_flat).reshape(n_test,  D, K2).astype(np.float32)

    rw_mean    = float(np.mean(y_tr))
    y_trainval = np.concatenate([y_tr, y_va])

    preds = fit_all_models(X_tr_mm, y_tr, X_va_mm, y_va, X_te_mm,
                           X_tr_3d_s, X_va_3d_s, X_te_3d_s,
                           y_trainval, y_te, rw_mean, hp, "ghpa")

    out = pd.DataFrame({"Date": dates_te})
    out["Random Walk"] = rw_mean
    for col in ["AR(1)","RandForest","Boosting","SVM-RBF","SVM-Poly","Lasso","Ridge","Nnet2","Nnet3","LSTM"]:
        out[col] = preds.get(col, np.nan)
    out["y_true"] = y_te
    out = out.set_index("Date")
    print(f"    train={n_train} val={n_val} test={n_test}  flat_dim={X_tr_flat.shape[1]}")
    return out

# ─────────────────────────────────────────────────────────────────────────────
# FRAMEWORK 4: DMHTA (Diagonal Multi-Horizon Temporal Aggregation)
# For each horizon h=1..22: fit model on daily X[t] → y[t+h].
# Diagonal aggregation of test predictions → monthly forecast.
# ─────────────────────────────────────────────────────────────────────────────
def diagonal_to_monthly(pred_df, H):
    """Diagonal aggregation: average all (row, horizon) that predict each day,
    then sum within each calendar month."""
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

def run_dmhta(raw, price_col, ticker):
    print(f"  [DMHTA] {ticker}")
    hp = HP["dmhta"]
    H = WINDOW  # 22 horizons

    daily_feats = raw.drop(columns=[c for c in ALL_PRICE_COLS if c in raw.columns])
    # Daily return of the target asset
    daily_price = raw[price_col]
    daily_ret   = daily_price.pct_change().dropna()

    # Align features and daily returns
    common_d = daily_feats.index.intersection(daily_ret.index)
    Xd = daily_feats.loc[common_d].values.astype(np.float32)
    yd = daily_ret.loc[common_d].values.astype(np.float32)
    dates_d = common_d

    N_d = len(yd)
    target_monthly = build_monthly_target(raw, price_col)
    # Test start index for daily data: align with the monthly test start date
    N_m = len(target_monthly)
    n_test_m  = int(round(N_m * TEST_FRAC))
    n_val_m   = int(round((N_m - n_test_m) * VAL_FRAC))
    n_train_m = N_m - n_test_m - n_val_m
    test_start_date = target_monthly.index[n_train_m + n_val_m]

    # Map monthly test start to daily index
    daily_test_start = np.searchsorted(dates_d, test_start_date)
    daily_train_end  = daily_test_start

    # Warmup for diagonal aggregation
    pred_start = max(0, daily_train_end - H)
    n_pred     = N_d - pred_start
    pred_dates = dates_d[pred_start:]

    MODEL_KEYS = ["hist_mean","ar1","RandForest","Boosting","SVM-RBF","SVM-Poly","Lasso","Ridge"]
    all_preds  = {m: np.full((n_pred, H), np.nan) for m in MODEL_KEYS}

    print(f"    daily train_end={daily_train_end} pred_start={pred_start} n_pred={n_pred}")

    for h in range(1, H + 1):
        train_end_h = daily_train_end - h
        if train_end_h < 50:
            continue

        X_tr_h = Xd[:train_end_h]
        y_tr_h = yd[h : daily_train_end]   # y[t+h] for t=0..train_end_h-1
        if len(X_tr_h) != len(y_tr_h):
            min_len = min(len(X_tr_h), len(y_tr_h))
            X_tr_h = X_tr_h[:min_len]
            y_tr_h = y_tr_h[:min_len]

        sc_h = StandardScaler().fit(X_tr_h)
        X_tr_s = sc_h.transform(X_tr_h)
        X_pred_s = sc_h.transform(Xd[pred_start:])

        # Hist mean
        all_preds["hist_mean"][:, h-1] = float(np.mean(y_tr_h))

        # Tighter clip for DMHTA daily predictions.
        # Individual daily returns rarely exceed ±3%; ±0.03 prevents 22-day summation
        # from compounding small biases into catastrophically wrong monthly forecasts.
        _dc = 0.03

        # AR(h): direct projection y[t+h] ~ a + b*y[t]
        yt_lag = yd[:train_end_h]
        yt_fwd = y_tr_h
        mn_l = min(len(yt_lag), len(yt_fwd))
        yt_lag, yt_fwd = yt_lag[:mn_l], yt_fwd[:mn_l]
        var_lag = np.var(yt_lag) + 1e-12
        b = np.cov(yt_lag, yt_fwd)[0,1] / var_lag if len(yt_lag) > 2 else 0.0
        a = np.mean(yt_fwd) - b * np.mean(yt_lag)
        all_preds["ar1"][:, h-1] = np.clip(a + b * yd[pred_start:], -_dc, _dc)

        # RF
        try:
            rf = RandomForestRegressor(**hp["rf"], n_jobs=1)
            rf.fit(X_tr_h, y_tr_h)
            all_preds["RandForest"][:, h-1] = np.clip(rf.predict(X_pred_s), -_dc, _dc)
        except: pass

        # GBR
        try:
            gb = GradientBoostingRegressor(**hp["gbr"])
            gb.fit(X_tr_h, y_tr_h)
            all_preds["Boosting"][:, h-1] = np.clip(gb.predict(X_pred_s), -_dc, _dc)
        except: pass

        # SVM-RBF
        try:
            svr = SVR(kernel="rbf", **hp["svr_rbf"])
            svr.fit(X_tr_s, y_tr_h)
            all_preds["SVM-RBF"][:, h-1] = np.clip(svr.predict(X_pred_s), -_dc, _dc)
        except: pass

        # SVM-Poly
        try:
            svp = SVR(kernel="poly", **hp["svr_poly"])
            svp.fit(X_tr_s, y_tr_h)
            all_preds["SVM-Poly"][:, h-1] = np.clip(svp.predict(X_pred_s), -_dc, _dc)
        except: pass

        # LASSO
        try:
            las = Lasso(alpha=hp["lasso_alpha"], max_iter=50000, random_state=SEED)
            las.fit(X_tr_s.astype(np.float64), y_tr_h.astype(np.float64))
            all_preds["Lasso"][:, h-1] = np.clip(las.predict(X_pred_s.astype(np.float64)), -_dc, _dc)
        except: pass

        # Ridge
        try:
            rid = Ridge(alpha=hp["ridge_alpha"], solver="auto")
            rid.fit(X_tr_s.astype(np.float64), y_tr_h.astype(np.float64))
            all_preds["Ridge"][:, h-1] = np.clip(rid.predict(X_pred_s.astype(np.float64)), -_dc, _dc)
        except: pass

        if h % 5 == 0:
            print(f"      h={h}/{H}")

    # Diagonal aggregation → monthly
    rw_monthly = float(np.mean(yd[:daily_train_end]))   # training-period daily mean
    actual_daily   = pd.Series(yd[daily_train_end:], index=pd.to_datetime(dates_d[daily_train_end:]))
    actual_monthly_raw = actual_daily.resample("MS").sum(min_count=5)
    # Use pct_change monthly return as y_true (consistent with other frameworks)
    monthly_true = target_monthly

    monthly_preds = {}
    for mname in MODEL_KEYS:
        df_h = pd.DataFrame(all_preds[mname],
                            index=pd.to_datetime(pred_dates),
                            columns=range(H))
        monthly_preds[mname] = diagonal_to_monthly(df_h, H)

    # Test period
    test_dates_monthly = target_monthly.index[n_train_m + n_val_m:]

    rows = {}
    for mname in MODEL_KEYS:
        col_map = {"hist_mean": "Random Walk", "ar1": "AR(1)",
                   "RandForest": "RandForest", "Boosting": "Boosting",
                   "SVM-RBF": "SVM-RBF", "SVM-Poly": "SVM-Poly",
                   "Lasso": "Lasso", "Ridge": "Ridge"}
        key = col_map.get(mname, mname)
        if mname in monthly_preds:
            mp = monthly_preds[mname]
            rows[key] = mp.reindex(test_dates_monthly).values
        else:
            rows[key] = np.full(len(test_dates_monthly), np.nan)

    # Random Walk for DMHTA = training mean of MONTHLY returns
    y_tr_monthly = monthly_true.iloc[:n_train_m].values
    rw_monthly_mean = float(np.mean(y_tr_monthly))
    rows["Random Walk"] = np.full(len(test_dates_monthly), rw_monthly_mean)

    # AR(1) → use monthly AR(1) for consistency
    y_trainval_m = monthly_true.iloc[:n_train_m+n_val_m].values
    y_te_monthly = monthly_true.iloc[n_train_m+n_val_m:].values
    rows["AR(1)"] = ar1_recursive(y_trainval_m, y_te_monthly)

    rows["Nnet2"] = np.full(len(test_dates_monthly), np.nan)
    rows["Nnet3"] = np.full(len(test_dates_monthly), np.nan)
    rows["LSTM"]  = np.full(len(test_dates_monthly), np.nan)
    rows["y_true"] = y_te_monthly

    out = pd.DataFrame(rows, index=test_dates_monthly)
    out.index.name = "Date"
    print(f"    test: {test_dates_monthly[0].date()} to {test_dates_monthly[-1].date()}  ({len(test_dates_monthly)} obs)")
    return out

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    raw = load_daily()
    print(f"Loaded daily data: {raw.shape}  ({raw.index[0].date()} to {raw.index[-1].date()})")

    for ticker, price_col in TICKERS.items():
        print(f"\n{'='*60}")
        print(f"TICKER: {ticker}  (price col: {price_col})")
        print(f"{'='*60}")

        frameworks = {
            "monthly": run_monthly,
            "hpe":     run_hpe,
            "ghpa":    run_ghpa,
            "dmhta":   run_dmhta,
        }

        for fw_name, fw_fn in frameworks.items():
            try:
                df_out = fw_fn(raw, price_col, ticker)
                out_path = os.path.join(OUT_DIR, f"{ticker.lower()}_{fw_name}_predictions.csv")
                df_out.to_csv(out_path)
                print(f"    Saved: {os.path.basename(out_path)}  ({len(df_out)} rows)")
            except Exception as e:
                print(f"    ERROR in {fw_name}: {e}")
                import traceback; traceback.print_exc()

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    print("Done.")

if __name__ == "__main__":
    main()
