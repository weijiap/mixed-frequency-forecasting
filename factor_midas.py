"""
factor_midas.py
===============
Factor-MIDAS benchmark -- to be compared against GHPA / HPE / DMHTA.

Variable selection mirrors run_ghpa_mcs.py exactly:
  - Monthly-mean of the 22-day window  (shape: n_months x K, NOT n_months x 22K)
  - StandardScaler fit on TRAIN
  - Try alpha grid [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
  - Pick alpha with lowest VALIDATION MSE
  - Select features with |coef| > 0
  - Fallback: progressively lower alpha -> top-10 by |coef|

MIDAS step (on the K' selected features):
  - Extract full 22-day windows for selected features only
  - MinMaxScale path windows (fit on TRAIN, same as GHPA)
  - PCA on train to get q factors
  - Exp-Almon weight search on VALIDATION
  - OLS on TRAIN+VAL with best weights, predict TEST

Data split (same as run_ghpa_mcs.py):
  n_test  = round(N * 0.35)
  n_val   = round((N - n_test) * 0.20)
  n_train = N - n_test - n_val

Output: {ticker}_factormidas_predictions.csv
        Date | Factor-MIDAS | y_true
        (same index format as *_ghpa_predictions.csv)

Usage:
  python factor_midas.py            # all 5 tickers
  python factor_midas.py JPM        # single ticker
"""

import os, sys, warnings, random
warnings.filterwarnings("ignore")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"]  = "-1"
os.environ["PYTHONHASHSEED"]        = "42"

import numpy as np
import pandas as pd
from itertools import product
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "data", "raw", "final_merged_data_with_stocks.csv")
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))

NUM_DAYS  = 22    # trading-day window
N_FACTORS = 5     # PCA components

# Same alpha grid as GHPA (from asset_hyperparams.py)
LASSO_ALPHAS  = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
LASSO_FALLBACK = [5e-5, 2e-5, 1e-5, 5e-6, 1e-6]
LASSO_MAX_ITER = 20000

# Exp-Almon grid
THETA1 = np.linspace(-0.5, 0.5, 11)
THETA2 = np.linspace(-0.10, 0.0, 6)

# Ticker -> (target close column, all stock columns to drop from predictors)
ALL_STOCK_COLS = ["SPY", "NVDA_CLOSE", "JPM_CLOSE", "XOM_CLOSE", "LLY_CLOSE"]
TICKER_CONFIG = {
    "SPY":  "SPY",
    "NVDA": "NVDA_CLOSE",
    "JPM":  "JPM_CLOSE",
    "XOM":  "XOM_CLOSE",
    "LLY":  "LLY_CLOSE",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_and_clean(data_path: str) -> pd.DataFrame:
    raw = pd.read_csv(data_path).set_index("Date")
    raw.index = pd.to_datetime(raw.index)
    for col in raw.columns:
        if raw[col].dtype == object:
            try:
                raw[col] = raw[col].str.replace(",", "", regex=False).astype(float)
            except Exception:
                raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.apply(pd.to_numeric, errors="coerce").ffill().bfill()
    raw = raw.fillna(raw.median())
    return raw


def exp_almon_weights(K: int, t1: float, t2: float) -> np.ndarray:
    k = np.arange(1, K + 1, dtype=float)
    raw = np.exp(t1 * k + t2 * k ** 2)
    s = raw.sum()
    return raw / s if (s > 0 and np.isfinite(s)) else np.ones(K) / K


def midas_weighted(F3d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """F3d: (n, K, q)  w: (K,)  ->  (n, q)"""
    return (F3d * w[np.newaxis, :, np.newaxis]).sum(axis=1)


def oos_r2(y_true: np.ndarray, y_pred: np.ndarray, benchmark: float) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_bch = float(np.sum((y_true - benchmark) ** 2))
    return 1.0 - ss_res / ss_bch if ss_bch > 0 else float("nan")


# ---------------------------------------------------------------------------
# Main per-ticker function
# ---------------------------------------------------------------------------

def run_factor_midas(ticker: str) -> pd.DataFrame:
    close_col = TICKER_CONFIG[ticker]
    print(f"\n{'='*70}")
    print(f"  Factor-MIDAS  |  {ticker}")
    print(f"{'='*70}")

    # ------------------------------------------------------------------ #
    # 1. Load data                                                         #
    # ------------------------------------------------------------------ #
    raw = load_and_clean(DATA_PATH)

    monthly_close = raw[close_col].resample("MS").first()
    monthly_ret   = monthly_close.pct_change()
    monthly_ret_shifted = monthly_ret.shift(-1)     # predict NEXT month

    # Drop ALL stock price columns (including target) from predictors
    daily = raw.drop(columns=[c for c in ALL_STOCK_COLS if c in raw.columns])
    daily.index          = daily.index.normalize()
    monthly_ret.index    = monthly_ret.index.normalize()
    monthly_ret_shifted.index = monthly_ret_shifted.index.normalize()

    # ------------------------------------------------------------------ #
    # 2. Build 22-day path windows  (same loop as run_ghpa_mcs.py)        #
    # ------------------------------------------------------------------ #
    X_list, y_list, date_list = [], [], []
    for ms in monthly_ret.index:
        prior = daily[daily.index < ms]
        if len(prior) < NUM_DAYS:
            continue
        win = prior.tail(NUM_DAYS)
        if win.shape[0] != NUM_DAYS:
            continue
        tval = monthly_ret_shifted.get(ms)
        if pd.isna(tval):
            continue
        X_list.append(win.values.astype(np.float32))
        y_list.append(float(tval))
        date_list.append(ms)

    X_3d  = np.stack(X_list)                          # (N, 22, K)
    y_arr = np.array(y_list, dtype=np.float32)
    dates = pd.to_datetime(date_list) + pd.offsets.MonthBegin(1)
    N, D, K = X_3d.shape

    # Split -- identical to run_ghpa_mcs.py
    n_test  = int(round(N * 0.35))
    n_val   = int(round((N - n_test) * 0.20))
    n_train = N - n_test - n_val

    X_tr3 = X_3d[:n_train]
    X_va3 = X_3d[n_train:n_train + n_val]
    X_te3 = X_3d[n_train + n_val:]
    y_tr  = y_arr[:n_train]
    y_va  = y_arr[n_train:n_train + n_val]
    y_te  = y_arr[n_train + n_val:]
    d_te  = dates[n_train + n_val:]

    BENCH = float(np.mean(y_tr))

    print(f"  Total: {N}  |  train={n_train}  val={n_val}  test={n_test}")
    print(f"  Test period: {d_te[0].date()} -> {d_te[-1].date()}")
    print(f"  Raw features K={K}")

    # ------------------------------------------------------------------ #
    # 3. LASSO variable selection  (mirrors run_ghpa_mcs.py lines 128-174)#
    #    Monthly mean of 22-day window  ->  (n_months, K)  -- NOT flattened
    # ------------------------------------------------------------------ #
    print("\n  [Step 1] LASSO screening on monthly-mean features ...")

    X_monthly_tr = X_tr3.mean(axis=1)   # (n_train, K) -- mean across 22 days
    X_monthly_va = X_va3.mean(axis=1)   # (n_val,   K)

    lasso_scaler = StandardScaler().fit(X_monthly_tr)
    Xtr_sc = lasso_scaler.transform(X_monthly_tr)
    Xva_sc = lasso_scaler.transform(X_monthly_va)

    best_mse_lasso, best_lasso = float("inf"), None
    for alpha in LASSO_ALPHAS:
        m = Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER, random_state=SEED)
        m.fit(Xtr_sc, y_tr)
        mse = mean_squared_error(y_va, m.predict(Xva_sc))
        if mse < best_mse_lasso:
            best_mse_lasso = mse
            best_lasso = m

    selected_mask = np.abs(best_lasso.coef_) > 0
    K_prime = int(selected_mask.sum())

    # Fallback: progressively lower alpha (same as run_ghpa_mcs.py)
    if K_prime < 5:
        for alpha in LASSO_FALLBACK:
            m = Lasso(alpha=alpha, max_iter=20000, random_state=SEED)
            m.fit(Xtr_sc, y_tr)
            mask_tmp = np.abs(m.coef_) > 0
            if mask_tmp.sum() >= 5:
                selected_mask = mask_tmp
                K_prime = int(selected_mask.sum())
                best_lasso = m
                break
        # Ultimate fallback: top-10 by |coef|
        if K_prime < 5:
            top10 = np.argsort(np.abs(best_lasso.coef_))[-10:]
            selected_mask = np.zeros(K, dtype=bool)
            selected_mask[top10] = True
            K_prime = 10

    sel_names = daily.columns[selected_mask].tolist()
    print(f"  LASSO selected {K_prime}/{K} features  (alpha={best_lasso.alpha})")
    print(f"  Selected: {sel_names}")

    # ------------------------------------------------------------------ #
    # 4. Extract 22-day path for selected features only                    #
    # ------------------------------------------------------------------ #
    X_tr_sel = X_tr3[:, :, selected_mask]   # (n_train, 22, K')
    X_va_sel = X_va3[:, :, selected_mask]
    X_te_sel = X_te3[:, :, selected_mask]

    # MinMaxScale the path windows (fit on TRAIN flat, same as GHPA)
    flat_dim = D * K_prime
    X_tr_flat = X_tr_sel.reshape(n_train, flat_dim)
    X_va_flat = X_va_sel.reshape(n_val,   flat_dim)
    X_te_flat = X_te_sel.reshape(n_test,  flat_dim)

    path_scaler = MinMaxScaler().fit(X_tr_flat)
    X_tr_flat_sc = path_scaler.transform(X_tr_flat)
    X_va_flat_sc = path_scaler.transform(X_va_flat)
    X_te_flat_sc = path_scaler.transform(X_te_flat)

    # Reshape back to 3-D for PCA per daily observation
    X_tr_sc3 = X_tr_flat_sc.reshape(n_train, D, K_prime)
    X_va_sc3 = X_va_flat_sc.reshape(n_val,   D, K_prime)
    X_te_sc3 = X_te_flat_sc.reshape(n_test,  D, K_prime)

    # ------------------------------------------------------------------ #
    # 5. PCA on training daily observations                                #
    #    Stack all (n_train * 22) daily rows -> fit PCA                   #
    # ------------------------------------------------------------------ #
    q = min(N_FACTORS, K_prime)
    pca = PCA(n_components=q, random_state=SEED)
    pca.fit(X_tr_flat_sc.reshape(n_train * D, K_prime))

    evr = pca.explained_variance_ratio_
    print(f"\n  [Step 2] PCA: q={q} factors  "
          f"cumulative variance={evr.sum():.0%}")

    # Factor scores: (n, 22, q)
    F_tr = pca.transform(X_tr_sc3.reshape(n_train * D, K_prime)).reshape(n_train, D, q)
    F_va = pca.transform(X_va_sc3.reshape(n_val   * D, K_prime)).reshape(n_val,   D, q)
    F_te = pca.transform(X_te_sc3.reshape(n_test  * D, K_prime)).reshape(n_test,  D, q)

    # ------------------------------------------------------------------ #
    # 6. Exp-Almon weight grid search on VALIDATION MSE                    #
    # ------------------------------------------------------------------ #
    print("  [Step 3] Exp-Almon weight search on validation ...")

    best_t1, best_t2, best_val_mse = 0.0, 0.0, float("inf")
    for t1, t2 in product(THETA1, THETA2):
        w  = exp_almon_weights(D, t1, t2)
        Aw = midas_weighted(F_tr, w)        # (n_train, q)
        Av = midas_weighted(F_va, w)        # (n_val,   q)
        ols = LinearRegression(fit_intercept=True).fit(Aw, y_tr)
        mse = float(mean_squared_error(y_va, ols.predict(Av)))
        if mse < best_val_mse:
            best_val_mse, best_t1, best_t2 = mse, t1, t2

    best_w = exp_almon_weights(D, best_t1, best_t2)
    print(f"  Best (t1={best_t1:.2f}, t2={best_t2:.3f})  val MSE={best_val_mse:.6f}")

    # ------------------------------------------------------------------ #
    # 7. Final OLS on TRAIN+VAL with best weights -> predict TEST          #
    # ------------------------------------------------------------------ #
    F_tv = np.concatenate([F_tr, F_va], axis=0)
    y_tv = np.concatenate([y_tr, y_va])

    A_tv = midas_weighted(F_tv, best_w)
    A_te = midas_weighted(F_te, best_w)

    ols_final = LinearRegression(fit_intercept=True).fit(A_tv, y_tv)
    y_pred = ols_final.predict(A_te).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 8. Evaluate (same periods as run_ghpa_mcs.py)                        #
    # ------------------------------------------------------------------ #
    PERIODS = [
        ("Full",       "2017-12-01", "2023-12-01"),
        ("Pre-COVID",  "2017-12-01", "2020-02-29"),
        ("Post-COVID", "2020-02-29", "2023-12-01"),
    ]
    y_te_s = pd.Series(y_te, index=d_te)
    yp_s   = pd.Series(y_pred, index=d_te)

    print(f"\n  {'Period':<14} {'OOS-R2':>8} {'MSFE x10-1':>12}")
    print(f"  {'-'*36}")
    for label, ps, pe in PERIODS:
        mask = (y_te_s.index >= ps) & (y_te_s.index <= pe)
        if mask.sum() == 0:
            continue
        r2   = oos_r2(y_te_s[mask].values, yp_s[mask].values, BENCH)
        msfe = float(np.mean((y_te_s[mask].values - yp_s[mask].values) ** 2)) * 10
        print(f"  {label:<14} {r2:>8.4f} {msfe:>12.4f}")

    # ------------------------------------------------------------------ #
    # 9. Save -- same Date/y_true format as *_ghpa_predictions.csv         #
    # ------------------------------------------------------------------ #
    out_df = pd.DataFrame({
        "Factor-MIDAS": y_pred,
        "y_true":       y_te,
    }, index=d_te)
    out_df.index.name = "Date"

    out_path = os.path.join(OUT_DIR, f"{ticker.lower()}_factormidas_predictions.csv")
    out_df.to_csv(out_path)
    print(f"\n  Saved -> {out_path}")
    return out_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tickers = (list(TICKER_CONFIG.keys())
               if len(sys.argv) < 2 or sys.argv[1].upper() == "ALL"
               else [sys.argv[1].upper()])

    results = {}
    for t in tickers:
        results[t] = run_factor_midas(t)

    print("\n" + "=" * 70)
    print("Factor-MIDAS complete.  Output files:")
    for t in tickers:
        print(f"  {t.lower()}_factormidas_predictions.csv")
    print("=" * 70)
