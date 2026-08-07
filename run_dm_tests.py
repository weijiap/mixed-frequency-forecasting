"""
run_dm_tests.py
===============
Diebold-Mariano tests comparing each HF method (HPE, GHPA, DMHTA)
against the Monthly baseline, for each base learner, across three periods.

H0 : E[L_Monthly] = E[L_HF]   (equal predictive accuracy)
H1 : E[L_Monthly] > E[L_HF]   (one-sided: HF method is BETTER than Monthly)

Loss: squared prediction error  L_t = (y_t - yhat_t)^2
Loss differential: d_t = L_Monthly_t - L_HF_t   (positive = HF wins)

DM statistic = d_bar / sqrt(HAC_var(d) / T)

Harvey-Leybourne-Newbold (1997) small-sample correction:
  DM* = sqrt((T + 1 - 2h + h(h-1)/T) / T) * DM  ~  t(T-1)
  For h=1: DM* = sqrt((T-1)/T) * DM

p-values:
  Two-sided : 2 * min(P(t > DM*), P(t < DM*))
  One-sided  : P(t > DM*)   [HF beats Monthly]
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

# ← change ASSET here, or pass on command line: python run_dm_tests.py JPM
ASSET     = sys.argv[1].upper() if len(sys.argv) > 1 else "NVDA"
CODE_PATH = os.path.dirname(os.path.abspath(__file__))

PERIODS = [
    ("Full",       "2017-10-01", "2023-12-01"),
    ("Pre-COVID",  "2017-10-01", "2020-02-29"),
    ("Post-COVID", "2020-02-29", "2023-12-01"),
]

MODELS = ["Random Walk", "AR(1)", "RandForest", "Boosting",
          "SVM-RBF", "SVM-Poly", "Lasso", "Ridge", "Nnet2", "Nnet3", "LSTM"]

_a = ASSET.lower()
COMPARISONS = [
    ("HPE",   f"{_a}_hpe_predictions.csv"),
    ("GHPA",  f"{_a}_ghpa_predictions.csv"),
    ("DMHTA", f"{_a}_dmhta_predictions.csv"),
]

# ─────────────────────────────────────────────────────────────────────────────

def hac_variance(d, h=1):
    """Newey-West HAC variance of d with h-1 lags (h=1 → no autocorr correction)."""
    T = len(d)
    gamma0 = np.var(d, ddof=1)
    if h <= 1:
        return gamma0
    hac = gamma0
    for lag in range(1, h):
        gamma_lag = np.mean((d[lag:] - np.mean(d)) * (d[:-lag] - np.mean(d)))
        hac += 2 * (1 - lag / h) * gamma_lag
    return hac


def dm_test(loss_base, loss_hf, h=1):
    """
    Diebold-Mariano test with HLN small-sample correction.

    Parameters
    ----------
    loss_base : squared errors of baseline (Monthly)
    loss_hf   : squared errors of HF method
    h         : forecast horizon (1 for one-step-ahead monthly)

    Returns
    -------
    dm_stat   : raw DM statistic
    dm_hlm    : HLN-corrected DM statistic
    pval_2s   : two-sided p-value (t distribution, df=T-1)
    pval_1s   : one-sided p-value (H1: HF better, i.e. d_bar > 0)
    d_bar     : mean loss differential
    """
    d = loss_base - loss_hf          # positive = HF wins
    T = len(d)
    d_bar = np.mean(d)

    var_d = hac_variance(d, h=h)
    if var_d <= 0:
        return np.nan, np.nan, np.nan, np.nan, d_bar

    se = np.sqrt(var_d / T)
    dm_stat = d_bar / se

    # HLN correction factor for h=1: sqrt((T-1)/T)
    correction = np.sqrt((T + 1 - 2*h + h*(h-1)/T) / T)
    dm_hlm = correction * dm_stat

    # Compare to t(T-1)
    pval_2s = 2 * stats.t.sf(abs(dm_hlm), df=T - 1)
    pval_1s = stats.t.sf(dm_hlm, df=T - 1)   # P(t > dm_hlm): HF beats Monthly

    return dm_stat, dm_hlm, pval_2s, pval_1s, d_bar


# ─────────────────────────────────────────────────────────────────────────────
# Load prediction files
# ─────────────────────────────────────────────────────────────────────────────

monthly_df = pd.read_csv(os.path.join(CODE_PATH, f"{ASSET.lower()}_monthly_predictions.csv"),
                         index_col="Date", parse_dates=True)

hf_dfs = {}
for name, fname in COMPARISONS:
    hf_dfs[name] = pd.read_csv(os.path.join(CODE_PATH, fname),
                                index_col="Date", parse_dates=True)

# ─────────────────────────────────────────────────────────────────────────────
# Run DM tests
# ─────────────────────────────────────────────────────────────────────────────

def sig_star(pval):
    if pval <= 0.01: return "***"
    if pval <= 0.05: return "**"
    if pval <= 0.10: return "*"
    return ""

all_rows = []

for pname, ps, pe in PERIODS:
    print(f"\n{'='*80}")
    print(f"Period: {pname}  ({ps} to {pe})")
    print(f"{'='*80}")

    # Header
    hdr = f"  {'Model':<14}"
    for name, _ in COMPARISONS:
        hdr += f"  {name+' DM':>10}  {name+' p(2s)':>10}  {name+' p(1s)':>10}"
    print(hdr)
    print("  " + "-" * (14 + len(COMPARISONS) * 34))

    for model in MODELS:
        if model not in monthly_df.columns:
            continue

        # Monthly losses over this period
        m_mask = (monthly_df.index >= pd.Timestamp(ps)) & \
                 (monthly_df.index <= pd.Timestamp(pe))
        m_sub  = monthly_df[m_mask]
        y_m    = m_sub["y_true"].values
        yhat_m = m_sub[model].values
        L_m    = (y_m - yhat_m) ** 2

        row = {"Period": pname, "Model": model}
        line = f"  {model:<14}"

        for hf_name, _ in COMPARISONS:
            df_hf = hf_dfs[hf_name]

            # Find common dates between Monthly and HF framework
            common = monthly_df.index[m_mask].intersection(df_hf.index)
            if len(common) < 10 or model not in df_hf.columns:
                line += f"  {'n/a':>10}  {'n/a':>10}  {'n/a':>10}"
                row[f"{hf_name}_DM"]   = np.nan
                row[f"{hf_name}_p2s"]  = np.nan
                row[f"{hf_name}_p1s"]  = np.nan
                row[f"{hf_name}_dbar"] = np.nan
                continue

            # HF losses on common dates
            y_hf    = df_hf.loc[common, "y_true"].values
            yhat_hf = df_hf.loc[common, model].values
            L_hf    = (y_hf - yhat_hf) ** 2

            # Monthly losses on same common dates
            yhat_m_common = monthly_df.loc[common, model].values
            y_m_common    = monthly_df.loc[common, "y_true"].values
            L_m_common    = (y_m_common - yhat_m_common) ** 2

            T = len(common)
            dm, dm_hlm, p2s, p1s, dbar = dm_test(L_m_common, L_hf, h=1)

            sign = "+" if dbar > 0 else ""
            stars = sig_star(p1s)   # one-sided significance
            dm_str   = f"{sign}{dm_hlm:6.3f}{stars}"
            p2s_str  = f"{p2s:.4f}"
            p1s_str  = f"{p1s:.4f}"

            line += f"  {dm_str:>10}  {p2s_str:>10}  {p1s_str:>10}"
            row[f"{hf_name}_T"]    = T
            row[f"{hf_name}_DM"]   = round(dm_hlm, 4)
            row[f"{hf_name}_p2s"]  = round(p2s, 4)
            row[f"{hf_name}_p1s"]  = round(p1s, 4)
            row[f"{hf_name}_dbar"] = round(float(dbar), 6)

        print(line)
        all_rows.append(row)

# ─────────────────────────────────────────────────────────────────────────────
# Save results
# ─────────────────────────────────────────────────────────────────────────────

out = pd.DataFrame(all_rows)
out_path = os.path.join(CODE_PATH, f"{ASSET.lower()}_dm_test_results.csv")
out.to_csv(out_path, index=False)

print(f"\n\nDM test results saved -> {out_path}")
print("\nNotes:")
print("  DM statistic: HLN-corrected, compared to t(T-1)")
print("  Positive DM  = HF method has LOWER loss than Monthly (HF wins)")
print("  Negative DM  = HF method has HIGHER loss than Monthly (Monthly wins)")
print("  p(1s): one-sided p-value for H1: HF better than Monthly")
print("  * p<0.10  ** p<0.05  *** p<0.01  (one-sided)")
