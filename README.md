# Mixed-Frequency Forecasting

Code sample from a dissertation chapter on whether **daily (high-frequency) predictors
improve monthly stock-return forecasting**, evaluated on five assets (SPY, NVDA, JPM,
XOM, LLY) against a monthly-only baseline and a Factor-MIDAS benchmark.

This repo is a curated subset of a larger research codebase: the modeling and
evaluation pipeline, with raw data, result files, and notebooks omitted. It's meant
to show how the core methods are implemented, not to be a drop-in runnable project.

## The problem

Standard monthly-return forecasting throws away everything that happens *inside*
the month. This project asks: does encoding the within-month daily path add
predictive signal over a same-information monthly baseline, once feature-selection
and look-ahead pitfalls are controlled for? Four modeling strategies are compared
head-to-head with an identical train/validation/test split and evaluation harness.

## Frameworks

| Framework | Idea | Core file |
|---|---|---|
| **Monthly baseline** | Standard ML on monthly-aggregated predictors | [`experiments/exp_monthly_only.py`](experiments/exp_monthly_only.py) |
| **HPE** (High-frequency Path Embedding) | Flatten the last 22 trading days of each predictor into one wide monthly feature vector | [`experiments/exp_daily_to_monthly.py`](experiments/exp_daily_to_monthly.py), [`windows/flatten_windows.py`](windows/flatten_windows.py) |
| **GHPA** (Group-structured HPE + Autoencoding) | LASSO screens predictors first, then an autoencoder compresses each 22-day path before the ML stage | [`experiments/exp_autoencoder.py`](experiments/exp_autoencoder.py), [`models/autoencoder.py`](models/autoencoder.py), [`features/lasso_selection.py`](features/lasso_selection.py) |
| **DMHTA** (Diagonal Multi-Horizon Temporal Aggregation) | Fit daily h-step-ahead forecasts, then aggregate them into a monthly prediction along the forecast-horizon diagonal | [`experiments/exp_daily_multihorizon.py`](experiments/exp_daily_multihorizon.py), [`main.py`](main.py) |
| **Factor-MIDAS** | LASSO-selected predictors → PCA factors → Exponential Almon lag weighting (classic MIDAS benchmark) | [`factor_midas.py`](factor_midas.py) |

All four ML frameworks share the same feature-construction utilities
([`features/`](features/), [`windows/`](windows/)), model zoo
([`models/`](models/): OLS/Lasso/Ridge, RF, GBM, SVR, MLP, LSTM), hyperparameter
search ([`models/tuning_halving.py`](models/tuning_halving.py) — successive-halving
CV as the fast default, with Optuna variants alongside), and evaluation logic
([`evaluation/`](evaluation/)).

## Statistical rigor

Beating a baseline on a small out-of-sample window is easy to do by accident. This
project treats that as a first-class risk rather than an afterthought:

- **[`run_dm_tests.py`](run_dm_tests.py)** — Diebold-Mariano tests (with the
  Harvey-Leybourne-Newbold small-sample correction) for every model × framework ×
  period, testing whether a high-frequency method actually beats the monthly
  baseline or whether the gap is noise.
- **[`mCS.py`](mCS.py)** — Model Confidence Set procedure to identify the subset of
  models that are statistically indistinguishable from the best performer, instead
  of trusting a single point-estimate ranking.
- **[`conservative_rerun/run_conservative.py`](conservative_rerun/run_conservative.py)**
  — a full reproduction of all 4 frameworks × 5 assets under deliberately strict
  design choices: fixed (not validation-tuned) hyperparameters, all scalers and
  feature selection fit on the training split only, expanding-window recursive
  AR(1)/Random Walk benchmarks, and neural-net early stopping used only as a
  stopping rule, never for hyperparameter selection. Written after auditing the
  original pipeline for the usual sources of inflated out-of-sample R² —
  model-selection bias from reporting the best of 11 models, small-sample noise in
  the pre-COVID split, and validation-set leakage into hyperparameter search — and
  built to be immune to all three by construction.

## Layout

```
main.py                        # DMHTA data-prep entry point
factor_midas.py                # Factor-MIDAS benchmark
run_dm_tests.py                # Diebold-Mariano significance tests
mCS.py                         # Model Confidence Set
features/                      # daily/monthly feature engineering, LASSO screening
windows/                       # 22-day rolling window construction + flattening
models/                        # baselines, linear, tree, neural, autoencoder, tuning
evaluation/                    # metrics + pre/post-COVID subperiod evaluation
experiments/                   # one script per framework, wiring the pieces above together
conservative_rerun/            # bias-hardened reproduction of the full study
```

## Requirements

```bash
pip install -r requirements.txt
```

Data files, notebooks, and generated result tables are intentionally not included.
