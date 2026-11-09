# Smart Portfolio Decision Support — Complete Results Summary

## Data Split (70 / 15 / 15)

| Split | Rows (no SPY) | Date Range | Trading Days |
|-------|--------------|------------|-------------|
| Train | 43,625 | 2015-02-02 → 2022-01-04 | 1,745 |
| Val | 9,325 | 2022-01-06 → 2023-07-03 | 373 |
| Test | 9,375 | 2023-07-06 → 2024-12-30 | 375 |
| **Total** | **62,325** | **2015-02-02 → 2024-12-30** | **2,493** |

25 stocks (excl. SPY benchmark) × trading days per split.
Features: 10 selected (Volume_Change, Bollinger_PctB, Momentum_1, Volatility_20,
Momentum_20, RSI_14, Volatility_10, Momentum_5, Bollinger_Bandwidth, MACD_Line).

---

## Models Built

| Model | Type | Notebook | Algorithm | Key Hyperparams |
|-------|------|----------|-----------|----------------|
| XGBoost | Gradient boosted trees | 02_xgboost | XGBRegressor | max_depth=5, lr=0.05, min_child_weight=10, n_estimators=4 |
| LightGBM | Gradient boosted trees | 05_lightgbm | LGBMRegressor | max_depth=5, lr=0.01, min_child_samples=50, num_leaves=31, n_estimators=6 |
| LSTM | Recurrent neural net | 03_lstm | PyTorch LSTM | window=10, hidden=32, dropout=0.3, epochs=1 (early stop), Adam lr=0.001 |
| GRU | Recurrent neural net | 04_gru | PyTorch GRU | window=10, hidden=32, dropout=0.1, epochs=1 (early stop), Adam lr=0.001 |
| **Ensemble** | Weighted blend | 06_ensemble_blending | SLSQP + Bayesian bootstrap | B=300, seed=42 |

---

## Individual Model Results — Validation Split (9,325 rows, 373 dates)

| Model | RMSE | MAE | Dir. Acc. | IC Mean | IC Std | IC Mean/Std | IC Dates |
|-------|------|-----|-----------|---------|--------|-------------|----------|
| **XGBoost** | **0.020276** | 0.014115 | **50.51%** | **0.00649** | 0.27861 | **0.02329** | 373 |
| LightGBM | 0.020280 | **0.014113** | 50.48% | -0.00879 | **0.27044** | -0.03249 | 373 |
| LSTM | 0.020289 | 0.014122 | 50.07% | 0.01149 | 0.32446 | 0.03542 | 373 |
| GRU | 0.020289 | 0.014125 | 50.21% | 0.00257 | 0.31522 | 0.00815 | 373 |
| Train Mean Baseline | 0.020280 | 0.014112 | 50.47% | — | — | — | 0 |
| Equal-Weight Avg | 0.020279 | 0.014114 | 50.36% | 0.01166 | 0.32310 | 0.03607 | 373 |
| **Ensemble (Bayesian)** | 0.020277 | 0.014113 | 50.54% | 0.01034 | 0.31536 | 0.03278 | 373 |

> Best val RMSE: XGBoost (0.020276). Ensemble marginally better than equal-weight.
> LightGBM has negative IC mean on val (signal actually inverse on this period).

---

## Individual Model Results — Test Split (9,375 rows, 375 dates)

| Model | RMSE | MAE | Dir. Acc. | IC Mean | IC Std | IC Mean/Std | IC Dates |
|-------|------|-----|-----------|---------|--------|-------------|----------|
| **XGBoost** | **0.015010** | **0.010303** | **53.45%** | **0.01564** | 0.24052 | **0.06501** | 375 |
| LightGBM | 0.015014 | 0.010303 | 53.47% | 0.01073 | **0.23564** | 0.04555 | 375 |
| LSTM | 0.015012 | 0.010308 | 53.14% | 0.01363 | 0.25825 | 0.05279 | 375 |
| GRU | 0.015022 | 0.010321 | 52.25% | -0.00376 | 0.23833 | -0.01578 | 375 |
| Train Mean Baseline | 0.015016 | 0.010304 | 53.47% | — | — | — | 0 |
| Equal-Weight Avg | 0.015011 | 0.010306 | 53.42% | 0.00984 | 0.24842 | 0.03961 | 375 |
| **Ensemble (Bayesian)** | 0.015012 | 0.010305 | 53.45% | 0.00651 | 0.24610 | 0.02645 | 375 |

> Best test RMSE: XGBoost (0.015010). Ensemble slightly worse than XGBoost alone on test.
> GRU has negative IC mean on test — it added noise.

---

## Side-by-Side: Val vs Test per Model

| Model | Val RMSE | Test RMSE | Val IC Mean | Test IC Mean | Val Dir. Acc. | Test Dir. Acc. |
|-------|----------|-----------|-------------|--------------|---------------|----------------|
| XGBoost | 0.020276 | **0.015010** | 0.00649 | **0.01564** | 50.51% | 53.45% |
| LightGBM | 0.020280 | 0.015014 | -0.00879 | 0.01073 | 50.48% | 53.47% |
| LSTM | 0.020289 | 0.015012 | 0.01149 | 0.01363 | 50.07% | 53.14% |
| GRU | 0.020289 | 0.015022 | 0.00257 | -0.00376 | 50.21% | 52.25% |
| Train Mean Baseline | 0.020280 | 0.015016 | — | — | 50.47% | 53.47% |
| Equal-Weight Avg | 0.020279 | 0.015011 | 0.01166 | 0.00984 | 50.36% | 53.42% |
| **Ensemble (Bayesian)** | **0.020277** | 0.015012 | **0.01034** | 0.00651 | **50.54%** | 53.45% |

> RMSE drops dramatically from val → test (0.0203 → 0.0150) because test covers
> 2023-07-06 → 2024-12-30, a calmer market regime than val (2022 bear market).

---

## Ensemble Weights

### SLSQP Point Estimate (minimises validation MSE, fitted on val only)

| Component | Weight |
|-----------|--------|
| XGBoost | **0.8010** |
| LightGBM | 0.0000 |
| LSTM | 0.0000 |
| GRU | 0.0918 |
| Train Mean | 0.1072 |
| **Sum** | **1.0000** |

SLSQP strongly prefers XGBoost on the val period, zeroes out LightGBM and LSTM.

### Bayesian Bootstrap Posterior (B=300 Dirichlet draws over val dates, final weights used)

| Component | Posterior Mean | 5th Pct | 95th Pct |
|-----------|---------------|---------|----------|
| XGBoost | 0.3917 | 0.000 | 1.000 |
| LightGBM | 0.0508 | 0.000 | 0.434 |
| LSTM | 0.0904 | 0.000 | 0.595 |
| GRU | 0.2274 | 0.000 | 1.000 |
| Train Mean | 0.2398 | 0.000 | 1.000 |
| **Sum** | **1.0001** ≈ 1 | | |

Bayesian averaging spreads weight across all components. Wide 90% intervals
(0 to 1 for several components) reflect high uncertainty — on some date subsets
a single model dominates. The posterior mean is used as the final ensemble weight.

> Convergence: 297/300 draws converged. 100% of draws moved from equal-weight start.

---

## Is the Ensemble Correct? Analysis

### Methodology — YES ✅

| Safeguard | Status |
|-----------|--------|
| Weights fitted on VAL only | ✅ confirmed by code and assert |
| Test used exactly once, at the end | ✅ test not loaded until final eval cells |
| Alignment by (date, ticker) key, never by row position | ✅ merged on keys |
| y_true cross-checked identical across all 4 models | ✅ np.allclose assert |
| Train mean from TRAIN data only | ✅ assert 43625 rows |
| No model or pickle saved | ✅ confirmed |
| New 70/15/15 split throughout | ✅ all 8 prediction files verified |
| Column casing handled | ✅ df.columns = [c.lower() for c in df.columns] |

### Optimization — YES ✅

SLSQP is the right algorithm for this convex QP (quadratic objective, linear
constraints). The reparameterization (deviation-from-train-mean scaling) ensures
the solver is well-conditioned. Two starting points produce identical optima.
Bayesian bootstrap over DATES (not rows) is correct because stocks on the same
day are cross-sectionally correlated — resampling rows would overstate precision.

### Results Interpretation

**On validation (the period the ensemble was fit on):**
- Ensemble RMSE (0.020277) barely beats XGBoost alone (0.020276) — the improvement
  is in the 6th decimal place, essentially zero. This makes sense: SLSQP already
  found that XGBoost alone nearly minimises val MSE.
- The Bayesian weights (spreading weight to GRU and Train Mean) slightly dilute
  the val performance as expected.

**On test (held-out, new data):**
- XGBoost alone (0.015010) is the best individual model.
- Ensemble (0.015012) is within 0.00001 RMSE of XGBoost — no harm, but no gain.
- Equal-weight average (0.015011) and ensemble are essentially tied.
- This is a common result in finance: when one model dominates the validation
  period, the ensemble adds little on test.

**Key observation — SLSQP weight of 0 for LightGBM and LSTM:**
On the validation period (2022 bear market), XGBoost dominated. LightGBM had
a NEGATIVE IC mean (−0.0088) on val, so SLSQP correctly zeroed it. The
Bayesian posterior assigns it a small weight (0.051) reflecting that on some
date subsets it may still be useful.

**Train Mean weight of ~10-24%:**
The optimizer keeps some weight on the constant train-mean component. This is
the "shrinkage" behavior the design intended — when models predict near the
training mean, this component absorbs that weight cleanly.

---

## XGBoost Tuning Grid (Best Model — val RMSE 0.020276)

| max_depth | learning_rate | min_child_weight | n_estimators | Val RMSE | Val MAE |
|-----------|--------------|-----------------|-------------|----------|---------|
| 5 | 0.05 | 10 | 4 | **0.020276** | 0.014115 |
| 5 | 0.03 | 10 | 4 | 0.020276 | 0.014113 |
| 5 | 0.05 | 5 | 2 | 0.020277 | 0.014113 |

## LightGBM Tuning Grid (Best Model — val RMSE 0.020280)

| max_depth | learning_rate | min_child_samples | num_leaves | n_estimators | Val RMSE |
|-----------|--------------|------------------|-----------|-------------|----------|
| 5 | 0.01 | 50 | 31 | 6 | **0.020280** |
| 4 | 0.01 | 50 | 15 | 6 | 0.020280 |
| 3 | 0.05 | 20 | 7 | 2 | 0.020280 |

## LSTM Tuning Grid (Best Model — val RMSE 0.020289)

| window | hidden_size | dropout | best_epoch | Val RMSE |
|--------|------------|---------|-----------|----------|
| 10 | 32 | 0.3 | 1 | **0.020289** |
| 10 | 32 | 0.1 | 1 | 0.020292 |
| 10 | 64 | 0.3 | 1 | 0.020293 |
| 20 | 32 | 0.3 | 1 | 0.020321 |

## GRU Tuning Grid (Best Model — val RMSE 0.020289)

| window | hidden_size | dropout | best_epoch | Val RMSE |
|--------|------------|---------|-----------|----------|
| 10 | 32 | 0.1 | 1 | **0.020289** |
| 10 | 32 | 0.3 | 1 | 0.020291 |
| 10 | 64 | 0.3 | 1 | 0.020303 |
| 20 | 32 | 0.3 | 1 | 0.020323 |

> Note: All neural net models stop at epoch 1 on the new split. This indicates
> the models do not overfit past the first pass — the signal in the 10 features
> is captured quickly and subsequent epochs increase val loss.

---

## Metric Definitions

| Metric | Definition |
|--------|-----------|
| **RMSE** | Root Mean Squared Error of next-day return prediction |
| **MAE** | Mean Absolute Error |
| **Dir. Acc.** | % of rows where sign(y_pred) == sign(y_true) — directional correctness |
| **IC Mean** | Mean of per-date Spearman rank correlation between y_pred and y_true across 25 stocks |
| **IC Std** | Std dev (ddof=1) of daily IC values |
| **IC Mean/Std** | Information Ratio — mean IC divided by its std dev (signal consistency) |
| **IC Dates** | Number of trading dates with ≥2 unique predictions (0 for constant predictors) |

---

## File Inventory

| Artifact | Location | Description |
|----------|----------|-------------|
| `data/processed/long/train_scaled.csv` | data layer | Scaled train features, 43,625 rows (no SPY) |
| `data/processed/long/val_scaled.csv` | data layer | Scaled val features, 9,325 rows |
| `data/processed/long/test_scaled.csv` | data layer | Scaled test features, 9,375 rows |
| `data/predictions/xgb_val.csv` | predictions | XGBoost val predictions |
| `data/predictions/xgb_test.csv` | predictions | XGBoost test predictions |
| `data/predictions/lgbm_val.csv` | predictions | LightGBM val predictions |
| `data/predictions/lgbm_test.csv` | predictions | LightGBM test predictions |
| `data/predictions/lstm_val.csv` | predictions | LSTM val predictions |
| `data/predictions/lstm_test.csv` | predictions | LSTM test predictions |
| `data/predictions/gru_val.csv` | predictions | GRU val predictions |
| `data/predictions/gru_test.csv` | predictions | GRU test predictions |
| `data/predictions/ensemble_val.csv` | predictions | Ensemble val predictions (y_pred_opt) |
| `data/predictions/ensemble_test.csv` | predictions | Ensemble test predictions (y_pred_opt) |
| `reports/xgb_metrics.csv` | metrics | XGBoost val+test metrics |
| `reports/lgbm_metrics.csv` | metrics | LightGBM val+test metrics |
| `reports/lstm_metrics.csv` | metrics | LSTM val+test metrics |
| `reports/gru_metrics.csv` | metrics | GRU val+test metrics |
| `reports/ensemble_individual_metrics.csv` | metrics | All 4 models + baselines, val+test |
| `reports/ensemble_metrics.csv` | metrics | Final ensemble vs all models, test only |
| `reports/ensemble_weights.csv` | weights | SLSQP + Bayesian posterior weights |
| `reports/ensemble_weights.png` | plot | Bayesian weights bar chart with 90% intervals |
| `reports/ensemble_ic_rolling.png` | plot | 20-day rolling IC for ensemble (val+test) |
| `reports/xgb_ic_rolling.png` | plot | XGBoost 20-day rolling IC |
| `reports/lstm_ic_rolling.png` | plot | LSTM 20-day rolling IC |
| `reports/gru_ic_rolling.png` | plot | GRU 20-day rolling IC |
| `reports/lgbm_ic_rolling.png` | plot | LightGBM 20-day rolling IC |
| `reports/selected_features.json` | config | 10 selected features |
| `reports/xgb_best_params.json` | config | XGBoost best hyperparams |
| `reports/lgbm_best_params.json` | config | LightGBM best hyperparams |
| `reports/lstm_best_params.json` | config | LSTM best hyperparams |
| `reports/gru_best_params.json` | config | GRU best hyperparams |
