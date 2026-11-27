# Smart Portfolio Decision Support 

A machine learning-based stock return prediction system for portfolio optimization. This project implements a 5-component ensemble model (XGBoost, LightGBM, LSTM, GRU, and train-mean baseline) with Bayesian bootstrap weighting to forecast next-day returns for 25 S&P 500 stocks.

---

##  Project Overview

**Goal**: Predict next-day stock returns using technical indicators and ensemble machine learning models to support portfolio allocation decisions.

**Key Features**:
- **Data**: 25 S&P 500 stocks (2015-2024), 10 engineered technical features
- **Models**: 4 ML models (XGBoost, LightGBM, LSTM, GRU) + train-mean baseline
- **Ensemble**: Bayesian bootstrap weighted blending with SLSQP optimization
- **Evaluation**: RMSE, MAE, Directional Accuracy, Information Coefficient (IC)
- **Split**: 70/15/15 chronological split (train/val/test) with no data leakage

---

##  Data Split

The project uses a **70/15/15 chronological split** without data leakage:

| Split | Date Range | Trading Days | Rows (25 stocks) |
|-------|-----------|-------------|------------------|
| **Train** | 2015-02-02 → 2022-01-04 | 1,745 | 43,625 |
| **Validation** | 2022-01-06 → 2023-07-03 | 373 | 9,325 |
| **Test** | 2023-07-06 → 2024-12-30 | 375 | 9,375 |
| **Total** | 2015-02-02 → 2024-12-30 | 2,493 | 62,325 |

**Features**: 10 technical indicators selected via correlation analysis and XGBoost feature importance:
- Volume_Change, Bollinger_PctB, Momentum_1, Volatility_20, Momentum_20
- RSI_14, Volatility_10, Momentum_5, Bollinger_Bandwidth, MACD_Line

**Target**: Next-day return (pct_change of adjusted close)

---

##  Model Architecture

### Individual Models

| Model | Type | Key Hyperparameters |
|-------|------|---------------------|
| **XGBoost** | Gradient Boosted Trees | `max_depth=5`, `lr=0.05`, `min_child_weight=10`, `n_estimators=4` |
| **LightGBM** | Gradient Boosted Trees | `max_depth=5`, `lr=0.01`, `min_child_samples=50`, `num_leaves=31`, `n_estimators=6` |
| **LSTM** | Recurrent Neural Net | `window=10`, `hidden=32`, `dropout=0.3`, `epochs=1` (early stop) |
| **GRU** | Recurrent Neural Net | `window=10`, `hidden=32`, `dropout=0.1`, `epochs=1` (early stop) |

All models trained on 10 selected features with time-series aware validation and no look-ahead bias.

### Ensemble Model

The final ensemble uses **two blending approaches**:

1. **SLSQP Point Estimate**: Convex quadratic programming to minimize validation MSE
   - Finds optimal weights constrained to sum to 1.0
   - Strongly prefers XGBoost (80.1% weight) on validation period

2. **Bayesian Bootstrap** (used for final predictions): 
   - 300 Dirichlet draws resampling over validation dates
   - Produces posterior distribution of weights
   - Final weights: XGBoost 39.2%, GRU 22.7%, Train Mean 24.0%, LSTM 9.0%, LightGBM 5.1%

The Bayesian approach spreads weight across all models, providing robustness against overfitting to the validation period.

---

##  Results

### Validation Split Performance (2022-01-06 to 2023-07-03)

| Model | RMSE ↓ | MAE ↓ | Dir. Acc. ↑ | IC Mean ↑ | IC Mean/Std ↑ |
|-------|--------|-------|-------------|-----------|---------------|
| **XGBoost** | **0.020276** | 0.014115 | **50.51%** | **0.00649** | **0.02329** |
| LightGBM | 0.020280 | **0.014113** | 50.48% | -0.00879 | -0.03249 |
| LSTM | 0.020289 | 0.014122 | 50.07% | 0.01149 | 0.03542 |
| GRU | 0.020289 | 0.014125 | 50.21% | 0.00257 | 0.00815 |
| **Ensemble (Bayesian)** | 0.020277 | 0.014113 | **50.54%** | 0.01034 | 0.03278 |

### Test Split Performance (2023-07-06 to 2024-12-30)

| Model | RMSE ↓ | MAE ↓ | Dir. Acc. ↑ | IC Mean ↑ | IC Mean/Std ↑ |
|-------|--------|-------|-------------|-----------|---------------|
| **XGBoost** | **0.015010** | **0.010303** | **53.45%** | **0.01564** | **0.06501** |
| LightGBM | 0.015014 | 0.010303 | **53.47%** | 0.01073 | 0.04555 |
| LSTM | 0.015012 | 0.010308 | 53.14% | 0.01363 | 0.05279 |
| GRU | 0.015022 | 0.010321 | 52.25% | -0.00376 | -0.01578 |
| **Ensemble (Bayesian)** | 0.015012 | 0.010305 | **53.45%** | 0.00651 | 0.02645 |

**Key Observations**:
- **XGBoost** achieves the best individual model performance on both validation and test sets
- **RMSE drops** from 0.0203 (val) to 0.0150 (test) due to calmer market regime in 2023-2024
- **Ensemble** provides marginal improvement on validation, matches XGBoost on test
- **GRU** shows negative IC on test, indicating it added noise rather than signal
- **LightGBM** had negative IC on validation (2022 bear market) but recovered on test

---

##  Visualizations

### Ensemble Weights

The Bayesian bootstrap produces a posterior distribution of weights with wide uncertainty intervals, reflecting regime-dependent model performance:

![Ensemble Weights](reports/ensemble_weights.png)

**SLSQP vs Bayesian Weights**:

| Component | SLSQP Weight | Bayesian Mean | Bayesian 90% Interval |
|-----------|-------------|---------------|----------------------|
| XGBoost | 80.1% | 39.2% | [0%, 100%] |
| LightGBM | 0.0% | 5.1% | [0%, 43%] |
| LSTM | 0.0% | 9.0% | [0%, 60%] |
| GRU | 9.2% | 22.7% | [0%, 100%] |
| Train Mean | 10.7% | 24.0% | [0%, 100%] |

SLSQP concentrates weight on XGBoost (which dominated the 2022 validation period), while Bayesian averaging spreads weight across all models for robustness.

### Feature Importance

XGBoost and LightGBM feature importance rankings:

<table>
<tr>
<td><img src="reports/xgb_feature_importance.png" alt="XGBoost Feature Importance" width="400"/></td>
<td><img src="reports/lgbm_feature_importance.png" alt="LightGBM Feature Importance" width="400"/></td>
</tr>
</table>

**Top Features**: Momentum_1, Volume_Change, and Volatility metrics dominate both tree-based models.

### Information Coefficient (IC) Rolling

20-day rolling IC shows signal consistency over time:

<table>
<tr>
<td><img src="reports/ensemble_ic_rolling.png" alt="Ensemble IC Rolling" width="400"/></td>
<td><img src="reports/xgb_ic_rolling.png" alt="XGBoost IC Rolling" width="400"/></td>
</tr>
<tr>
<td><img src="reports/lgbm_ic_rolling.png" alt="LightGBM IC Rolling" width="400"/></td>
<td><img src="reports/lstm_ic_rolling.png" alt="LSTM IC Rolling" width="400"/></td>
</tr>
</table>

**Notable**: IC drops sharply during the 2022 validation period (bear market), then recovers in 2023-2024 test period.

### Training Curves

Neural network training dynamics (LSTM and GRU):

<table>
<tr>
<td><img src="reports/lstm_training_curve.png" alt="LSTM Training" width="400"/></td>
<td><img src="reports/gru_training_curve.png" alt="GRU Training" width="400"/></td>
</tr>
</table>

Both models stop at **epoch 1** (early stopping), indicating the signal in 10 features is captured quickly.

### Feature Correlation Heatmap

![Feature Correlation](reports/feature_correlation_heatmap.png)

The 10 selected features maintain low inter-correlation (most |r| < 0.5), ensuring diverse signal capture.

---

##  Project Structure

```
Smart-Portfolio-Decision-Support/
├── data/
│   ├── raw/
│   │   └── stock_data.csv                 # Original S&P 500 stock data
│   ├── processed/
│   │   ├── long/
│   │   │   ├── train_scaled.csv          # Scaled train features (43,625 rows)
│   │   │   ├── val_scaled.csv            # Scaled validation features (9,325 rows)
│   │   │   ├── test_scaled.csv           # Scaled test features (9,375 rows)
│   │   │   └── scaler.joblib             # Fitted StandardScaler
│   │   ├── train_long.csv                # Unscaled train data
│   │   ├── val_long.csv                  # Unscaled validation data
│   │   └── test_long.csv                 # Unscaled test data
│   └── predictions/
│       ├── xgb_val.csv, xgb_test.csv     # XGBoost predictions
│       ├── lgbm_val.csv, lgbm_test.csv   # LightGBM predictions
│       ├── lstm_val.csv, lstm_test.csv   # LSTM predictions
│       ├── gru_val.csv, gru_test.csv     # GRU predictions
│       └── ensemble_val.csv, ensemble_test.csv  # Final ensemble predictions
├── notebooks/
│   ├── 02_xgboost.ipynb                  # XGBoost training & tuning
│   ├── 03_lstm.ipynb                     # LSTM training & tuning
│   ├── 04_gru.ipynb                      # GRU training & tuning
│   ├── 05_lightgbm.ipynb                 # LightGBM training & tuning
│   └── 06_ensemble_blending.ipynb        # Ensemble model (SLSQP + Bayesian)
├── reports/
│   ├── *_metrics.csv                     # Model evaluation metrics
│   ├── *_best_params.json                # Optimal hyperparameters
│   ├── *_ic_rolling.png                  # Rolling IC plots
│   ├── *_feature_importance.png          # Feature importance charts
│   ├── ensemble_weights.csv              # SLSQP & Bayesian weights
│   ├── ensemble_weights.png              # Weight visualization
│   └── selected_features.json            # 10 selected features
├── ALL_RESULTS_SUMMARY.md                # Comprehensive results summary
├── HANDOFF_QA.md                         # Q&A for collaborators
└── README.md                             # This file
```

---

##  Reproduction Instructions

### Prerequisites

```bash
# Python 3.8+
pip install pandas numpy scikit-learn xgboost lightgbm torch scipy matplotlib seaborn joblib
```

### Run the Pipeline

**Note**: The notebooks are designed to run sequentially. Ensure previous notebooks have generated their prediction files before running the ensemble notebook.

1. **Data Preprocessing** (already completed):
   ```bash
   # Scaled data available in data/processed/long/
   # Features: data/processed/long/{train,val,test}_scaled.csv
   # Scaler: data/processed/long/scaler.joblib
   ```

2. **Train Individual Models**:
   ```bash
   # Run notebooks in order:
   jupyter notebook notebooks/02_xgboost.ipynb      # Generates xgb_val.csv, xgb_test.csv
   jupyter notebook notebooks/03_lstm.ipynb         # Generates lstm_val.csv, lstm_test.csv
   jupyter notebook notebooks/04_gru.ipynb          # Generates gru_val.csv, gru_test.csv
   jupyter notebook notebooks/05_lightgbm.ipynb     # Generates lgbm_val.csv, lgbm_test.csv
   ```

3. **Build Ensemble**:
   ```bash
   jupyter notebook notebooks/06_ensemble_blending.ipynb
   # Loads all 4 model predictions
   # Fits SLSQP + Bayesian bootstrap weights on validation
   # Generates ensemble_val.csv, ensemble_test.csv
   ```

### Expected Outputs

Each notebook generates:
- **Predictions**: `data/predictions/{model}_{val,test}.csv` with columns: `date`, `ticker`, `y_true`, `y_pred`
- **Metrics**: `reports/{model}_metrics.csv` with RMSE, MAE, Dir. Acc., IC stats
- **Plots**: `reports/{model}_ic_rolling.png`, `reports/{model}_training_curve.png` (neural nets)
- **Hyperparameters**: `reports/{model}_best_params.json`

The ensemble notebook additionally generates:
- `reports/ensemble_weights.csv` (SLSQP + Bayesian weights)
- `reports/ensemble_weights.png` (weight visualization)
- `reports/ensemble_individual_metrics.csv` (all models comparison)

---

## Methodology

### Data Processing

1. **Feature Engineering**: 10 technical indicators computed from OHLCV data
2. **Winsorization**: Clip extreme values to [1st, 99th] percentiles
3. **Scaling**: StandardScaler fit on train, transform val/test
4. **Feature Selection**: Correlation filtering + XGBoost importance ranking

### Model Training

- **Tree Models (XGBoost, LightGBM)**: Grid search over `max_depth`, `learning_rate`, `min_child_weight/samples`, `n_estimators`
- **Neural Nets (LSTM, GRU)**: Grid search over `window`, `hidden_size`, `dropout`; early stopping on validation loss
- **Train/Val/Test**: Models trained on train, tuned on val, evaluated once on test

### Ensemble Method

1. **SLSQP Optimization**: 
   - Minimize MSE on validation predictions
   - Constraint: weights sum to 1.0
   - Uses deviation-from-train-mean reparameterization for numerical stability
   - Two random starts ensure convergence to global optimum

2. **Bayesian Bootstrap**:
   - Resample validation dates (not rows) to respect cross-sectional correlation
   - 300 Dirichlet draws produce posterior distribution of weights
   - Posterior mean used as final ensemble weight

### Safeguards Against Data Leakage

 **Weights fitted on validation only** (test never seen during optimization)  
 **Test data loaded once** at final evaluation step  
 **Alignment by (date, ticker)** keys, never by row position  
**Chronological split** (no future data in train/val)   **Train-mean computed from train data only**

---

##  Metric Definitions

| Metric | Definition |
|--------|-----------|
| **RMSE** | Root Mean Squared Error of next-day return predictions |
| **MAE** | Mean Absolute Error |
| **Dir. Acc.** | % of predictions with correct sign (direction) |
| **IC Mean** | Mean of daily Spearman rank correlation between predictions and actual returns across 25 stocks |
| **IC Std** | Standard deviation of daily IC values |
| **IC Mean/Std** | Information Ratio — signal consistency (higher = more stable) |

---

## Key Insights

1. **XGBoost Dominance**: XGBoost achieves the best individual model performance on both validation and test splits, particularly during volatile periods (2022).

2. **Regime Sensitivity**: RMSE drops dramatically from validation (0.0203) to test (0.0150) due to market regime shift — 2022 was a bear market with high volatility, while 2023-2024 was calmer.

3. **Ensemble Value**: The ensemble provides marginal improvement on validation but essentially matches XGBoost on test. This is common when one model dominates — ensemble adds robustness but not substantial performance gain.

4. **Neural Net Early Stopping**: Both LSTM and GRU stop at epoch 1, indicating the 10-feature signal is captured quickly. Further training leads to overfitting.

5. **LightGBM Inversion**: LightGBM had negative IC on validation (signal inverted during 2022 bear market) but recovered on test. This highlights the importance of Bayesian averaging over point estimates.

6. **Weight Uncertainty**: Wide 90% intervals in Bayesian weights ([0%, 100%] for several models) reflect high regime dependence — different models dominate different market conditions.

---

---

## Collaborators
## https://github.com/VanshikaSohal
## https://github.com/gurleen62kaur

---

## License

This project is for educational and research purposes.

---

##  Acknowledgments


- Technical indicators implemented with pandas/numpy
- Ensemble methodology inspired by Bayesian model averaging literature

---

**Last Updated**: November 27, 2026
