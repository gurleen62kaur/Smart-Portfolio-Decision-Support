# Smart Portfolio Decision Support System

<div align="center">

**Machine Learning-Driven Stock Return Prediction and Portfolio Optimization**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](LICENSE)

*An end-to-end quantitative trading system combining ensemble machine learning models with particle swarm optimization for portfolio allocation*

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [End-to-End Workflow](#end-to-end-workflow)
- [Dataset Collection](#dataset-collection)
- [Data Preprocessing](#data-preprocessing)
  - [Dataset Splitting](#dataset-splitting)
  - [Feature Engineering](#feature-engineering)
  - [Feature Selection](#feature-selection)
  - [Winsorization and Scaling](#winsorization-and-scaling)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Machine Learning Models](#machine-learning-models)
  - [XGBoost](#1-xgboost-gradient-boosting)
  - [LightGBM](#2-lightgbm-gradient-boosting)
  - [LSTM](#3-lstm-recurrent-neural-network)
  - [GRU](#4-gru-recurrent-neural-network)
- [Ensemble Model](#ensemble-model)
  - [SLSQP Optimization](#slsqp-point-estimate)
  - [Bayesian Bootstrap](#bayesian-bootstrap-uncertainty-quantification)
- [Portfolio Optimization](#portfolio-optimization)
  - [Optimization Methods](#optimization-methods)
  - [PSO Configuration](#pso-particle-swarm-optimization)
  - [SLSQP Portfolio Optimization](#slsqp-portfolio-optimization)
- [Backtesting](#backtesting)
- [Strategy Comparison](#strategy-comparison)
- [Statistical Significance Analysis](#statistical-significance-analysis)
- [Market Regime Analysis](#market-regime-analysis)
- [Key Results and Findings](#key-results-and-findings)
- [Limitations and Future Scope](#limitations-and-future-scope)
- [Project Structure](#project-structure)
- [Installation and Execution](#installation-and-execution)
- [Technologies Used](#technologies-used)
- [Contributors](#contributors)

---

## Project Overview

### Problem Statement

Traditional portfolio management relies heavily on historical returns and simple diversification strategies. This project develops an **intelligent portfolio decision support system** that:

1. **Predicts stock returns** using ensemble machine learning models trained on technical indicators
2. **Optimizes portfolio allocation** using advanced optimization techniques (PSO and SLSQP)
3. **Evaluates performance** through comprehensive backtesting with transaction costs and market regime analysis

### Key Objectives

- Build robust predictive models for next-day stock returns
- Combine multiple ML models using Bayesian ensemble techniques
- Implement portfolio optimization with realistic constraints
- Backtest strategies across different market conditions
- Provide statistical validation of results

### Project Highlights

| Aspect | Details |
|--------|---------|
| **Data** | 25 S&P 500 stocks (2015-2024), ~10 years of OHLCV data |
| **Features** | 10 technical indicators selected from 14 engineered features |
| **Models** | 4 ML models (XGBoost, LightGBM, LSTM, GRU) + train-mean baseline |
| **Ensemble** | Bayesian bootstrap with 300 draws for weight uncertainty quantification |
| **Portfolio** | PSO (150 particles, 400 iterations) with transaction costs |
| **Evaluation** | 70/15/15 chronological split, IC analysis, regime-based testing |

---

## End-to-End Workflow

```mermaid
flowchart TD
    A[Raw Stock Data<br/>25 S&P 500 Stocks<br/>2015-2024] --> B[Data Preprocessing]
    B --> B1[Feature Engineering<br/>14 Technical Indicators]
    B1 --> B2[Feature Selection<br/>Correlation Filter + XGBoost Importance]
    B2 --> B3[Winsorization & Scaling<br/>StandardScaler on Train Only]
    
    B3 --> C[Dataset Split<br/>70% Train / 15% Val / 15% Test]
    
    C --> D1[XGBoost<br/>4 trees]
    C --> D2[LightGBM<br/>6 trees]
    C --> D3[LSTM<br/>1 epoch]
    C --> D4[GRU<br/>1 epoch]
    
    D1 --> E[Ensemble Blending<br/>SLSQP + Bayesian Bootstrap]
    D2 --> E
    D3 --> E
    D4 --> E
    
    E --> F[Portfolio Optimization<br/>PSO: 150 particles, 400 iterations<br/>SLSQP: Exact solver]
    
    F --> G[Backtesting<br/>Every 5 trading days<br/>75 rebalances<br/>Transaction costs: 10 bps]
    
    G --> H[Strategy Comparison<br/>6 strategies including benchmarks]
    
    H --> I[Performance Analysis]
    I --> I1[Statistical Significance<br/>Block Bootstrap]
    I --> I2[Market Regime Analysis<br/>Volatility & Trend Regimes]
    
    I1 --> J[Final Results & Insights]
    I2 --> J
    
    style A fill:#e1f5ff
    style E fill:#ffe1f5
    style F fill:#fff4e1
    style J fill:#e1ffe1
```

---

## Dataset Collection

### Stock Universe

The dataset comprises **25 large-cap U.S. stocks** from various sectors plus the **SPY** (S&P 500 ETF) as a benchmark.

**Stock Selection:**
- **Technology** (6): AAPL, MSFT, NVDA, GOOGL, META, AMZN
- **Consumer** (4): HD, KO, WMT, PG
- **Financials** (3): BAC, JPM, V
- **Healthcare** (4): JNJ, MRK, PFE, UNH
- **Industrials** (2): CAT, HON
- **Energy** (2): CVX, XOM
- **Materials** (1): LIN
- **Utilities** (2): NEE, VZ
- **Real Estate** (1): AMT
- **Benchmark**: SPY

### Data Source and Collection

**Source**: Yahoo Finance via `yfinance` Python library

**Time Period**: February 2, 2015 -> December 30, 2024 (~10 years)

**Data Type**: OHLCV (Open, High, Low, Close, Volume) + Adjusted Close

**Raw Data Dimensions**:
- **Rows**: 2,517 (trading days)
- **Columns**: 130 (26 stocks x 5 price types)
- **File**: `data/raw/stock_data.csv`

**Data Quality**:
- All stocks have complete aligned data for the shared date range
- No missing values after alignment
- Adjusted close used for return calculations to account for splits/dividends

---

## Data Preprocessing

### Dataset Splitting

The data is split **chronologically** (time-series aware) to prevent lookahead bias:

| Split | Date Range | Trading Days | Rows (25 stocks) | Purpose |
|-------|-----------|-------------|------------------|---------|
| **Train** | 2015-02-02 -> 2022-01-04 | 1,745 | 43,625 | Model training |
| **Validation** | 2022-01-06 -> 2023-07-03 | 373 | 9,325 | Hyperparameter tuning & ensemble weights |
| **Test** | 2023-07-06 -> 2024-12-30 | 375 | 9,375 | Final evaluation (never seen) |
| **Total** | 2015-02-02 -> 2024-12-30 | 2,493 | 62,325 | - |

**Split Ratio**: 70% / 15% / 15%

**Key Design Principles**:
- [x] **Chronological**: No future data in training
- [x] **Date-aligned**: All stocks share the same dates (no missing values)
- [x] **Purged boundaries**: Last date of train (2022-01-05) and val (2023-07-05) removed to avoid overlap
- [x] **SPY excluded**: SPY is used only as a benchmark, not included in modeling (25 stocks only)

**Target Variable**: Next-day return
```python
target = close.pct_change(fill_method=None).shift(-1)
```
- Predicts return from close of day `t` to close of day `t+1`
- 1-day prediction horizon (not 5-day)

---

### Feature Engineering

**Initial Features**: 14 technical indicators computed from OHLCV data

**Feature Categories**:

1. **Momentum Indicators** (4):
   - `Momentum_1`: 1-day price momentum
   - `Momentum_5`: 5-day price momentum  
   - `Momentum_10`: 10-day price momentum
   - `Momentum_20`: 20-day price momentum

2. **RSI** (1):
   - `RSI_14`: 14-day Relative Strength Index

3. **MACD Indicators** (3):
   - `MACD_Line`: MACD line (EMA12 - EMA26, normalized)
   - `MACD_Signal`: MACD signal line (9-period EMA of MACD line, normalized)
   - `MACD_Histogram`: Difference between MACD line and signal (normalized)

4. **Bollinger Bands** (2):
   - `Bollinger_PctB`: Position within Bollinger Bands
   - `Bollinger_Bandwidth`: Width of Bollinger Bands

5. **Volatility Indicators** (2):
   - `Volatility_10`: 10-day rolling standard deviation of returns
   - `Volatility_20`: 20-day rolling standard deviation of returns

6. **Volume Indicators** (2):
   - `Volume_Change`: Daily volume change ratio
   - `Volume_Ratio_20`: Volume relative to 20-day rolling mean

**Computation**: All features computed per stock using `pandas` and `ta` libraries.

---

### Feature Selection

**Objective**: Reduce 14 features to 10 by removing redundant/collinear features

**Two-Stage Process**:

#### Stage 1: Correlation Filtering (|r| ≥ 0.9)

**Method**: For each pair of features with absolute correlation ≥ 0.9, keep the one with higher absolute correlation to the target.

**Threshold**: 0.9 absolute Pearson correlation

**Result**: **1 feature dropped** due to multicollinearity
- **Dropped**: `MACD_Signal` (|r| = 0.949 with MACD_Line)
- **Kept**: `MACD_Line` (higher target correlation)

![Feature Correlation Heatmap](reports/feature_correlation_heatmap.png)

**Key Observation**: Most selected features maintain |r| < 0.5, ensuring diverse signal capture.

#### Stage 2: XGBoost Importance Ranking

**Method**: Train XGBoost on remaining 13 features, rank by `gain` importance, select top 10

**XGBoost Configuration** (for feature selection):
```json
{
  "n_estimators": 1000,
  "learning_rate": 0.03,
  "max_depth": 4,
  "min_child_weight": 5,
  "importance_type": "gain"
}
```

**Result**: **3 features dropped** from bottom of ranking
- **Dropped**: `Momentum_10`, `MACD_Histogram`, `Volume_Ratio_20`

![XGBoost Feature Importance](reports/feature_importance.png)

**Final 10 Selected Features** (in importance order):

| Rank | Feature | Type | Gain Importance | Description |
|------|---------|------|----------------|-------------|
| 1 | `Volume_Change` | Volume | 0.1006 | Daily volume change ratio |
| 2 | `Bollinger_PctB` | Bollinger | 0.0947 | Position within Bollinger Bands |
| 3 | `Momentum_1` | Momentum | 0.0933 | 1-day momentum |
| 4 | `Volatility_20` | Volatility | 0.0805 | 20-day rolling volatility |
| 5 | `Momentum_20` | Momentum | 0.0777 | 20-day momentum |
| 6 | `RSI_14` | RSI | 0.0745 | 14-day Relative Strength Index |
| 7 | `Volatility_10` | Volatility | 0.0742 | 10-day rolling volatility |
| 8 | `Momentum_5` | Momentum | 0.0730 | 5-day momentum |
| 9 | `Bollinger_Bandwidth` | Bollinger | 0.0708 | Bollinger Band width |
| 10 | `MACD_Line` | MACD | 0.0680 | MACD indicator |

**Feature Breakdown**:
- **Momentum**: 3 features (30%)
- **Volatility**: 2 features (20%)
- **Bollinger Bands**: 2 features (20%)
- **Volume**: 1 feature (10%)
- **RSI**: 1 feature (10%)
- **MACD**: 1 feature (10%)

---

### Winsorization and Scaling

#### Winsorization

**Purpose**: Clip extreme outliers to reduce noise

**Method**: Winsorize at 1st and 99th percentiles **using training data only**

**Process**:
```python
# Fit on train
lower = train_features.quantile(0.01)
upper = train_features.quantile(0.99)

# Apply to train, val, test
train_clipped = train_features.clip(lower, upper, axis=1)
val_clipped = val_features.clip(lower, upper, axis=1)
test_clipped = test_features.clip(lower, upper, axis=1)
```

#### Scaling

**Method**: `StandardScaler` (zero mean, unit variance)

**Critical Rule**: **Fit scaler on training data only**, then transform val/test

**Process**:
```python
from sklearn.preprocessing import StandardScaler

# Fit on train only
scaler = StandardScaler()
scaler.fit(train_features)

# Transform all splits
train_scaled = scaler.transform(train_features)
val_scaled = scaler.transform(val_features)
test_scaled = scaler.transform(test_features)

# Save scaler
joblib.dump(scaler, 'data/processed/long/scaler.joblib')
```

**Output Files**:
- `data/processed/long/train_scaled.csv` (43,625 rows)
- `data/processed/long/val_scaled.csv` (9,325 rows)
- `data/processed/long/test_scaled.csv` (9,375 rows)
- `data/processed/long/scaler.joblib` (fitted scaler)

**Why This Matters**: Prevents data leakage—validation and test sets never influence scaling parameters.

---

## Exploratory Data Analysis

### Per-Stock Statistics

Performance of individual stocks over the test period (buy-and-hold):

![Per-Stock Statistics](reports/portfolio/figures/per_stock_stats.png)

**Key Observations**:
- **NVDA** shows highest annualized return (~80%) but also high volatility
- **Tech stocks** generally outperform other sectors during 2023-2024 bull run
- **Healthcare** and **Consumer Staples** provide defensive characteristics with lower volatility
- **Maximum drawdowns** range from -15% (defensive stocks) to -40% (high-beta tech)

### Stock Correlation Structure

Cross-sectional correlation of daily returns (test period):

![Stock Correlation Heatmap](reports/portfolio/figures/correlation_heatmap.png)

**Key Findings**:
- **Within-sector correlation**: High (0.6-0.8) for stocks in same sector (e.g., AAPL-MSFT, JPM-BAC)
- **Across-sector correlation**: Moderate (0.3-0.5), providing diversification benefits
- **Average correlation**: 0.45 (overall market integration)

**Implication**: Diversification across sectors reduces portfolio variance significantly.

---

## Machine Learning Models

All four models predict **next-day returns** (1-day horizon) using the same 10 features.

### 1. XGBoost (Gradient Boosting)

**What it does**: Builds decision trees sequentially, each correcting errors of previous trees.

**Input**: 10 technical features (scaled)  
**Output**: Predicted next-day return for each stock

**Hyperparameters** (tuned on validation):

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `max_depth` | 5 | Tree depth (controls complexity) |
| `learning_rate` | 0.05 | Step size shrinkage |
| `min_child_weight` | 10 | Minimum samples per leaf (regularization) |
| `subsample` | 0.8 | Fraction of samples per tree |
| `colsample_bytree` | 0.8 | Fraction of features per tree |
| `n_estimators` | **4** | Number of trees (early stopped) |
| `objective` | `reg:squarederror` | Regression loss |

**Training**: Early stopping at 4 trees (validation loss increased)

**Validation Results**:
- RMSE: 0.020276
- IC Mean: 0.00649
- Directional Accuracy: 50.51%

**Test Results**:
- RMSE: 0.015010 (best individual model)
- IC Mean: 0.01564 (best individual model)
- Directional Accuracy: 53.45% (vs. 53.47% for train-mean baseline)

**Note**: The 53% directional accuracy largely reflects the test period's upward bias (stocks rose 53.47% of days). XGBoost captures slightly more signal through its IC (1.56%) but doesn't meaningfully outperform a constant prediction on direction alone.

#### XGBoost Feature Importance

![XGBoost Feature Importance](reports/xgb_feature_importance.png)

**Top 3 Features by Gain**:
1. **Volume_Change** (10.1%): Trading volume signals dominate
2. **Bollinger_PctB** (9.5%): Position within Bollinger Bands
3. **Momentum_1** (9.3%): 1-day momentum

#### XGBoost Information Coefficient (Rolling)

![XGBoost IC Rolling](reports/xgb_ic_rolling.png)

**Key Observations**:
- IC **drops sharply** during 2022 bear market (validation period)
- IC **recovers** in 2023-2024 test period (bull market)
- 20-day rolling average shows signal is regime-dependent

**Takeaway**: XGBoost performs better in trending markets but struggles during high volatility/uncertainty (2022 bear market).

---

### 2. LightGBM (Gradient Boosting)

**What it does**: Similar to XGBoost but uses histogram-based splitting for faster training.

**Input**: 10 technical features (scaled)  
**Output**: Predicted next-day return

**Hyperparameters**:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `max_depth` | 5 | Tree depth |
| `learning_rate` | 0.01 | Step size (lower than XGBoost) |
| `min_child_samples` | 50 | Minimum samples per leaf |
| `num_leaves` | 31 | Max leaves per tree |
| `n_estimators` | **6** | Number of trees (early stopped) |
| `objective` | `regression` | MSE loss |

**Training**: Early stopping at 6 trees

**Validation Results**:
- RMSE: 0.020280
- IC Mean: **-0.00879** (negative—signal inverted!)
- Directional Accuracy: 50.48%

**Test Results**:
- RMSE: 0.015014
- IC Mean: 0.01073 (recovered)
- Directional Accuracy: 53.47%

#### LightGBM Feature Importance

![LightGBM Feature Importance](reports/lgbm_feature_importance.png)

**Key Observation**: LightGBM assigns different feature weights than XGBoost, emphasizing volume and momentum differently. However, the model's negative validation IC (-0.88%) suggests it overfit to 2015-2021 patterns that inverted during 2022's regime shift.

#### LightGBM Information Coefficient (Rolling)

![LightGBM IC Rolling](reports/lgbm_ic_rolling.png)

**Critical Observation**: LightGBM had **negative IC throughout 2022** (validation period), meaning its predictions were inversely correlated with actual returns. This is why the ensemble gives it only 5% weight.

**Explanation**: LightGBM's histogram binning may have overfit to 2015-2021 patterns that inverted during 2022's bear market.

---

### 3. LSTM (Recurrent Neural Network)

**What it does**: Processes sequences of past features using memory cells to capture temporal dependencies.

**Input**: 10-day sliding window of 10 features (shape: 10 timesteps x 10 features)  
**Output**: Predicted next-day return

**Architecture**:
```
Input (10, 10) 
  -> LSTM(hidden_size=32, dropout=0.3) 
  -> Dense(1) 
  -> Output (next-day return)
```

**Hyperparameters**:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `window` | 10 | Lookback period (days) |
| `hidden_size` | 32 | LSTM cell dimension |
| `dropout` | 0.3 | Regularization |
| `learning_rate` | 0.001 | Adam optimizer |
| `batch_size` | 64 | Training batch size |
| `epochs` | **1** | Early stopped at epoch 1 |

**Training**: Early stopping triggered at epoch 1 (validation loss increased on epoch 2).

**Why Only 1 Epoch?**: The 10-feature signal is captured quickly. Further training leads to overfitting.

**Validation Results**:
- RMSE: 0.020289
- IC Mean: 0.01149
- Directional Accuracy: 50.07%

**Test Results**:
- RMSE: 0.015012
- IC Mean: 0.01363
- Directional Accuracy: 53.14%

#### LSTM Training Curve

![LSTM Training Curve](reports/lstm_training_curve.png)

**Observation**: 
- Training loss decreases steadily
- Validation loss **increases after epoch 1**
- Early stopping correctly prevents overfitting

#### LSTM Information Coefficient (Rolling)

![LSTM IC Rolling](reports/lstm_ic_rolling.png)

**Key Finding**: LSTM maintains more **stable IC** compared to tree models during volatile periods (2022), suggesting its temporal modeling provides robustness.

---

### 4. GRU (Recurrent Neural Network)

**What it does**: Simplified LSTM with fewer parameters—faster but slightly less expressive.

**Input**: 10-day sliding window of 10 features  
**Output**: Predicted next-day return

**Architecture**:
```
Input (10, 10) 
  -> GRU(hidden_size=32, dropout=0.1) 
  -> Dense(1) 
  -> Output (next-day return)
```

**Hyperparameters**:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `window` | 10 | Lookback period |
| `hidden_size` | 32 | GRU cell dimension |
| `dropout` | 0.1 | Lower dropout than LSTM |
| `learning_rate` | 0.001 | Adam optimizer |
| `batch_size` | 64 | Training batch size |
| `epochs` | **1** | Early stopped at epoch 1 |

**Validation Results**:
- RMSE: 0.020289
- IC Mean: 0.00257 (weakest on validation)
- Directional Accuracy: 50.21%

**Test Results**:
- RMSE: 0.015022
- IC Mean: **-0.00376** (negative—adds noise on test!)
- Directional Accuracy: 52.25%

#### GRU Training Curve

![GRU Training Curve](reports/gru_training_curve.png)

**Observation**: Similar to LSTM—validation loss increases after epoch 1, triggering early stop.

#### GRU Information Coefficient (Rolling)

![GRU IC Rolling](reports/gru_ic_rolling.png)

**Problem**: GRU shows **negative IC on test** (blue line below zero in 2023-2024). This indicates the model added noise rather than signal.

**Explanation**: GRU's simpler architecture may not capture temporal dependencies as well as LSTM for this task.

---

## Ensemble Model

**Purpose**: Combine predictions from 4 ML models + train-mean baseline to improve robustness.

**Components**:
1. XGBoost predictions
2. LightGBM predictions
3. LSTM predictions
4. GRU predictions
5. Train-mean constant (historical average return)

**Key Insight**: Including train-mean allows the ensemble to shrink toward the baseline when models have no signal.

### SLSQP Point Estimate

**Method**: Sequential Least Squares Quadratic Programming

**Objective**: Minimize validation Mean Squared Error (MSE)

**Optimization Problem**:
```
Minimize: MSE(ensemble_prediction, actual_returns)
Subject to:
  - sum(weights) = 1
  - 0 ≤ weight_i ≤ 1 for all i
```

**Implementation**: Uses `scipy.optimize.minimize` with SLSQP method

**Result** (Validation MSE = 0.000411):

| Component | Weight |
|-----------|--------|
| **XGBoost** | **80.1%** |
| LightGBM | 0.0% |
| LSTM | 0.0% |
| GRU | 9.2% |
| Train Mean | 10.7% |

**Interpretation**: SLSQP concentrates weight on XGBoost (which dominated validation period) and uses train-mean as regularization.

---

### Bayesian Bootstrap (Uncertainty Quantification)

**Problem with SLSQP**: Single point estimate—doesn't account for uncertainty or regime changes.

**Solution**: Bayesian Bootstrap resamples validation dates to estimate weight distribution.

**Method**:
1. Draw 300 Dirichlet random vectors to weight validation dates
2. For each draw, solve SLSQP optimization on weighted MSE
3. Collect 300 weight vectors
4. Compute posterior mean and credible intervals

**Key Design**: Resample **dates** (not rows) to respect cross-sectional correlation across stocks.

**Results** (B = 300 draws, 3 failed):

| Component | Bayesian Mean | 90% Credible Interval |
|-----------|---------------|----------------------|
| XGBoost | **38.55%** | [0%, 100%] |
| LightGBM | 5.13% | [0%, 43.7%] |
| LSTM | 9.13% | [0%, 59.6%] |
| GRU | 22.97% | [0%, 100%] |
| Train Mean | 24.22% | [0%, 100%] |

![Ensemble Weights](reports/ensemble_weights.png)

**Key Observations**:

1. **Bayesian weights are more diversified** (39% vs 80% for XGBoost)
2. **Wide credible intervals** [0%, 100%] indicate high regime uncertainty
3. **Different models dominate different market conditions**
4. **Final predictions use Bayesian mean** for robustness

**Why Such Different Weights?**
- **SLSQP**: Optimizes on full validation period (2022 bear market) -> XGBoost (80.1%) dominated
- **Bayesian**: Averages over resampled dates -> captures regime uncertainty -> spreads weight (38.55% XGBoost, 24.22% train-mean, 22.97% GRU)

**Mathematical Insight**: Wide credible intervals [0%, 100%] justify ensemble approach—no single model consistently dominates across all market regimes.

---

## Portfolio Optimization

**Objective**: Convert predicted returns into portfolio weights (25-stock allocation).

**Input**: 
- Predicted returns (μ) from ensemble model
- Covariance matrix (Σ) from 60-day rolling window
- Previous weights (for turnover penalty)

**Output**: Portfolio weights (w) for 25 stocks

**Constraints**:
- Sum of weights = 1 (fully invested)
- 0 ≤ w_i ≤ 0.20 (long-only, max 20% per stock)

### Optimization Methods

Two optimization algorithms tested: **PSO** (global search) and **SLSQP** (local gradient-based).

---

### PSO (Particle Swarm Optimization)

**What it does**: 150 particles explore the feasible space, converging to maximize portfolio utility.

**Objective Function** (maximize):
```
U(w) = w'μ - λ·w'Σw - c·||w - w_prev||₁

Where:
  μ = 5 x daily_predicted_return  (5-day holding period)
  Σ = 5 x daily_covariance
  λ = 5.0  (risk aversion)
  c = 0.001  (turnover cost penalty)
```

**Why Maximize?**: Higher utility = better risk-adjusted return net of costs.

**Configuration**:

| Parameter | Normal Mode | Quick Mode |
|-----------|-------------|------------|
| `n_particles` | **150** | 60 |
| `max_iterations` | **400** | 100 |
| `random_seed` | 42, 7, 123 | Same |

**Total Evaluations**: 150 x 400 = **60,000 per rebalance**

**PSO Process**:
1. Initialize 150 particles randomly (each = portfolio weight vector)
2. Each particle "flies" through feasible space
3. Particles attract to personal best and global best positions
4. Project onto constraints after each move
5. Converge to optimal weights after 400 iterations

#### PSO Convergence Curves

![PSO Convergence](reports/portfolio/figures/pso_convergence.png)

**Three Representative Rebalancing Dates Shown**:
1. **First rebalance** (2023-07-06): Baseline performance
2. **Hardest rebalance**: Date with maximum PSO-SLSQP gap (worst PSO performance)
3. **Median rebalance**: Typical middle-of-the-road case

**Key Observations**:
- PSO converges in ~100-200 iterations for most rebalances
- Seed 42 occasionally stalls short of optimum (e.g., 0.05-0.35 bps gap on harder problems)
- Seeds 7 and 123 generally converge closer to SLSQP solution
- Mean gap across all seeds: **0.03 bps** (essentially equivalent)

**Note**: PSO actually runs **75 times** (once every 5 trading days). Only 3 representative dates shown for readability. All 75 rebalances validated in `pso_vs_slsqp.csv`.

#### PSO vs SLSQP Objective Gap

![PSO vs SLSQP Gap](reports/portfolio/figures/pso_vs_slsqp_gap.png)

**Analysis**:
- Mean gap: **0.0323 bps** (SLSQP slightly better on average)
- Max gap: **0.346 bps** (worst PSO performance on a difficult problem)
- **Most rebalances**: Gap < 0.05 bps (nearly identical)
- **2 of 75 rebalances**: PSO achieves slightly better objective than SLSQP (numerical precision)

**Conclusion**: PSO and SLSQP produce **nearly equivalent** portfolios, with SLSQP having a small average advantage (0.03 bps) but PSO occasionally finding marginally better solutions on some problems.

---

### SLSQP Portfolio Optimization

**What it does**: Gradient-based convex optimizer (exact solver for smooth problems).

**Same objective as PSO**:
```
Maximize: w'μ - 5.0·w'Σw - 0.001·||w - w_prev||₁
Subject to: sum(w)=1, 0≤w≤0.20
```

**Method**: 
- Uses gradients of objective function
- Handles turnover penalty via auxiliary variables
- Guaranteed to find local optimum (global for convex problems)

**Comparison to PSO**:

| Aspect | PSO | SLSQP |
|--------|-----|-------|
| **Type** | Global search | Local gradient |
| **Speed** | 2-3 seconds | 0.5 seconds |
| **Accuracy** | 99.9% of optimum | Exact |
| **Robustness** | Handles non-convex | Requires convexity |

**Result**: Both methods produce nearly identical portfolios (see gap analysis above).

**Why Use PSO?**: Demonstrates robustness—PSO doesn't rely on gradients, so it validates that SLSQP found the global optimum.

---

## Backtesting

**Purpose**: Evaluate strategies on unseen test data with realistic trading costs.

**Test Period**: 2023-07-06 to 2024-12-30 (375 trading days)

**Rebalancing Frequency**: Every **5 trading days** (approximately weekly)

**Total Rebalances**: **75**

### Backtesting Process

**Timeline for Each Day**:

```
Day t (index i):
1. If i % 5 == 0 (rebalancing day):
   a. Compute predictions using data up to close of day t
   b. Estimate covariance from past 60 days
   c. Run PSO/SLSQP optimization
   d. Calculate turnover vs. drifted weights
   e. Pay transaction cost: 10 bps x turnover
   f. Execute trades (new weights)
   
2. Earn return from close of day t to close of day t+1
   
3. Weights drift with stock returns until next rebalance
```

**Key Design**:
- [x] **No lookahead bias**: Only use data available up to day t
- [x] **Realistic costs**: 10 bps per unit turnover (institutional rate)
- [x] **Drift between rebalances**: Weights change with stock performance
- [x] **First purchase**: Initial allocation costs 10 bps x 1.0 = 10 bps

### Transaction Costs

**Formula**:
```
Cost = 0.0010 x Σ|w_new - w_old|
```

**Example**: If you change 20% of portfolio, cost = 10 bps x 0.20 = 2 bps

**Total Cost Paid** (PSO+Ensemble): **1.51%** over 1.5 years

#### Turnover Per Rebalance

![Turnover Per Rebalance](reports/portfolio/figures/turnover_per_rebalance.png)

**Observations**:
- **PSO+Ensemble**: High turnover (~20% per rebalance) due to changing predictions
- **1/N (Equal Weight)**: Very low turnover (~3%) after initial allocation
- **MinVar**: Moderate turnover (~10%) as covariance changes
- **Spikes**: Large rebalances during market regime shifts

**Trade-off**: Higher turnover -> capture more signal but pay more costs.

---

## Strategy Comparison

**6 Strategies Evaluated**:

1. **PSO+Ensemble**: Our ML strategy with PSO optimization
2. **SLSQP+Ensemble**: Same ML predictions, SLSQP optimization
3. **1/N (Equal Weight)**: 4% per stock (25 stocks), passive
4. **MinVar (Minimum Variance)**: Optimize for minimum risk only (no return forecast)
5. **ClassicalMV**: Mean-variance with historical returns (no ML)
6. **SPY**: Buy-and-hold S&P 500 benchmark

### Performance Metrics (Net of Costs)

| Strategy | Ann. Return | Ann. Vol | Sharpe | Max DD | Calmar | Turnover | Cost |
|----------|-------------|----------|--------|--------|--------|----------|------|
| **1/N** | **21.52%** | 9.65% | **2.068** | -8.18% | 2.632 | 1.76 | **0.26%** |
| **ClassicalMV** | **40.66%** | 17.78% | 2.008 | **-12.59%** | 3.230 | 4.51 | 0.67% |
| **SPY** | 22.89% | 12.26% | 1.744 | -9.97% | 2.295 | - | 0.10% |
| **SLSQP+Ensemble** | **18.09%** | 9.67% | **1.769** | -8.29% | 2.184 | 10.06 | 1.50% |
| **PSO+Ensemble** | 16.23% | 9.70% | 1.600 | -8.41% | 1.931 | **10.12** | **1.51%** |
| **MinVar** | 10.83% | 8.83% | 1.210 | **-6.53%** | 1.658 | 5.12 | 0.76% |

### Key Findings

#### 1. Simple Strategies Excel
- **1/N** wins on Sharpe (2.068) with ultra-low costs (0.26%)
- **ClassicalMV** achieves highest return (40.66%) but with high volatility (17.78%)

#### 2. ML Strategies Underperform Benchmarks
- **PSO+Ensemble**: Sharpe 1.600 (ranked 5th of 6)
- **SLSQP+Ensemble**: Sharpe 1.769 (better, ranked 3rd)
- Both **underperform 1/N and SPY**

#### 3. High Turnover Hurts
- ML strategies: **10x turnover** vs 1/N
- Costs eat **1.5%** annually vs 0.26% for 1/N

#### 4. SLSQP > PSO
- SLSQP achieves **1.8% higher return** than PSO
- Same predictions, better optimization
- Difference is **statistically significant** (see next section)

### Cumulative Returns and Drawdowns

![Cumulative Returns and Drawdowns](reports/portfolio/cumulative_and_drawdown.png)

**Top Panel (Cumulative Returns)**:
- **ClassicalMV** dominates with 66% cumulative return
- **1/N** and **SPY** track closely (~35% return)
- **ML strategies** lag behind simple benchmarks

**Bottom Panel (Drawdowns)**:
- **MinVar** has shallowest drawdown (-6.5%) but lowest return
- **ClassicalMV** suffers deepest drawdown (-12.6%)
- **ML strategies** maintain moderate drawdowns (~-8.5%)

**Insight**: ML strategies provide middle-ground risk/return but don't justify high costs.

---

## Statistical Significance Analysis

**Question**: Are performance differences statistically significant or just noise?

**Method**: Block bootstrap with moving blocks (preserves autocorrelation)

**Setup**:
- **10,000 bootstrap resamples**
- **Block sizes**: 10 days and 20 days
- **Metric**: Sharpe ratio difference
- **Null hypothesis**: Sharpe difference = 0

### Bootstrap Results (20-day blocks)

| Comparison | Sharpe Diff | 95% CI Low | 95% CI High | p-value | Significant? |
|------------|-------------|------------|-------------|---------|--------------|
| PSO vs **SLSQP** | **-0.169** | **-0.308** | **-0.043** | **0.0106** | **YES** |
| PSO vs 1/N | -0.469 | -1.226 | 0.297 | 0.2282 | No |
| PSO vs MinVar | +0.390 | -0.345 | 1.161 | 0.3142 | No |
| PSO vs ClassicalMV | -0.409 | -1.807 | 1.105 | 0.5920 | No |
| PSO vs SPY | -0.144 | -1.384 | 1.099 | 0.8126 | No |

### Bootstrap Confidence Intervals

![Bootstrap Forest Plot](reports/portfolio/figures/bootstrap_forest.png)

**Interpretation**:
- **SLSQP > PSO**: Significant (p=0.0106), CI excludes zero [-0.308, -0.043]
- **Other comparisons**: Not significant (CIs include zero)
- **Wide CIs**: Reflects high variability in short test period

**Key Takeaway**: 
- SLSQP **statistically outperforms** PSO (better optimizer, same predictions)
- ML strategies **not significantly different** from simple benchmarks (sample size issue)

---

## Market Regime Analysis

**Motivation**: Average Sharpe over all 375 days can hide regime-dependent performance.

**Question**: Do ML strategies work better in certain market conditions?

### Regime Definitions

#### 1. Volatility Regimes (Median Split)

- **High Volatility**: 129 days (top 50% volatility)
- **Low Volatility**: 246 days (bottom 50% volatility)

**Method**: Calculate daily volatility, split at median.

#### 2. Trend Regimes (SPY Cumulative Return)

- **Up Market**: 338 days (SPY cumulative return > 0)
- **Down Market**: 37 days (SPY cumulative return < 0)

**Method**: Track SPY cumulative return over test period.

### Regime-Wise Performance

| Regime | Days | PSO Return | PSO Sharpe | Best Strategy (Sharpe) |
|--------|------|------------|------------|------------------------|
| **High Vol** | 129 | **31.98%** | **2.894** | 1/N (3.90) |
| **Low Vol** | 246 | **6.88%** | **0.775** | ClassicalMV (2.13) |
| **Up Market** | 338 | **17.84%** | **1.934** | 1/N (2.20) |
| **Down Market** | 37 | **-5.68%** | **-0.424** | ClassicalMV (2.17) |

![Regime-Wise Sharpe Ratios](reports/portfolio/figures/regime_sharpe.png)

### Critical Insights

#### 1. High Volatility -> ML Excels
- **PSO Sharpe: 2.894** (excellent)
- ML predictions capture signals during turbulent periods
- All strategies perform well (high vol = more opportunities)

#### 2. Low Volatility -> ML Struggles
- **PSO Sharpe: 0.775** (poor)
- Calm markets -> less signal to exploit
- ClassicalMV wins (defensive allocation)

#### 3. Up Market -> ML Competitive
- **PSO Sharpe: 1.934** (good)
- Rising tide lifts all boats
- 1/N edges ahead (simplicity wins)

#### 4. Down Market -> ML Loses Money [WARNING]
- **PSO Return: -5.68%** (negative!)
- **PSO Sharpe: -0.424** (worst performer)
- ClassicalMV thrives (defensive allocation)
- **Only 37 days** (small sample, noisy)

### Why Does ML Fail in Down Markets?

**Reasons**:
1. **Training data bias**: Models trained mostly on bull markets (2015-2021)
2. **Correlation breakdown**: Historical patterns don't hold during crashes
3. **Aggressive allocation**: ML forecasts lead to concentrated bets
4. **Defensive strategies win**: MinVar and ClassicalMV minimize risk, not chase returns

**Implication**: ML strategies need **regime-switching logic**—detect market stress and switch to defensive mode.

---

## Key Results and Findings

### Model Performance

#### Individual Models (Test Set)

| Model | IC Mean | IC Std | IC Ratio | Rank |
|-------|---------|--------|----------|------|
| **XGBoost** | **0.01564** | 0.2405 | **0.0650** | 1st |
| **LSTM** | 0.01363 | 0.2583 | 0.0528 | 2nd |
| **LightGBM** | 0.01073 | 0.2356 | 0.0456 | 3rd |
| **GRU** | -0.00376 | 0.2383 | -0.0158 | 4th |

**Findings**:
- **XGBoost dominates**: Best IC, best IC ratio
- **LightGBM recovered**: Negative IC on validation -> positive on test
- **GRU adds noise**: Negative IC on test (should be excluded)
- **Ensemble doesn't improve**: IC 0.0069 (worse than XGBoost alone)

### Portfolio Performance

#### Strategy Rankings (by Sharpe Ratio)

| Rank | Strategy | Sharpe | Comment |
|------|----------|--------|---------|
| 1 | **1/N** | 2.068 | Simple wins |
| 2 | **ClassicalMV** | 2.008 | High return, high risk |
| 3 | **SLSQP+Ensemble** | 1.769 | Best ML strategy |
| 4 | **SPY** | 1.744 | Benchmark |
| 5 | **PSO+Ensemble** | 1.600 | ML underperforms |
| 6 | **MinVar** | 1.210 | Low risk, low return |

**Key Insights**:

1. **Simple strategies win**: 1/N achieves best Sharpe with 10x lower costs
2. **ML adds complexity without benefit**: Can't justify 1.5% annual costs
3. **SLSQP > PSO**: Statistically significant (p=0.0106)
4. **Regime dependence**: ML excels in high vol, fails in low vol/down markets

### Statistical Validation

- [x] **SLSQP vs PSO**: Significant difference (p=0.0106)
- [ ] **ML vs Benchmarks**: Not significant (p>0.20)
- [!] **Short test period**: Only 1.5 years limits statistical power

### Ensemble Weights

| Component | SLSQP | Bayesian | Comment |
|-----------|-------|----------|---------|
| XGBoost | 80.1% | 39.2% | Dominates validation |
| LightGBM | 0.0% | 5.1% | Negative val IC |
| LSTM | 0.0% | 9.0% | Moderate signal |
| GRU | 9.2% | 22.7% | Positive val IC |
| Train Mean | 10.7% | 24.0% | Regularization |

**Key Finding**: Wide Bayesian intervals [0%, 100%] show high regime uncertainty—no model always wins.

---

## Limitations and Future Scope

### Current Limitations

#### 1. **Data and Sample Size**
- **Short test period**: Only 1.5 years (375 days) -> low statistical power
- **Limited stocks**: 25 large-cap stocks -> no small-cap exposure
- **Single asset class**: Equities only -> no bonds, commodities, crypto

#### 2. **Model Architecture**
- **Shallow features**: Only 10 technical indicators -> missing fundamental data
- **1-day horizon**: Predicts next day, not 5-day holding period directly
- **GRU noise**: GRU has negative IC -> should be excluded or retrained
- **Early stopping at epoch 1**: Neural nets may need more sophisticated architecture

#### 3. **Ensemble Method**
- **Bayesian bootstrap**: 300 draws may be insufficient for stable weights
- **No regime switching**: Weights fixed regardless of market conditions
- **Validation-only fitting**: 2022 bear market not representative of 2023-2024 bull

#### 4. **Portfolio Optimization**
- **High turnover**: 10x more than 1/N -> eats into returns
- **Static constraints**: 20% max weight may be too restrictive
- **No transaction cost optimization**: Could reduce turnover explicitly
- **5-day rebalancing**: May be too frequent given prediction horizon

#### 5. **Backtesting**
- **Overfitting risk**: Hyperparameters tuned on validation, not cross-validated
- **Regime bias**: Test period (2023-2024) is bull market -> favors aggressive strategies
- **Missing factors**: No accounting for market impact, bid-ask spread, partial fills

### Future Improvements

#### Short-Term (3-6 months)

1. **Extend test period**: Wait for more data or use rolling window backtest
2. **Exclude GRU**: Negative IC suggests it should be removed
3. **Add regime switching**: Detect volatility spikes → switch to defensive allocation
4. **Optimize rebalancing frequency**: Test 10-day, 20-day rebalancing
5. **Transaction cost modeling**: Reduce turnover via explicit constraints

#### Medium-Term (6-12 months)

6. **Add fundamental features**: P/E ratio, earnings, revenue growth
7. **Sector-neutral constraints**: Force diversification across sectors
8. **Multi-horizon prediction**: Train models for 5-day, 10-day, 20-day returns
9. **Ensemble learning**: Try stacking, bagging, or gradient-boosted ensembles
10. **Risk parity**: Combine ML predictions with risk parity weighting

#### Long-Term (1-2 years)

11. **Alternative data**: News sentiment, social media, options implied volatility
12. **Deep learning**: Transformer models for time-series (attention mechanisms)
13. **Reinforcement learning**: Portfolio as sequential decision problem (DRL)
14. **Multi-asset**: Extend to bonds, commodities, currencies
15. **Live trading**: Paper trading → real money (with regulatory compliance)

---

## 📁 Project Structure

```
Smart-Portfolio-Decision-Support/
│
├── data/
│   ├── raw/
│   │   └── stock_data.csv                    # Raw OHLCV data (2,517 × 130)
│   │
│   ├── processed/
│   │   ├── train_long.csv                    # Unscaled train (43,625 rows)
│   │   ├── val_long.csv                      # Unscaled validation (9,325 rows)
│   │   ├── test_long.csv                     # Unscaled test (9,375 rows)
│   │   └── long/
│   │       ├── train_scaled.csv              # Scaled train features
│   │       ├── val_scaled.csv                # Scaled validation features
│   │       ├── test_scaled.csv               # Scaled test features
│   │       └── scaler.joblib                 # Fitted StandardScaler
│   │
│   └── predictions/
│       ├── xgb_{val,test}.csv                # XGBoost predictions
│       ├── lgbm_{val,test}.csv               # LightGBM predictions
│       ├── lstm_{val,test}.csv               # LSTM predictions
│       ├── gru_{val,test}.csv                # GRU predictions
│       └── ensemble_{val,test}.csv           # Final ensemble predictions
│
├── notebooks/
│   ├── 02_xgboost.ipynb                      # XGBoost training
│   ├── 03_lstm.ipynb                         # LSTM training
│   ├── 04_gru.ipynb                          # GRU training
│   ├── 05_lightgbm.ipynb                     # LightGBM training
│   └── 06_ensemble_blending.ipynb            # Ensemble (SLSQP + Bayesian)
│
├── src/
│   ├── build_dataset.py                      # Build long-format dataset
│   ├── select_features.py                    # Feature selection (14→10)
│   ├── winsorize_features.py                 # Outlier clipping
│   ├── scale_features.py                     # StandardScaler
│   ├── run_preprocessing.py                  # Full preprocessing pipeline
│   │
│   ├── portfolio_mv.py                       # PSO & SLSQP optimization
│   ├── portfolio_backtest.py                 # Backtesting engine
│   ├── portfolio_figures.py                  # Graph generation
│   ├── portfolio_stats.py                    # Bootstrap statistics
│   └── portfolio_control.py                  # Control experiments
│
├── reports/
│   ├── Model Metrics
│   │   ├── xgb_metrics.csv                   # XGBoost performance
│   │   ├── lgbm_metrics.csv                  # LightGBM performance
│   │   ├── lstm_metrics.csv                  # LSTM performance
│   │   ├── gru_metrics.csv                   # GRU performance
│   │   └── ensemble_metrics.csv              # Ensemble performance
│   │
│   ├── Model Visualizations
│   │   ├── xgb_feature_importance.png        # XGBoost feature ranking
│   │   ├── xgb_ic_rolling.png                # XGBoost IC over time
│   │   ├── lgbm_feature_importance.png       # LightGBM feature ranking
│   │   ├── lgbm_ic_rolling.png               # LightGBM IC over time
│   │   ├── lstm_training_curve.png           # LSTM training/validation loss
│   │   ├── lstm_ic_rolling.png               # LSTM IC over time
│   │   ├── gru_training_curve.png            # GRU training/validation loss
│   │   ├── gru_ic_rolling.png                # GRU IC over time
│   │   ├── ensemble_weights.png              # SLSQP vs Bayesian weights
│   │   └── ensemble_ic_rolling.png           # Ensemble IC over time
│   │
│   ├── 📋 Feature Analysis
│   │   ├── selected_features.json            # 10 final features
│   │   ├── feature_correlation_heatmap.png   # Feature correlation matrix
│   │   └── feature_importance.png            # Aggregated importance
│   │
│   └── portfolio/
│       ├── Performance Metrics
│       │   ├── metrics_net.csv               # Net returns (after costs)
│       │   ├── metrics_gross.csv             # Gross returns (before costs)
│       │   ├── weights.csv                   # Daily portfolio weights (75 dates)
│       │   ├── weights_avg_by_stock.csv      # Average weight per stock
│       │   ├── turnover.csv                  # Turnover at each rebalance
│       │   ├── pso_vs_slsqp.csv              # Objective gap (75 dates)
│       │   ├── regime_analysis.csv           # Performance by regime
│       │   └── bootstrap_sharpe_diff.csv     # Statistical tests
│       │
│       └── figures/
│           ├── cumulative_and_drawdown.png   # Returns & drawdowns
│           ├── pso_convergence.png           # PSO convergence (3 dates)
│           ├── pso_vs_slsqp_gap.png          # Objective gap over time
│           ├── turnover_per_rebalance.png    # Turnover time series
│           ├── weights_average.png           # Average portfolio allocation
│           ├── weights_over_time.png         # Portfolio weights evolution
│           ├── bootstrap_forest.png          # Bootstrap confidence intervals
│           ├── regime_sharpe.png             # Sharpe by regime
│           ├── per_stock_stats.png           # Individual stock statistics
│           └── correlation_heatmap.png       # Stock return correlations
│
├── 📄 Documentation
│   ├── README.md                             # This file
│   ├── ALL_RESULTS_SUMMARY.md                # Comprehensive results
│   ├── HANDOFF_QA.md                         # Technical Q&A
│   ├── COMPLETE_PROJECT_DEEP_DIVE.md         # Deep technical details
│   └── REBALANCING_VERIFICATION.md           # Rebalancing audit
│
├── requirements.txt                          # Python dependencies
└── .gitignore                                # Git ignore rules
```

---

## Installation and Execution

### Prerequisites

**Python Version**: 3.8 or higher

**Required Libraries**:
```bash
yfinance         # Stock data download
pandas           # Data manipulation
numpy            # Numerical computing
scikit-learn     # ML models and preprocessing
xgboost          # XGBoost
lightgbm         # LightGBM
torch            # PyTorch (for LSTM/GRU)
scipy            # Optimization (SLSQP, PSO)
matplotlib       # Plotting
seaborn          # Statistical visualization
joblib           # Model persistence
cvxpy            # Convex optimization (validation)
```

### Installation

```bash
# Clone the repository
git clone https://github.com/VanshikaSohal/Smart-Portfolio-Decision-Support.git
cd Smart-Portfolio-Decision-Support

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Execution Steps

#### Step 1: Data Preprocessing (Already Completed)

The preprocessed data is already available in `data/processed/long/`:
- `train_scaled.csv` (43,625 rows)
- `val_scaled.csv` (9,325 rows)
- `test_scaled.csv` (9,375 rows)
- `scaler.joblib` (fitted StandardScaler)

**To regenerate** (optional):
```bash
python src/run_preprocessing.py
python src/select_features.py
```

#### Step 2: Train Individual Models

Run notebooks sequentially (each depends on previous predictions):

```bash
# Option 1: Jupyter Notebook (recommended)
jupyter notebook

# Then run in order:
# 1. notebooks/02_xgboost.ipynb       → Generates xgb_{val,test}.csv
# 2. notebooks/05_lightgbm.ipynb      → Generates lgbm_{val,test}.csv
# 3. notebooks/03_lstm.ipynb          → Generates lstm_{val,test}.csv
# 4. notebooks/04_gru.ipynb           → Generates gru_{val,test}.csv
# 5. notebooks/06_ensemble_blending.ipynb → Generates ensemble_{val,test}.csv

# Option 2: Run as Python scripts (convert notebooks first)
jupyter nbconvert --to script notebooks/*.ipynb
python notebooks/02_xgboost.py
python notebooks/05_lightgbm.py
python notebooks/03_lstm.py
python notebooks/04_gru.py
python notebooks/06_ensemble_blending.py
```

**Expected Outputs** (each notebook generates):
- Predictions: `data/predictions/{model}_{val,test}.csv`
- Metrics: `reports/{model}_metrics.csv`
- Hyperparameters: `reports/{model}_best_params.json`
- Visualizations: `reports/{model}_*.png`

#### Step 3: Portfolio Optimization and Backtesting

```bash
# Run backtest with PSO (default seed=42)
python src/portfolio_backtest.py

# Run with different random seed (robustness check)
python src/portfolio_backtest.py --seed 7
python src/portfolio_backtest.py --seed 123

# Quick mode (faster, fewer particles/iterations)
python src/portfolio_backtest.py --quick

# Generate all portfolio figures
python src/portfolio_figures.py
```

**Outputs**:
- `reports/portfolio/metrics_net.csv` (strategy performance)
- `reports/portfolio/weights.csv` (portfolio allocations)
- `reports/portfolio/pso_vs_slsqp.csv` (optimization comparison)
- `reports/portfolio/figures/*.png` (all visualizations)

#### Step 4: Statistical Analysis

```bash
# Control experiments (forecast vs no forecast)
python src/portfolio_control.py

# Generate bootstrap confidence intervals (included in portfolio_figures.py)
# Already runs automatically when portfolio_figures.py is executed
```

### Verification

After running the pipeline, verify outputs:

```bash
# Check predictions exist
ls data/predictions/*.csv

# Check all 4 models + ensemble
# Should see: xgb, lgbm, lstm, gru, ensemble (each with val and test)

# Check portfolio results
ls reports/portfolio/*.csv
ls reports/portfolio/figures/*.png

# Verify no errors in metrics
python -c "import pandas as pd; print(pd.read_csv('reports/ensemble_metrics.csv'))"
```

### Expected Runtime

| Step | Runtime | Bottleneck |
|------|---------|------------|
| Preprocessing | 2-3 min | Feature engineering |
| XGBoost | 1-2 min | Hyperparameter grid search |
| LightGBM | 1-2 min | Hyperparameter grid search |
| LSTM | 3-5 min | Sequence preparation |
| GRU | 3-5 min | Sequence preparation |
| Ensemble | 10-15 min | Bayesian bootstrap (300 draws) |
| Backtest (PSO) | 15-20 min | 75 PSO runs (60k evals each) |
| Figures | 5-10 min | Portfolio statistics |
| **Total** | **~45-60 min** | - |

**Speed Tips**:
- Use `--quick` mode for backtesting (10× faster)
- Reduce Bayesian bootstrap draws (edit notebook: B=100 instead of 300)
- Use GPU for LSTM/GRU (PyTorch with CUDA)

---

## Technologies Used

### Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| **Python** | 3.8+ | Programming language |
| **pandas** | 1.3+ | Data manipulation and analysis |
| **numpy** | 1.20+ | Numerical computing |
| **scikit-learn** | 1.0+ | Preprocessing, feature selection, evaluation |

### Machine Learning

| Library | Purpose |
|---------|---------|
| **XGBoost** | Gradient boosted decision trees |
| **LightGBM** | Fast gradient boosting framework |
| **PyTorch** | Deep learning (LSTM, GRU) |
| **torch.nn** | Neural network layers |
| **torch.optim** | Optimization algorithms (Adam) |

### Optimization

| Library | Purpose |
|---------|---------|
| **scipy.optimize** | SLSQP convex optimizer |
| **Custom PSO** | Particle swarm optimization (implemented in `portfolio_mv.py`) |
| **cvxpy** | Convex optimization (validation/crosscheck) |

### Visualization

| Library | Purpose |
|---------|---------|
| **matplotlib** | Static plots (IC, training curves, weights) |
| **seaborn** | Statistical visualization (heatmaps, distributions) |

### Data Acquisition

| Library | Purpose |
|---------|---------|
| **yfinance** | Download stock data from Yahoo Finance |

### Utilities

| Library | Purpose |
|---------|---------|
| **joblib** | Save/load fitted scalers and models |
| **json** | Store hyperparameters and configurations |

---

## Contributors

<div align="center">

### Project Team

| Name | GitHub | 
|------|--------|
| **Vanshika Sohal** | [@VanshikaSohal](https://github.com/VanshikaSohal)
| **Gurleen Kaur** | [@gurleen62kaur](https://github.com/gurleen62kaur) 

</div>

---

##  License

This project is for **educational and research purposes only**. 

**Disclaimer**: This is NOT financial advice. Do not use this system for real trading without:
- Proper regulatory compliance
- Risk management systems
- Professional financial consultation
- Thorough testing on out-of-sample data

---

##  Acknowledgments

- **Data Source**: Yahoo Finance via `yfinance` Python library
- **Inspiration**: Quantitative finance and algorithmic trading literature
- **Technical Indicators**: Implemented using `ta` library formulas
- **Ensemble Methodology**: Inspired by Bayesian model averaging research
- **Portfolio Optimization**: Based on modern portfolio theory (Markowitz)

---

Star this repository if you found it helpful!

For questions or collaboration, open an issue or contact contributors.

</div>
