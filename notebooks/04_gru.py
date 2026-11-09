#!/usr/bin/env python
# coding: utf-8

# # GRU Next-Day Return Model
# 
# > Test split is used only in the final evaluation cells; never for tuning, early stopping or any choice.
# 
# This notebook predicts next-day returns for the 25 non-benchmark stocks using the same prepared features and splits as the XGBoost workflow. It does not save model weights.

# ### Step 1 — Set up imports, reproducibility, paths, and device
# 
# Set fixed seeds and deterministic backend options so runs are repeatable. Find the repository from either its root or the `notebooks/` folder, and choose CUDA when it is available.

# In[3]:


import copy
import itertools
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

cwd = Path.cwd().resolve()
if (cwd / "data").is_dir():
    PROJECT_DIR = cwd
elif (cwd.parent / "data").is_dir():
    PROJECT_DIR = cwd.parent
else:
    raise FileNotFoundError("Could not find the repository data folder from the current or parent directory.")
DATA_DIR = PROJECT_DIR / "data" / "processed" / "long"
REPORT_DIR = PROJECT_DIR / "reports"
PREDICTION_DIR = PROJECT_DIR / "data" / "predictions"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Project directory: {PROJECT_DIR}")
print(f"Device: {DEVICE}")
print(f"Seed: {SEED}")


# ### Step 2 — Load training and validation data
# 
# Load only train and validation now. Remove SPY and show their sizes and dates. The test file is deliberately not opened until the final evaluation section.

# In[4]:


def load_split(name):
    path = DATA_DIR / f"{name}_scaled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} split: {path}")
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if "ticker" not in frame.columns or "target" not in frame.columns:
        raise ValueError(f"{name} split must contain ticker and target columns")
    return frame.loc[frame["ticker"] != "SPY"].copy()

train = load_split("train")
val = load_split("val")
for split_name, frame in [("Train", train), ("Validation", val)]:
    print(
        f"{split_name}: shape={frame.shape}, rows={len(frame)}, "
        f"dates={frame.index.min().date()} to {frame.index.max().date()}"
    )
print("Test split: not loaded or inspected yet (reserved for final evaluation).")


# ### Step 3 — Load the selected feature list
# 
# Read feature names from the existing feature-selection report, so the GRU uses the same inputs as XGBoost without duplicating that list in code.

# In[5]:


features_path = REPORT_DIR / "selected_features.json"
if not features_path.is_file():
    raise FileNotFoundError(f"Selected features not found: {features_path}")
with features_path.open(encoding="utf-8") as file:
    selected_features = json.load(file).get("selected_features")
if not isinstance(selected_features, list) or not selected_features:
    raise ValueError("selected_features.json must contain a non-empty selected_features list")
for split_name, frame in [("train", train), ("val", val)]:
    missing = set(selected_features) - set(frame.columns)
    if missing:
        raise ValueError(f"{split_name} split is missing selected columns: {sorted(missing)}")
print(f"Selected {len(selected_features)} features:")
for feature in selected_features:
    print(f"- {feature}")


# ### Step 4 — Build per-ticker feature windows
# 
# Create one sequence per prediction row. Training sequences need a full window within train; validation sequences may use only the last training feature rows as earlier context. Targets are kept separate from all model inputs.

# In[6]:


TARGET_STD = float(train["target"].std(ddof=1))
if not np.isfinite(TARGET_STD) or TARGET_STD <= 0:
    raise ValueError(f"Training target standard deviation must be positive; got {TARGET_STD}")
print(f"Train-only target standard deviation: {TARGET_STD:.10f}")

def build_sequences(current, features, window, context=None):
    """Return feature-only windows for current rows and their separate labels."""
    all_x, all_y, all_dates, all_tickers, all_window_dates, all_window_tickers = [], [], [], [], [], []
    dropped_by_ticker = {}
    for ticker, current_group in current.groupby("ticker", sort=True):
        current_group = current_group.sort_index()
        if context is None:
            context_group = current_group.iloc[0:0]
        else:
            context_group = context.loc[context["ticker"] == ticker].sort_index().tail(window - 1)
        context_x = context_group[features].to_numpy(dtype=np.float32)
        current_x = current_group[features].to_numpy(dtype=np.float32)
        joined_x = np.concatenate([context_x, current_x], axis=0)
        joined_dates = list(context_group.index) + list(current_group.index)
        context_len = len(context_group)
        ticker_windows = []
        ticker_y = []
        ticker_dates = []
        ticker_window_dates = []
        for row_idx, (date, row) in enumerate(current_group.iterrows()):
            end = context_len + row_idx
            start = end - window + 1
            if start < 0:
                continue
            ticker_windows.append(joined_x[start:end + 1])
            ticker_y.append(float(row["target"]))
            ticker_dates.append(date)
            ticker_window_dates.append(joined_dates[start:end + 1])
        dropped_by_ticker[ticker] = len(current_group) - len(ticker_windows)
        if ticker_windows:
            count = len(ticker_windows)
            all_x.extend(ticker_windows)
            all_y.extend(ticker_y)
            all_dates.extend(ticker_dates)
            all_tickers.extend([ticker] * count)
            all_window_dates.extend(ticker_window_dates)
            all_window_tickers.extend([[ticker] * window for _ in range(count)])

    return {
        "X": np.asarray(all_x, dtype=np.float32),
        "y_raw": np.asarray(all_y, dtype=np.float32),
        "y_scaled": np.asarray(all_y, dtype=np.float32) / TARGET_STD,
        "dates": pd.DatetimeIndex(all_dates),
        "tickers": np.asarray(all_tickers, dtype=object),
        "window_dates": np.asarray(all_window_dates, dtype="datetime64[ns]"),
        "window_tickers": np.asarray(all_window_tickers, dtype=object),
        "dropped_by_ticker": dropped_by_ticker,
    }

print("Sequence builder ready. Targets are labels only and never enter X.")


# ### Step 5 — Check validation-window leakage safeguards
# 
# Build validation sequences with only earlier train features as context. Explicitly sample windows and check all dates are no later than their prediction date and every input row belongs to the prediction ticker. Also assert the test split has not been loaded yet.

# In[7]:


VALIDATION_CHECK_WINDOW = 20
val_check_sequences = build_sequences(
    val, selected_features, VALIDATION_CHECK_WINDOW, context=train
)
assert len(val_check_sequences["X"]) == len(val), (
    f"Expected one validation sequence per row, got {len(val_check_sequences['X'])} for {len(val)} rows"
)
rng = np.random.default_rng(SEED)
sample_ids = rng.choice(
    len(val_check_sequences["X"]),
    size=min(100, len(val_check_sequences["X"])),
    replace=False,
)
for sample_id in sample_ids:
    prediction_date = val_check_sequences["dates"][sample_id]
    prediction_ticker = val_check_sequences["tickers"][sample_id]
    input_dates = pd.DatetimeIndex(val_check_sequences["window_dates"][sample_id])
    input_tickers = val_check_sequences["window_tickers"][sample_id]
    assert (input_dates <= prediction_date).all(), "A validation window contains a future date"
    assert np.all(input_tickers == prediction_ticker), "A validation window mixes tickers"
print(f"Validation sequence checks passed for {len(sample_ids)} sampled rows.")
assert "test" not in globals() and "test_sequences" not in globals() and "test_predictions" not in globals(), (
    "Test data or predictions were loaded before the final evaluation section"
)
print("Test-data access guard passed: test has not been loaded or used.")


# ### Step 6 — Tune the GRU on validation only
# 
# Try the eight requested combinations. Each network learns from train windows, stops based on validation loss, and is ranked by validation RMSE in return units. No test data is loaded or used in this step.

# In[ ]:


BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 1e-3

class ReturnGRU(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        sequence_output, _ = self.gru(inputs)
        final_state = sequence_output[:, -1, :]
        return self.head(self.dropout(final_state)).squeeze(-1)

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def fit_with_early_stopping(train_sequences, val_sequences, hidden_size, dropout, seed=SEED):
    seed_everything(seed)
    model = ReturnGRU(len(selected_features), hidden_size, dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_dataset = TensorDataset(
        torch.from_numpy(train_sequences["X"]),
        torch.from_numpy(train_sequences["y_scaled"]),
    )
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
    )
    val_x = torch.from_numpy(val_sequences["X"]).to(DEVICE)
    val_y = torch.from_numpy(val_sequences["y_scaled"]).to(DEVICE)
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        batch_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y).cpu())
        train_loss = float(np.mean(batch_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("Early stopping did not save a best model state")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_val_scaled = model(val_x).cpu().numpy()
    best_val_pred = best_val_scaled * TARGET_STD
    val_rmse = float(np.sqrt(mean_squared_error(val_sequences["y_raw"], best_val_pred)))
    return model, history, best_epoch, best_val_loss, val_rmse

tuning_rows = []
best_tuning = None
for window, hidden_size, dropout in itertools.product(
    [10, 20], [32, 64], [0.1, 0.3]
):
    train_sequences = build_sequences(train, selected_features, window)
    val_sequences = build_sequences(val, selected_features, window, context=train)
    model, history, best_epoch, best_val_loss, val_rmse = fit_with_early_stopping(
        train_sequences, val_sequences, hidden_size, dropout, seed=SEED
    )
    tuning_rows.append({
        "window": window,
        "hidden_size": hidden_size,
        "dropout": dropout,
        "learning_rate": LEARNING_RATE,
        "best_epoch": best_epoch,
        "best_val_loss_scaled": best_val_loss,
        "val_rmse": val_rmse,
        "train_sequences": len(train_sequences["X"]),
        "train_rows_dropped": sum(train_sequences["dropped_by_ticker"].values()),
    })
    if best_tuning is None or val_rmse < best_tuning["val_rmse"]:
        best_tuning = {
            "window": window,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "best_epoch": best_epoch,
            "best_val_loss_scaled": best_val_loss,
            "val_rmse": val_rmse,
        }

tuning_table = pd.DataFrame(tuning_rows).sort_values(
    ["val_rmse", "window", "hidden_size", "dropout"]
).reset_index(drop=True)
display(tuning_table)
tuning_table.to_csv(REPORT_DIR / "gru_tuning.csv", index=False)
if best_tuning is None:
    raise RuntimeError("GRU tuning did not produce a best parameter set")
best_params = {
    **best_tuning,
    "learning_rate": LEARNING_RATE,
    "seed": SEED,
    "device": str(DEVICE),
    "selected_features": selected_features,
}
print("Best validation configuration:")
print(json.dumps(best_params, indent=2))
with (REPORT_DIR / "gru_best_params.json").open("w", encoding="utf-8") as file:
    json.dump(best_params, file, indent=2)
    file.write("\n")


# ### Step 7 — Refit the winning configuration and review learning curves
# 
# Start a fresh network with the same seed and fit on train again, using validation for early stopping. Restore the best weights in memory and plot the training and validation losses. No weights are written to disk.

# In[ ]:


best_window = int(best_params["window"])
final_train_sequences = build_sequences(train, selected_features, best_window)
final_val_sequences = build_sequences(
    val, selected_features, best_window, context=train
)
dropped_train_rows = sum(final_train_sequences["dropped_by_ticker"].values())
print(f"Training rows dropped for incomplete windows: {dropped_train_rows}")
print(f"Training sequences used: {len(final_train_sequences['X'])}")
assert dropped_train_rows == len(train["ticker"].unique()) * (best_window - 1), (
    "Training windows must drop exactly the first L-1 rows per ticker"
)

final_model, final_history, final_best_epoch, _, final_val_rmse = fit_with_early_stopping(
    final_train_sequences,
    final_val_sequences,
    int(best_params["hidden_size"]),
    float(best_params["dropout"]),
    seed=SEED,
)
best_params.update({
    "best_epoch": final_best_epoch,
    "best_val_rmse": final_val_rmse,
    "train_rows_dropped": dropped_train_rows,
    "train_sequences": len(final_train_sequences["X"]),
})
print("Refit best parameters:", best_params)
display(pd.DataFrame([best_params]))
with (REPORT_DIR / "gru_best_params.json").open("w", encoding="utf-8") as file:
    json.dump(best_params, file, indent=2)
    file.write("\n")

epochs = np.arange(1, len(final_history["train_loss"]) + 1)
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(epochs, final_history["train_loss"], label="Train loss")
ax.plot(epochs, final_history["val_loss"], label="Validation loss")
ax.axvline(final_best_epoch, color="gray", linestyle="--", label=f"Best epoch {final_best_epoch}")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE loss (target scaled by train std)")
ax.set_title("GRU Training and Validation Loss")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(REPORT_DIR / "gru_training_curve.png", dpi=160)
plt.show()


# ### Step 8 — Save validation predictions and confirm their keys
# 
# Predict every validation row, multiply predictions back into return units, and preserve the raw validation target as `y_true`. Compare validation keys with the existing XGBoost predictions.

# In[ ]:


def predict_sequences(model, sequences):
    model.eval()
    with torch.no_grad():
        scaled = model(torch.from_numpy(sequences["X"]).to(DEVICE)).cpu().numpy()
    return scaled * TARGET_STD

def prediction_frame(sequences, predictions):
    return pd.DataFrame({
        "date": sequences["dates"],
        "ticker": sequences["tickers"],
        "y_true": sequences["y_raw"],
        "y_pred": predictions,
    })

val_predictions = prediction_frame(
    final_val_sequences,
    predict_sequences(final_model, final_val_sequences),
)
val_predictions = val_predictions.sort_values(["date", "ticker"]).reset_index(drop=True)
display(val_predictions.head())
val_predictions.to_csv(PREDICTION_DIR / "gru_val.csv", index=False)

xgb_val_predictions = pd.read_csv(
    PREDICTION_DIR / "xgb_val.csv", parse_dates=["date"]
)
val_keys = val_predictions[["date", "ticker"]].sort_values(
    ["date", "ticker"]
).reset_index(drop=True)
xgb_val_keys = xgb_val_predictions[["date", "ticker"]].sort_values(
    ["date", "ticker"]
).reset_index(drop=True)
assert val_keys.equals(xgb_val_keys), "Validation prediction keys differ from XGBoost"
assert len(val_predictions) == len(val), "Validation predictions must cover every validation row"
print(f"Validation keys match XGBoost for all {len(val_predictions)} rows.")


# ### Step 9 — Calculate validation metrics and Information Coefficient
# 
# Measure validation performance and cross-sectional rank correlation. This remains a validation-only step; no test rows or files have been accessed.

# In[ ]:


def daily_spearman_ic(predictions):
    values = []
    for date, group in predictions.groupby("date", sort=True):
        if group["y_pred"].nunique() < 2 or group["y_true"].nunique() < 2:
            continue
        correlation = group["y_pred"].corr(group["y_true"], method="spearman")
        if pd.notna(correlation):
            values.append((pd.Timestamp(date), float(correlation)))
    if not values:
        return pd.Series(dtype=float, name="ic")
    return pd.Series(
        [value for _, value in values],
        index=pd.DatetimeIndex([date for date, _ in values]),
        name="ic",
    ).sort_index()

def metric_row(predictions, split_name, model_name):
    actual = predictions["y_true"]
    predicted = predictions["y_pred"]
    daily_ic = daily_spearman_ic(predictions)
    ic_mean = float(daily_ic.mean()) if not daily_ic.empty else np.nan
    ic_std = float(daily_ic.std(ddof=1)) if len(daily_ic) > 1 else np.nan
    ic_ratio = (
        float(ic_mean / ic_std)
        if np.isfinite(ic_mean) and np.isfinite(ic_std) and ic_std != 0
        else np.nan
    )
    return {
        "split": split_name,
        "model": model_name,
        "rows": len(predictions),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "directional_accuracy": float(
            np.mean(np.sign(actual.to_numpy()) == np.sign(predicted.to_numpy()))
        ),
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_mean_std_ratio": ic_ratio,
        "ic_dates": len(daily_ic),
    }

train_mean = float(train["target"].mean())
val_baseline = pd.DataFrame({
    "date": val.index,
    "ticker": val["ticker"].to_numpy(),
    "y_true": val["target"].to_numpy(),
    "y_pred": np.full(len(val), train_mean, dtype=float),
})
val_gru_metrics = metric_row(val_predictions, "val", "GRU")
val_baseline_metrics = metric_row(val_baseline, "val", "Naive baseline (train mean)")
print("Validation-only metrics:")
display(pd.DataFrame([val_gru_metrics, val_baseline_metrics]))
assert "test" not in globals() and "test_predictions" not in globals(), (
    "Test data was accessed before final evaluation"
)
print("No test data has been loaded or used before final evaluation.")


# ### Step 10 — Open the test split for final evaluation
# 
# This is the first cell that reads test data. Build test windows using only the preceding validation feature rows as context, then predict the test rows and compare their keys with XGBoost.

# In[ ]:


assert "test" not in globals(), "Test was loaded before the final evaluation cell"
test = load_split("test")
print(
    f"Test: shape={test.shape}, rows={len(test)}, "
    f"dates={test.index.min().date()} to {test.index.max().date()}"
)
assert len(test) == 18800, f"Expected 18,800 test rows after SPY removal, got {len(test)}"
for feature in selected_features:
    if feature not in test.columns:
        raise ValueError(f"Test split is missing selected feature: {feature}")

test_sequences = build_sequences(
    test, selected_features, best_window, context=val
)
assert len(test_sequences["X"]) == len(test), (
    f"Expected one test sequence per row, got {len(test_sequences['X'])} for {len(test)} rows"
)
rng = np.random.default_rng(SEED)
test_sample_ids = rng.choice(
    len(test_sequences["X"]),
    size=min(100, len(test_sequences["X"])),
    replace=False,
)
for sample_id in test_sample_ids:
    prediction_date = test_sequences["dates"][sample_id]
    prediction_ticker = test_sequences["tickers"][sample_id]
    input_dates = pd.DatetimeIndex(test_sequences["window_dates"][sample_id])
    input_tickers = test_sequences["window_tickers"][sample_id]
    assert (input_dates <= prediction_date).all(), "A test window contains a future date"
    assert np.all(input_tickers == prediction_ticker), "A test window mixes tickers"
print(f"Test sequence checks passed for {len(test_sample_ids)} sampled rows.")

test_predictions = prediction_frame(
    test_sequences,
    predict_sequences(final_model, test_sequences),
)
test_predictions = test_predictions.sort_values(["date", "ticker"]).reset_index(drop=True)
display(test_predictions.head())
test_predictions.to_csv(PREDICTION_DIR / "gru_test.csv", index=False)

xgb_test_predictions = pd.read_csv(
    PREDICTION_DIR / "xgb_test.csv", parse_dates=["date"]
)
test_keys = test_predictions[["date", "ticker"]].sort_values(
    ["date", "ticker"]
).reset_index(drop=True)
xgb_test_keys = xgb_test_predictions[["date", "ticker"]].sort_values(
    ["date", "ticker"]
).reset_index(drop=True)
assert test_keys.equals(xgb_test_keys), "Test prediction keys differ from XGBoost"
assert len(test_predictions) == 18800
print(f"Test keys match XGBoost for all {len(test_predictions)} rows.")


# ### Step 11 — Report final validation and test metrics
# 
# Evaluate the GRU and train-mean baseline on both splits. Test metrics are computed now, after tuning and model selection are finished. Show and save the complete metrics table.

# In[ ]:


test_baseline = pd.DataFrame({
    "date": test.index,
    "ticker": test["ticker"].to_numpy(),
    "y_true": test["target"].to_numpy(),
    "y_pred": np.full(len(test), train_mean, dtype=float),
})
test_gru_metrics = metric_row(test_predictions, "test", "GRU")
test_baseline_metrics = metric_row(test_baseline, "test", "Naive baseline (train mean)")
gru_metrics = pd.DataFrame([
    val_gru_metrics,
    val_baseline_metrics,
    test_gru_metrics,
    test_baseline_metrics,
])
display(gru_metrics)
gru_metrics.to_csv(REPORT_DIR / "gru_metrics.csv", index=False)


# ### Step 12 — Plot the rolling Information Coefficient
# 
# Calculate daily Spearman rank correlation across tickers for validation and test. Display the mean, sample standard deviation, and mean-to-standard-deviation ratio, then save and show the 20-date rolling mean plot.

# In[ ]:


val_daily_ic = daily_spearman_ic(val_predictions)
test_daily_ic = daily_spearman_ic(test_predictions)
def ic_summary_row(split_name, values):
    mean = float(values.mean()) if not values.empty else np.nan
    std = float(values.std(ddof=1)) if len(values) > 1 else np.nan
    ratio = mean / std if np.isfinite(mean) and np.isfinite(std) and std != 0 else np.nan
    return {
        "split": split_name,
        "ic_mean": mean,
        "ic_std": std,
        "ic_mean_std_ratio": ratio,
        "ic_dates": len(values),
    }

gru_ic_summary = pd.DataFrame([
    ic_summary_row("val", val_daily_ic),
    ic_summary_row("test", test_daily_ic),
])
display(gru_ic_summary)
fig, ax = plt.subplots(figsize=(12, 5))
if not val_daily_ic.empty:
    ax.plot(
        val_daily_ic.index,
        val_daily_ic.rolling(window=20, min_periods=1).mean(),
        label="Validation (20-date rolling mean)",
    )
if not test_daily_ic.empty:
    ax.plot(
        test_daily_ic.index,
        test_daily_ic.rolling(window=20, min_periods=1).mean(),
        label="Test (20-date rolling mean)",
    )
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("GRU Rolling Mean Information Coefficient")
ax.set_xlabel("Date")
ax.set_ylabel("Spearman IC")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(REPORT_DIR / "gru_ic_rolling.png", dpi=160)
plt.show()


# ### Step 13 — Compare GRU, XGBoost, LSTM, LightGBM, and the baseline
# 
# Read the metrics produced by previous workflows and line them up with the GRU and train-mean baseline for both splits. Display and save the side-by-side comparison.

# In[ ]:


comparison_parts = []

# XGBoost metrics (includes baseline)
xgb_metrics_path = REPORT_DIR / "xgb_metrics.csv"
if not xgb_metrics_path.is_file():
    raise FileNotFoundError(f"XGBoost metrics not found: {xgb_metrics_path}")
xgb_metrics = pd.read_csv(xgb_metrics_path)
xgb_metrics = xgb_metrics.loc[
    xgb_metrics["split"].isin(["val", "test"])
    & xgb_metrics["model"].isin(["XGBoost", "Naive baseline (train mean)"])
].copy()
comparison_parts.append(xgb_metrics)

# LSTM metrics
lstm_metrics_path = REPORT_DIR / "lstm_metrics.csv"
if not lstm_metrics_path.is_file():
    raise FileNotFoundError(f"LSTM metrics not found: {lstm_metrics_path}")
lstm_metrics_df = pd.read_csv(lstm_metrics_path)
lstm_metrics_df = lstm_metrics_df.loc[lstm_metrics_df["model"] == "LSTM"].copy()
comparison_parts.append(lstm_metrics_df)

# LightGBM metrics (if available)
lgbm_metrics_path = REPORT_DIR / "lgbm_metrics.csv"
if lgbm_metrics_path.is_file():
    lgbm_metrics_df = pd.read_csv(lgbm_metrics_path)
    lgbm_metrics_df = lgbm_metrics_df.loc[lgbm_metrics_df["model"] == "LightGBM"].copy()
    comparison_parts.append(lgbm_metrics_df)

# GRU (in memory)
comparison_parts.append(gru_metrics.loc[gru_metrics["model"] == "GRU"])

comparison_metrics = pd.concat(comparison_parts, ignore_index=True)
comparison_table = comparison_metrics[
    [
        "split", "model", "rows", "rmse", "mae", "directional_accuracy",
        "ic_mean", "ic_std", "ic_mean_std_ratio", "ic_dates",
    ]
].sort_values(
    ["split", "model"],
    key=lambda column: column.map({"val": 0, "test": 1}) if column.name == "split" else column,
).reset_index(drop=True)
display(comparison_table)
comparison_table.to_csv(REPORT_DIR / "model_comparison.csv", index=False)


# ### Step 14 — Summarize the final comparison
# 
# Print the selected configuration and test performance for GRU, XGBoost, LSTM, and the baseline in one place. These test results are for reporting only and do not change any model choice.

# In[ ]:


print("Best GRU parameters:")
print(json.dumps(best_params, indent=2))
test_summary = comparison_table.loc[
    comparison_table["split"] == "test",
    ["model", "rmse", "mae", "directional_accuracy", "ic_mean", "ic_std", "ic_mean_std_ratio"],
]
print("\nFinal test metrics (test was not used for any choice):")
display(test_summary.reset_index(drop=True))
print("\nValidation metrics (used for tuning, early stopping, and model choice):")
display(comparison_table.loc[comparison_table["split"] == "val"].reset_index(drop=True))


# > **Interpretation reminder:** Validation numbers are slightly optimistic because tuning, early stopping, and model choice all used validation. The test numbers are the honest final evaluation.
# ### Leakage safeguards used
# 
# - Windows are built separately for each ticker, in date order; they never mix tickers.
# - Inputs contain features only. Validation and test may use earlier-split feature rows as context, never future rows or target values.
# - The existing train-fitted feature scaler is reused and is not refit here.
# - Target scaling uses one standard deviation computed from train targets only; predictions are converted back to return units.
# - Hyperparameter tuning, early stopping, and model choice use validation only.
# - Test data is first loaded in the final evaluation section and is not used to make any choice.
# - No model weights are saved.
