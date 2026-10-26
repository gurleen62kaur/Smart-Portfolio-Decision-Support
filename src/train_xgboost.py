"""Tune, train, and evaluate the selected-feature XGBoost regressor."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "long"
REPORT_DIR = PROJECT_DIR / "reports"
PREDICTION_DIR = PROJECT_DIR / "data" / "predictions"
MODEL_DIR = PROJECT_DIR / "models"
FEATURES_PATH = REPORT_DIR / "selected_features.json"
TARGET_COL = "target"
TICKER_COL = "ticker"
RANDOM_STATE = 42
MAX_ESTIMATORS = 1000
EARLY_STOPPING_ROUNDS = 50

BASE_PARAMS = {
    "n_estimators": MAX_ESTIMATORS,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
}


def load_features() -> list[str]:
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Selected feature list not found: {FEATURES_PATH}")
    with FEATURES_PATH.open(encoding="utf-8") as file:
        selected = json.load(file)
    features = selected.get("selected_features")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(feature, str) for feature in features)
    ):
        raise ValueError(
            f"{FEATURES_PATH} must contain a non-empty selected_features list"
        )
    return features


def load_split(name: str, features: list[str]) -> pd.DataFrame:
    path = DATA_DIR / f"{name}_scaled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} split: {path}")
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    required = {TICKER_COL, TARGET_COL, *features}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} split is missing columns: {sorted(missing)}")
    return frame.loc[frame[TICKER_COL] != "SPY"].copy()


def new_model(params: dict[str, int | float | str]) -> XGBRegressor:
    return XGBRegressor(**params)


def validation_scores(
    actual: pd.Series,
    predicted: np.ndarray,
) -> tuple[float, float]:
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    return rmse, mae


def calculate_metrics(
    predictions: pd.DataFrame,
    split: str,
    model_name: str,
) -> dict[str, float | int | str]:
    actual = predictions["y_true"]
    predicted = predictions["y_pred"]
    rmse, mae = validation_scores(actual, predicted)

    daily_ic_values: list[float] = []
    for _, group in predictions.groupby("date", sort=False):
        if group["y_pred"].nunique() < 2 or group["y_true"].nunique() < 2:
            continue
        correlation = group["y_pred"].corr(group["y_true"], method="spearman")
        if pd.notna(correlation):
            daily_ic_values.append(float(correlation))
    daily_ic = pd.Series(daily_ic_values, dtype=float)
    ic_mean = float(daily_ic.mean()) if not daily_ic.empty else float("nan")
    ic_std = float(daily_ic.std(ddof=1)) if len(daily_ic) > 1 else float("nan")
    ic_ratio = (
        float(ic_mean / ic_std)
        if np.isfinite(ic_mean) and np.isfinite(ic_std) and ic_std != 0
        else float("nan")
    )

    return {
        "split": split,
        "model": model_name,
        "rows": int(len(predictions)),
        "rmse": rmse,
        "mae": mae,
        "directional_accuracy": float(
            np.mean(np.sign(actual.to_numpy()) == np.sign(predicted.to_numpy()))
        ),
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_mean_std_ratio": ic_ratio,
        "ic_dates": int(len(daily_ic)),
    }


def make_prediction_frame(
    frame: pd.DataFrame,
    predicted: np.ndarray,
) -> pd.DataFrame:
    result = pd.DataFrame({
        "date": frame.index,
        "ticker": frame[TICKER_COL].to_numpy(),
        "y_true": frame[TARGET_COL].to_numpy(),
        "y_pred": predicted,
    })
    return result


def main() -> None:
    features = load_features()
    train = load_split("train", features)
    val = load_split("val", features)
    test = load_split("test", features)

    print("ROWS AFTER EXCLUDING SPY")
    print(f"  Train: {len(train)} (used for fitting)")
    print(f"  Val  : {len(val)} (used for tuning/early stopping and validation metrics)")
    print(f"  Test : {len(test)} (held out for final evaluation only)")
    print("DATA USE")
    print(f"  Fitting rows: train only ({len(train)})")
    print(f"  Tuning rows: train ({len(train)}) for fitting; val ({len(val)}) for "
          "early stopping and RMSE selection")
    print(f"  Final evaluation rows: val ({len(val)}) and test ({len(test)})")
    print(f"  Selected features loaded from JSON: {len(features)}")

    grid_rows: list[dict[str, int | float]] = []
    best_params: dict[str, int | float] | None = None
    best_rmse = float("inf")
    best_n_estimators = 0

    for max_depth, learning_rate, min_child_weight in itertools.product(
        [3, 4, 5],
        [0.01, 0.03, 0.05],
        [5, 10],
    ):
        trial_params: dict[str, int | float | str] = {
            **BASE_PARAMS,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_weight": min_child_weight,
        }
        model = new_model(trial_params)
        model.fit(
            train[features],
            train[TARGET_COL],
            eval_set=[(val[features], val[TARGET_COL])],
            verbose=False,
        )
        trial_best_iteration = int(model.best_iteration)
        trial_n_estimators = trial_best_iteration + 1
        trial_predictions = model.predict(
            val[features], iteration_range=(0, trial_n_estimators)
        )
        trial_rmse, trial_mae = validation_scores(
            val[TARGET_COL], trial_predictions
        )
        grid_rows.append({
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_weight": min_child_weight,
            "best_iteration": trial_best_iteration,
            "best_n_estimators": trial_n_estimators,
            "validation_rmse": trial_rmse,
            "validation_mae": trial_mae,
        })
        if trial_rmse < best_rmse:
            best_rmse = trial_rmse
            best_params = {
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "min_child_weight": min_child_weight,
            }
            best_n_estimators = trial_n_estimators

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tuning = pd.DataFrame(grid_rows).sort_values(
        ["validation_rmse", "max_depth", "learning_rate", "min_child_weight"]
    )
    tuning.to_csv(REPORT_DIR / "xgb_tuning.csv", index=False)
    if best_params is None:
        raise RuntimeError("XGBoost tuning did not produce a best parameter set")

    final_params: dict[str, int | float | str] = {
        **BASE_PARAMS,
        **best_params,
        "n_estimators": best_n_estimators,
    }
    final_params.pop("early_stopping_rounds")
    model = new_model(final_params)
    model.fit(train[features], train[TARGET_COL], verbose=False)

    model_path = MODEL_DIR / "xgb_model.joblib"
    joblib.dump(model, model_path)
    with (REPORT_DIR / "xgb_best_params.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                **best_params,
                "n_estimators": best_n_estimators,
                "best_iteration": best_n_estimators - 1,
                "validation_rmse": best_rmse,
                "random_state": RANDOM_STATE,
                "selected_features": features,
            },
            file,
            indent=2,
        )
        file.write("\n")

    val_predictions = make_prediction_frame(
        val,
        model.predict(val[features]),
    )
    val_predictions.to_csv(PREDICTION_DIR / "xgb_val.csv", index=False)
    metrics = [
        calculate_metrics(val_predictions, "val", "XGBoost"),
    ]

    train_mean = float(train[TARGET_COL].mean())
    val_baseline = make_prediction_frame(
        val,
        np.full(len(val), train_mean, dtype=float),
    )
    metrics.append(calculate_metrics(val_baseline, "val", "Naive baseline (train mean)"))

    print("\nBEST VALIDATION PARAMETERS")
    print(json.dumps({
        **best_params,
        "n_estimators": best_n_estimators,
        "validation_rmse": best_rmse,
    }, indent=2))
    print("\nVALIDATION METRICS")
    print(pd.DataFrame(metrics).to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    # Test predictions and metrics are intentionally evaluated once, after all
    # tuning, parameter selection, and final model fitting are complete.
    test_predictions = make_prediction_frame(
        test,
        model.predict(test[features]),
    )
    test_predictions.to_csv(PREDICTION_DIR / "xgb_test.csv", index=False)
    metrics.extend([
        calculate_metrics(test_predictions, "test", "XGBoost"),
    ])
    test_baseline = make_prediction_frame(
        test,
        np.full(len(test), train_mean, dtype=float),
    )
    metrics.append(
        calculate_metrics(test_baseline, "test", "Naive baseline (train mean)")
    )
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(REPORT_DIR / "xgb_metrics.csv", index=False)

    print("\nFINAL VALIDATION AND TEST METRICS")
    print(metrics_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved model: {model_path}")
    print(f"Saved tuning results: {REPORT_DIR / 'xgb_tuning.csv'}")
    print(f"Saved best parameters: {REPORT_DIR / 'xgb_best_params.json'}")
    print(f"Saved predictions: {PREDICTION_DIR / 'xgb_val.csv'}")
    print(f"Saved predictions: {PREDICTION_DIR / 'xgb_test.csv'}")
    print(f"Saved metrics: {REPORT_DIR / 'xgb_metrics.csv'}")


if __name__ == "__main__":
    main()
