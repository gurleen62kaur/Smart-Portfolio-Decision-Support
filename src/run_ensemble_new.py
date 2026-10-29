"""Build and evaluate validation-weighted XGBoost/LSTM ensembles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
PREDICTION_DIR = PROJECT_DIR / "data" / "predictions"
SCALED_DIR = PROJECT_DIR / "data" / "processed" / "long"
ENSEMBLE_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
KEY_COLUMNS = ["Date", "Ticker"]
Y_TRUE_ATOL = 1e-8
Y_TRUE_RTOL = 1e-6


def _column_map(frame: pd.DataFrame, path: Path) -> dict[str, str]:
    normalized = {str(column).strip().lower(): column for column in frame.columns}
    aliases = {
        "Date": ("date",),
        "Ticker": ("ticker",),
        "y_true": ("y_true",),
        "y_pred": ("y_pred",),
    }
    mapped: dict[str, str] = {}
    for required, candidates in aliases.items():
        match = next((normalized[name] for name in candidates if name in normalized), None)
        if match is None:
            raise ValueError(
                f"{path} is missing {required!r}; found columns {list(frame.columns)}"
            )
        mapped[required] = match
    return mapped


def _load_predictions(model: str, split: str) -> pd.DataFrame:
    path = PREDICTION_DIR / f"{model}_{split}_new.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required {model} {split} predictions: {path}. "
            "Run the matching *_new.ipynb prediction cell first."
        )

    raw = pd.read_csv(path)
    columns = _column_map(raw, path)
    data = raw.rename(columns={value: key for key, value in columns.items()})
    data = data[["Date", "Ticker", "y_true", "y_pred"]].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="raise").dt.normalize()
    data["Ticker"] = data["Ticker"].astype(str)
    data["y_true"] = pd.to_numeric(data["y_true"], errors="raise")
    data["y_pred"] = pd.to_numeric(data["y_pred"], errors="raise")
    data["Split"] = split

    split_column = next(
        (column for column in raw.columns if str(column).strip().lower() == "split"),
        None,
    )
    if split_column is not None:
        declared_splits = raw[split_column].astype(str).str.strip().str.lower()
        if not declared_splits.eq(split).all():
            raise ValueError(f"{path} contains a Split value other than {split!r}")

    if data.duplicated(KEY_COLUMNS).any():
        duplicates = data.loc[data.duplicated(KEY_COLUMNS, keep=False), KEY_COLUMNS]
        raise ValueError(f"{path} has duplicate prediction keys:\n{duplicates.head()}")
    values = data[["y_true", "y_pred"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains NaN or infinite targets/predictions")
    return data


def _load_split_truth(split: str) -> tuple[pd.DataFrame, dict[tuple[pd.Timestamp, str], int]]:
    path = SCALED_DIR / f"{split}_scaled_new.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing scaled {split} split: {path}")
    original = pd.read_csv(path, index_col=0, parse_dates=True)
    required = {"ticker", "target"}
    if not required.issubset(original.columns):
        raise ValueError(f"{path} must contain columns {sorted(required)}")
    original.index = pd.to_datetime(original.index, errors="raise").normalize()
    original["ticker"] = original["ticker"].astype(str)
    original_non_benchmark = original.loc[original["ticker"] != "SPY"]
    truth = original_non_benchmark.reset_index().rename(
        columns={"ticker": "Ticker", "target": "y_true"}
    )
    truth = truth.rename(columns={truth.columns[0]: "Date"})
    truth["Date"] = pd.to_datetime(truth["Date"]).dt.normalize()
    truth = truth[["Date", "Ticker", "y_true"]]
    if truth.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{path} has duplicate (Date, Ticker) rows")
    if not np.isfinite(truth["y_true"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains non-finite targets")

    row_indices: dict[tuple[pd.Timestamp, str], int] = {}
    for row_idx, (date, ticker) in enumerate(zip(original.index, original["ticker"])):
        if ticker != "SPY":
            key = (pd.Timestamp(date), ticker)
            if key in row_indices:
                raise ValueError(f"{path} has duplicate row index key {key}")
            row_indices[key] = row_idx
    return truth, row_indices


def _keys(frame: pd.DataFrame) -> set[tuple[pd.Timestamp, str]]:
    return set(zip(frame["Date"], frame["Ticker"]))


def _check_targets(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    model: str,
    split: str,
) -> None:
    checked = predictions.merge(
        truth,
        on=KEY_COLUMNS,
        how="left",
        suffixes=("_prediction", "_source"),
        validate="one_to_one",
        indicator=True,
    )
    missing = checked["_merge"] != "both"
    if missing.any():
        raise ValueError(
            f"{model} {split} predictions contain keys absent from the scaled split: "
            f"{checked.loc[missing, KEY_COLUMNS].head().to_dict('records')}"
        )
    close = np.isclose(
        checked["y_true_prediction"].to_numpy(dtype=float),
        checked["y_true_source"].to_numpy(dtype=float),
        rtol=Y_TRUE_RTOL,
        atol=Y_TRUE_ATOL,
    )
    if not close.all():
        bad = checked.loc[~close, KEY_COLUMNS + ["y_true_prediction", "y_true_source"]]
        raise ValueError(
            f"{model} {split} y_true differs from the scaled data "
            f"(tolerance rtol={Y_TRUE_RTOL}, atol={Y_TRUE_ATOL}):\n{bad.head()}"
        )


def _pair_split(
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[pd.Timestamp, str], int]]:
    truth, row_indices = _load_split_truth(split)
    xgb = _load_predictions("xgb", split)
    lstm = _load_predictions("lstm", split)
    _check_targets(xgb, truth, "XGBoost", split)
    _check_targets(lstm, truth, "LSTM", split)

    truth_keys = _keys(truth)
    xgb_keys = _keys(xgb)
    lstm_keys = _keys(lstm)
    if split in ("val", "test"):
        if xgb_keys != truth_keys or lstm_keys != truth_keys:
            raise ValueError(
                f"{split} predictions must cover the complete non-SPY scaled split; "
                f"source={len(truth_keys)}, xgb={len(xgb_keys)}, lstm={len(lstm_keys)}"
            )
    else:
        if xgb_keys != truth_keys:
            raise ValueError(
                f"Train XGBoost predictions must cover all non-SPY rows; "
                f"source={len(truth_keys)}, xgb={len(xgb_keys)}"
            )
        if not lstm_keys or not lstm_keys.issubset(truth_keys):
            raise ValueError("Train LSTM prediction keys must be a non-empty subset of train")
        if len(lstm_keys) < len(truth_keys):
            print(
                f"Note: train LSTM predictions cover {len(lstm_keys):,} of "
                f"{len(truth_keys):,} rows because initial sequence windows are incomplete. "
                "Train metrics use the XGBoost/LSTM key intersection."
            )

    common = xgb.merge(
        lstm,
        on=KEY_COLUMNS,
        how="inner",
        suffixes=("_xgb", "_lstm"),
        validate="one_to_one",
    )
    if split in ("val", "test") and len(common) != len(truth):
        raise ValueError(f"{split} prediction alignment did not produce all source rows")

    xgb_targets = common["y_true_xgb"].to_numpy(dtype=float)
    lstm_targets = common["y_true_lstm"].to_numpy(dtype=float)
    if not np.isclose(
        xgb_targets, lstm_targets, rtol=Y_TRUE_RTOL, atol=Y_TRUE_ATOL
    ).all():
        bad = common.loc[
            ~np.isclose(xgb_targets, lstm_targets, rtol=Y_TRUE_RTOL, atol=Y_TRUE_ATOL),
            KEY_COLUMNS + ["y_true_xgb", "y_true_lstm"],
        ]
        raise ValueError(f"{split} XGBoost/LSTM y_true values do not align:\n{bad.head()}")

    common = common.merge(
        truth,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    common["Split"] = split
    return common, truth, row_indices


def _fit_validation_weight(validation: pd.DataFrame) -> float:
    """Return the constrained XGBoost weight minimizing validation MSE."""
    xgb_pred = validation["y_pred_xgb"].to_numpy(dtype=float)
    lstm_pred = validation["y_pred_lstm"].to_numpy(dtype=float)
    actual = validation["y_true"].to_numpy(dtype=float)
    difference = xgb_pred - lstm_pred
    denominator = float(np.dot(difference, difference))
    if denominator <= np.finfo(float).eps:
        print("Warning: validation predictions are indistinguishable; using equal weights.")
        return 0.5
    weight = float(np.dot(actual - lstm_pred, difference) / denominator)
    return float(np.clip(weight, 0.0, 1.0))


def _mean_ic(frame: pd.DataFrame, prediction_column: str) -> float:
    daily_values: list[float] = []
    for _, group in frame.groupby("Date", sort=True):
        actual = group["y_true"]
        predicted = group[prediction_column]
        if actual.nunique() < 2 or predicted.nunique() < 2:
            continue
        correlation = actual.corr(predicted, method="spearman")
        if pd.notna(correlation):
            daily_values.append(float(correlation))
    return float(np.mean(daily_values)) if daily_values else float("nan")


def _metrics_row(
    split: str,
    model: str,
    frame: pd.DataFrame,
    prediction_column: str,
    xgb_weight: float | None = None,
) -> dict[str, object]:
    actual = frame["y_true"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    row: dict[str, object] = {
        "Split": split,
        "Model": model,
        "Rows": len(frame),
        "RMSE": float(np.sqrt(np.mean(np.square(actual - predicted)))),
        "MAE": float(np.mean(np.abs(actual - predicted))),
        "Directional_Accuracy_Pct": float(
            100.0 * np.mean(np.sign(actual) == np.sign(predicted))
        ),
        "Mean_IC": _mean_ic(frame, prediction_column),
        "XGB_Weight": np.nan,
        "LSTM_Weight": np.nan,
    }
    if xgb_weight is not None:
        row["XGB_Weight"] = xgb_weight
        row["LSTM_Weight"] = 1.0 - xgb_weight
    return row


def main() -> None:
    splits: dict[str, pd.DataFrame] = {}
    truths: dict[str, pd.DataFrame] = {}
    row_indices: dict[str, dict[tuple[pd.Timestamp, str], int]] = {}
    for split in ("train", "val", "test"):
        splits[split], truths[split], row_indices[split] = _pair_split(split)

    xgb_weight = _fit_validation_weight(splits["val"])
    print(
        f"Validation-fitted optimal weights: XGBoost={xgb_weight:.6f}, "
        f"LSTM={1.0 - xgb_weight:.6f}"
    )

    metrics: list[dict[str, object]] = []
    for split in ("train", "val", "test"):
        paired = splits[split].copy()
        paired["y_pred_equal"] = 0.5 * paired["y_pred_xgb"] + 0.5 * paired["y_pred_lstm"]
        paired["y_pred_opt"] = (
            xgb_weight * paired["y_pred_xgb"]
            + (1.0 - xgb_weight) * paired["y_pred_lstm"]
        )
        paired["y_pred_baseline"] = float(
            truths["train"]["y_true"].mean()
        )

        for model, column in (
            ("XGBoost", "y_pred_xgb"),
            ("LSTM", "y_pred_lstm"),
            ("Naive Baseline (train mean)", "y_pred_baseline"),
            ("Equal-Weight Ensemble", "y_pred_equal"),
            ("Optimal-Weight Ensemble", "y_pred_opt"),
        ):
            model_frame = paired[["Date", "y_true", column]].rename(
                columns={column: "metric_prediction"}
            )
            metrics.append(
                _metrics_row(
                    split,
                    model,
                    model_frame,
                    "metric_prediction",
                    0.5 if model == "Equal-Weight Ensemble" else (
                        xgb_weight if model == "Optimal-Weight Ensemble" else None
                    ),
                )
            )

        output = paired[KEY_COLUMNS + ["Split", "y_true", "y_pred_equal", "y_pred_opt"]].copy()
        output["row_idx"] = [
            row_indices[split][(pd.Timestamp(date), ticker)]
            for date, ticker in zip(output["Date"], output["Ticker"])
        ]
        output = output[
            ["Date", "Ticker", "Split", "y_true", "y_pred_equal", "y_pred_opt", "row_idx"]
        ].sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
        output_path = ENSEMBLE_DIR / f"ensemble_{split}_new.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_path, index=False)
        print(f"Wrote {output_path.relative_to(PROJECT_DIR)} ({len(output):,} rows)")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_frame = pd.DataFrame(metrics)
    metrics_path = REPORT_DIR / "ensemble_metrics_new.csv"
    metrics_frame.to_csv(metrics_path, index=False)
    print(f"Wrote {metrics_path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
