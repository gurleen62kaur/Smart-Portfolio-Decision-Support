"""Select and compare XGBoost feature sets without using the test split.

The correlation filter processes features in descending absolute training-target
correlation order. When a feature is correlated above the threshold with an
already-kept feature, it is dropped in favor of that higher-target-correlation
partner.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "long"
REPORT_DIR = PROJECT_DIR / "reports"
TARGET_COL = "target"
TICKER_COL = "ticker"
CORRELATION_THRESHOLD = 0.9
TOP_FEATURE_COUNT = 10
RANDOM_STATE = 42

MODEL_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 4,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "early_stopping_rounds": 50,
    "importance_type": "gain",
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
}


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}_scaled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} split: {path}")
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    required = {TICKER_COL, TARGET_COL}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} split is missing required columns: {sorted(missing)}")
    return frame.loc[frame[TICKER_COL] != "SPY"].copy()


def create_model() -> XGBRegressor:
    return XGBRegressor(**MODEL_PARAMS)


def fit_model(
    features: list[str],
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> XGBRegressor:
    model = create_model()
    model.fit(
        train[features],
        train[TARGET_COL],
        eval_set=[(val[features], val[TARGET_COL])],
        verbose=False,
    )
    return model


def score_predictions(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "validation_rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "validation_mae": float(mean_absolute_error(actual, predicted)),
        "validation_directional_accuracy": float(
            np.mean(np.sign(actual.to_numpy()) == np.sign(predicted))
        ),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    feature_cols = [
        col for col in train.columns if col not in (TICKER_COL, TARGET_COL)
    ]
    if len(feature_cols) != 14:
        raise ValueError(f"Expected 14 input features, found {len(feature_cols)}")
    if set(feature_cols) - set(val.columns):
        raise ValueError("Validation split is missing training feature columns")

    print("ROWS AFTER EXCLUDING SPY")
    print(f"  Train: {len(train)} (used for fitting and correlation analysis)")
    print(f"  Val  : {len(val)} (used only for early stopping and comparison)")
    print(f"  Test : {len(test)} (excluded from all decisions and metrics)")
    print("FIT/SELECTION SCOPE")
    print(f"  Model fitting rows: train only ({len(train)})")
    print(f"  Correlations and XGBoost ranking rows: train only ({len(train)})")
    print(f"  Early stopping and comparison rows: val only ({len(val)})")
    print("  Test rows are loaded only to exclude SPY and report the remaining row count.")

    train_corr = train[feature_cols].corr()
    target_corr = train[feature_cols].corrwith(train[TARGET_COL]).abs()
    priority = sorted(
        feature_cols,
        key=lambda feature: (-float(target_corr[feature]), feature_cols.index(feature)),
    )

    kept_features: list[str] = []
    dropped_rows: list[dict[str, float | str]] = []
    for feature in priority:
        correlated_partners = [
            kept
            for kept in kept_features
            if abs(float(train_corr.loc[feature, kept])) > CORRELATION_THRESHOLD
        ]
        if not correlated_partners:
            kept_features.append(feature)
            continue

        partner = max(
            correlated_partners,
            key=lambda kept: abs(float(train_corr.loc[feature, kept])),
        )
        dropped_rows.append({
            "dropped_feature": feature,
            "correlated_partner_kept": partner,
            "absolute_pair_correlation": abs(float(train_corr.loc[feature, partner])),
            "dropped_abs_target_correlation": float(target_corr[feature]),
            "kept_abs_target_correlation": float(target_corr[partner]),
        })

    dropped = pd.DataFrame(
        dropped_rows,
        columns=[
            "dropped_feature",
            "correlated_partner_kept",
            "absolute_pair_correlation",
            "dropped_abs_target_correlation",
            "kept_abs_target_correlation",
        ],
    )
    dropped.to_csv(REPORT_DIR / "dropped_correlated_features.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(train_corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feature_cols)), labels=feature_cols, rotation=70, ha="right")
    ax.set_yticks(range(len(feature_cols)), labels=feature_cols)
    ax.set_title("Training Feature Correlations (SPY Excluded)")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    importance_model = fit_model(kept_features, train, val)
    importance = pd.Series(
        importance_model.feature_importances_,
        index=kept_features,
        name="gain_importance",
    )
    ranking = (
        importance.rename_axis("feature")
        .reset_index()
        .sort_values(["gain_importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.to_csv(REPORT_DIR / "feature_importance_ranking.csv", index=False)

    selected_features = ranking["feature"].head(
        min(TOP_FEATURE_COUNT, len(ranking))
    ).tolist()
    if len(selected_features) < 8:
        raise ValueError(
            "Fewer than 8 features remain after correlation filtering; "
            "cannot satisfy the requested top-8-to-10 selection."
        )

    fig_height = max(5, 0.38 * len(ranking))
    fig, ax = plt.subplots(figsize=(10, fig_height))
    plot_ranking = ranking.sort_values("gain_importance", ascending=True)
    ax.barh(plot_ranking["feature"], plot_ranking["gain_importance"])
    ax.set_xlabel("XGBoost gain importance")
    ax.set_title("Training Feature Ranking After Correlation Filter")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    with (REPORT_DIR / "selected_features.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "selected_features": selected_features,
                "feature_count": len(selected_features),
                "correlation_threshold": CORRELATION_THRESHOLD,
                "correlation_rule": (
                    "Features are considered in descending absolute training-target "
                    "correlation. For each pair with absolute feature correlation "
                    "above 0.9, keep the feature with higher absolute training-target "
                    "correlation and drop the other."
                ),
                "importance": "XGBoost feature_importances_ with importance_type='gain'",
                "random_state": RANDOM_STATE,
            },
            file,
            indent=2,
        )
        file.write("\n")

    feature_sets = [
        ("All features", feature_cols),
        ("Post-correlation", kept_features),
        ("Selected top features", selected_features),
    ]
    rows: list[dict[str, float | int | str]] = []
    predictions_by_name: dict[str, np.ndarray] = {}
    for name, features in feature_sets:
        model = fit_model(features, train, val)
        predictions = model.predict(val[features])
        predictions_by_name[name] = predictions
        rows.append({
            "model": name,
            "feature_count": len(features),
            **score_predictions(val[TARGET_COL], predictions),
            "notes": "Fitted on train; validation used for early stopping and metrics.",
        })

    train_mean = float(train[TARGET_COL].mean())
    baseline_prediction = np.full(len(val), train_mean, dtype=float)
    rows.append({
        "model": "Naive baseline (train mean)",
        "feature_count": 0,
        **score_predictions(val[TARGET_COL], baseline_prediction),
        "notes": f"Constant prediction from train target mean ({train_mean:.10g}).",
    })
    rows.append({
        "model": "Directional accuracy reference (50%)",
        "feature_count": 0,
        "validation_rmse": np.nan,
        "validation_mae": np.nan,
        "validation_directional_accuracy": 0.5,
        "notes": "Reference rate only; not a fitted model.",
    })

    all_metrics = rows[0]
    selected_metrics = rows[2]
    equal_or_better = (
        selected_metrics["validation_rmse"] <= all_metrics["validation_rmse"]
        and selected_metrics["validation_mae"] <= all_metrics["validation_mae"]
        and selected_metrics["validation_directional_accuracy"]
        >= all_metrics["validation_directional_accuracy"]
    )
    for row in rows:
        row["selected_equal_or_better_than_all"] = equal_or_better
    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORT_DIR / "feature_selection_comparison.csv", index=False)

    print("\nDROPPED CORRELATED FEATURES")
    if dropped.empty:
        print("  None")
    else:
        print(dropped.to_string(index=False))
    print("\nSELECTED FEATURES (TOP 10 BY GAIN)")
    for rank, feature in enumerate(selected_features, start=1):
        print(f"  {rank}. {feature}")
    print("\nVALIDATION COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(
        "\nSelected set is equal or better than all features on RMSE, MAE, "
        f"and directional accuracy: {equal_or_better}"
    )
    print("\nSAVED REPORTS")
    for filename in (
        "feature_correlation_heatmap.png",
        "dropped_correlated_features.csv",
        "feature_importance_ranking.csv",
        "feature_importance.png",
        "selected_features.json",
        "feature_selection_comparison.csv",
    ):
        print(f"  {REPORT_DIR / filename}")


if __name__ == "__main__":
    main()
