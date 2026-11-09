"""Select features on the new train split without fitting a model by default.

The --fit-model option reproduces the legacy XGBoost gain-ranking and validation
ablation. The default pipeline deliberately avoids model-training; it reuses the
legacy gain ranking while recomputing the 0.9 correlation filter on new train data.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "long"
REPORT_DIR = PROJECT_DIR / "reports"
TARGET_COL, TICKER_COL = "target", "ticker"
CORRELATION_THRESHOLD, TOP_FEATURE_COUNT, RANDOM_STATE = 0.9, 10, 42
MODEL_PARAMS = {"n_estimators": 1000, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "early_stopping_rounds": 50, "importance_type": "gain", "random_state": RANDOM_STATE, "n_jobs": 4}

def correlation_filter(train: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], pd.DataFrame, pd.Series]:
    corr = train[feature_cols].corr()
    target_corr = train[feature_cols].corrwith(train[TARGET_COL]).abs()
    priority = sorted(feature_cols, key=lambda f: (-float(target_corr[f]), feature_cols.index(f)))
    kept, drops = [], []
    for feature in priority:
        partners = [k for k in kept if abs(float(corr.loc[feature, k])) > CORRELATION_THRESHOLD]
        if not partners:
            kept.append(feature)
            continue
        partner = max(partners, key=lambda k: abs(float(corr.loc[feature, k])))
        drops.append({"dropped_feature": feature, "correlated_partner_kept": partner, "absolute_pair_correlation": abs(float(corr.loc[feature, partner])), "dropped_abs_target_correlation": float(target_corr[feature]), "kept_abs_target_correlation": float(target_corr[partner])})
    return kept, pd.DataFrame(drops), target_corr

def load(name: str) -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / f"{name}_scaled_new.csv", index_col=0, parse_dates=True)
    return frame.loc[frame[TICKER_COL] != "SPY"].copy()

def legacy_ranking(kept: list[str]) -> list[str]:
    path = REPORT_DIR / "feature_importance_ranking.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Legacy feature ranking required without model fitting: {path}")
    ranking = pd.read_csv(path)
    order = [str(x) for x in ranking.sort_values(["gain_importance", "feature"], ascending=[False, True]).feature if str(x) in kept]
    order.extend(feature for feature in kept if feature not in order)
    return order

def full_xgb_ranking(train: pd.DataFrame, val: pd.DataFrame, kept: list[str]) -> tuple[list[str], dict[str, float]]:
    from xgboost import XGBRegressor
    model = XGBRegressor(**MODEL_PARAMS)
    model.fit(train[kept], train[TARGET_COL], eval_set=[(val[kept], val[TARGET_COL])], verbose=False)
    importance = pd.Series(model.feature_importances_, index=kept)
    ranked = importance.rename_axis("feature").reset_index(name="gain_importance").sort_values(["gain_importance", "feature"], ascending=[False, True])
    return ranked.feature.tolist(), dict(zip(ranked.feature, ranked.gain_importance.astype(float)))

def evaluate_ablation(train: pd.DataFrame, val: pd.DataFrame, feature_sets: list[tuple[str, list[str]]]) -> list[dict[str, object]]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from xgboost import XGBRegressor
    rows = []
    for name, features in feature_sets:
        model = XGBRegressor(**MODEL_PARAMS)
        model.fit(train[features], train[TARGET_COL], eval_set=[(val[features], val[TARGET_COL])], verbose=False)
        pred = model.predict(val[features])
        rows.append({"feature_set": name, "feature_count": len(features), "validation_rmse": float(np.sqrt(mean_squared_error(val[TARGET_COL], pred))), "validation_mae": float(mean_absolute_error(val[TARGET_COL], pred)), "validation_directional_accuracy": float(np.mean(np.sign(val[TARGET_COL].to_numpy()) == np.sign(pred))), "model_fit": True, "notes": "Legacy XGBoost parameters; fit on train, validation metrics on val."})
    return rows

def main(fit_model: bool = False) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train, val = load("train"), load("val")
    feature_cols = [c for c in train.columns if c not in (TICKER_COL, TARGET_COL)]
    if len(feature_cols) != 14:
        raise ValueError(f"Expected 14 input features, found {len(feature_cols)}")
    kept, dropped, target_corr = correlation_filter(train, feature_cols)
    if fit_model:
        ranking_order, importance_map = full_xgb_ranking(train, val, kept)
        rows = evaluate_ablation(train, val, [("All features", feature_cols), ("Post-correlation", kept), ("Selected top features", ranking_order[:TOP_FEATURE_COUNT])])
        selection_method = "XGBoost gain importance refit on the new train split; validation used for ablation."
    else:
        ranking_order = legacy_ranking(kept)
        importance_map = {}
        rows = [{"feature_set": label, "feature_count": len(cols), "features": ";".join(cols), "validation_rmse": np.nan, "validation_mae": np.nan, "validation_directional_accuracy": np.nan, "model_fit": False, "notes": "Not run: model-training logic was explicitly excluded; metrics intentionally blank."} for label, cols in [("All features", feature_cols), ("Post-correlation", kept), ("Selected top features", ranking_order[:TOP_FEATURE_COUNT])]]
        selection_method = "New-train correlation filter; top-feature order carried forward from the existing legacy XGBoost gain-ranking report (not refit)."
    selected = ranking_order[:min(TOP_FEATURE_COUNT, len(ranking_order))]
    if len(selected) < 8:
        raise ValueError("Fewer than 8 features remain after correlation filtering")
    metadata = {"selected_features": selected, "feature_count": len(selected), "correlation_threshold": CORRELATION_THRESHOLD, "correlation_rule": "Features are considered in descending absolute training-target correlation. For each pair above 0.9 absolute feature correlation, keep the higher absolute target-correlation feature.", "importance": "XGBoost feature_importances_ with importance_type='gain'", "model_parameters": MODEL_PARAMS, "random_state": RANDOM_STATE, "selection_method": selection_method, "model_fit_executed": bool(fit_model)}
    out_json = REPORT_DIR / "selected_features_new.json"
    out_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    ablation = pd.DataFrame(rows)
    ablation.to_csv(REPORT_DIR / "feature_selection_ablation_new.csv", index=False)
    print(f"Selected {len(selected)} features; model fit executed={fit_model}")
    print("Features:", ", ".join(selected))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-model", action="store_true", help="Refit legacy XGBoost selector and ablations; this trains models")
    main(fit_model=parser.parse_args().fit_model)
