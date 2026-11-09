"""Winsorize new splits using legacy train-only 1st/99th percentiles."""
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
FEATURES_EXCLUDED = {"ticker", "target"}

def main() -> None:
    train = pd.read_csv(DATA_DIR / "train_long_new.csv", index_col=0, parse_dates=True)
    val = pd.read_csv(DATA_DIR / "val_long_new.csv", index_col=0, parse_dates=True)
    test = pd.read_csv(DATA_DIR / "test_long_new.csv", index_col=0, parse_dates=True)
    feature_cols = [c for c in train.columns if c not in FEATURES_EXCLUDED]
    lower, upper = train[feature_cols].quantile(0.01), train[feature_cols].quantile(0.99)
    target_lower, target_upper = float(train.target.quantile(0.01)), float(train.target.quantile(0.99))
    for name, frame in [("train", train), ("val", val), ("test", test)]:
        out = frame.copy()
        out[feature_cols] = out[feature_cols].clip(lower=lower, upper=upper, axis=1)
        if name == "train":
            out["target"] = out.target.clip(lower=target_lower, upper=target_upper)
        out.to_csv(DATA_DIR / f"{name}_winsorized_new.csv")
        print(f"{name}: winsorized rows={len(out):,}; target clipped only for train")
    print("Feature bounds fitted on train only; validation and test targets left unchanged.")

if __name__ == "__main__":
    main()
