"""Scale new split features with a StandardScaler fitted only on train."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = DATA_DIR / "long"

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.read_csv(DATA_DIR / f"{name}_winsorized_new.csv", index_col=0, parse_dates=True) for name in ("train", "val", "test")}
    features = [c for c in frames["train"].columns if c not in ("ticker", "target")]
    if not np.isfinite(frames["train"][features].to_numpy(dtype=float)).all():
        raise ValueError("Train features contain non-finite values")
    scaler = StandardScaler().fit(frames["train"][features])
    for name, frame in frames.items():
        out = frame.copy()
        values = out[features].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} features contain non-finite values")
        out[features] = scaler.transform(out[features])
        out.to_csv(OUT_DIR / f"{name}_scaled_new.csv")
        if not frame.target.equals(out.target):
            raise AssertionError(f"{name} target changed during scaling")
        print(f"{name}: scaled rows={len(out):,}, features={len(features)}")
    joblib.dump(scaler, OUT_DIR / "scaler_new.joblib")

if __name__ == "__main__":
    main()
