"""
scale_features.py
-----------------
Scales engineered features using StandardScaler fitted on TRAIN only.

Rules
-----
- Scaler   : fitted on train features only (never sees val/test).
- Features : z-score scaled for train, val, and test.
- Target   : NOT scaled (left as raw next-day return).

Reads  : data/processed/train_winsorized.csv
         data/processed/val_winsorized.csv
         data/processed/test_winsorized.csv
Writes : data/processed/long/train_scaled.csv
         data/processed/long/val_scaled.csv
         data/processed/long/test_scaled.csv
         data/processed/long/scaler.joblib
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
IN_DIR      = PROJECT_DIR / "data" / "processed"
OUT_DIR     = PROJECT_DIR / "data" / "processed" / "long"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ΓöÇΓöÇ Load winsorized splits ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(
        IN_DIR / f"{name}_winsorized.csv",
        index_col=0,
        parse_dates=True,
    )

train = load("train")
val   = load("val")
test  = load("test")

FEATURE_COLS = [c for c in train.columns if c not in ("ticker", "target")]
TARGET_COL   = "target"

print("=" * 60)
print("INPUT SHAPES")
print("=" * 60)
print(f"Train : {train.shape}")
print(f"Val   : {val.shape}")
print(f"Test  : {test.shape}")
print(f"Feature columns ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# ΓöÇΓöÇ Fit scaler on TRAIN features only ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
scaler = StandardScaler()
scaler.fit(train[FEATURE_COLS])

print("\n" + "=" * 60)
print("SCALER (fitted on train only)")
print("=" * 60)
stats = pd.DataFrame({
    "mean":  scaler.mean_,
    "std":   np.sqrt(scaler.var_),
}, index=FEATURE_COLS)
print(stats.to_string())

# ΓöÇΓöÇ Transform features ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
def apply_scaler(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[FEATURE_COLS] = scaler.transform(df[FEATURE_COLS])
    return out

train_s = apply_scaler(train)
val_s   = apply_scaler(val)
test_s  = apply_scaler(test)

# ΓöÇΓöÇ Sanity checks ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("SANITY CHECKS")
print("=" * 60)

for name, df in [("Train", train_s), ("Val", val_s), ("Test", test_s)]:
    nulls = int(df.isna().sum().sum())
    infs  = int(np.isinf(df.select_dtypes("number").to_numpy()).sum())
    print(f"{name}  shape={df.shape}  nulls={nulls}  infs={infs}")

# Train features should be ~N(0,1) after scaling
train_feat_mean = train_s[FEATURE_COLS].mean().abs().max()
train_feat_std  = train_s[FEATURE_COLS].std().max()
print(f"\nTrain feature mean (max abs) : {train_feat_mean:.6f}  (expected ~0)")
print(f"Train feature std  (max)     : {train_feat_std:.6f}  (expected ~1)")

# Target untouched ΓÇö compare to original
for name, orig, scaled in [("Train", train, train_s),
                            ("Val",   val,   val_s),
                            ("Test",  test,  test_s)]:
    target_unchanged = orig[TARGET_COL].equals(scaled[TARGET_COL])
    print(f"{name} target unchanged : {target_unchanged}")

# ΓöÇΓöÇ Save scaler ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
scaler_path = OUT_DIR / "scaler.joblib"
joblib.dump(scaler, scaler_path)
print(f"\nScaler saved ΓåÆ {scaler_path}")

# ΓöÇΓöÇ Save scaled CSVs ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
train_s.to_csv(OUT_DIR / "train_scaled.csv")
val_s.to_csv(OUT_DIR   / "val_scaled.csv")
test_s.to_csv(OUT_DIR  / "test_scaled.csv")

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)
print(f"train_scaled.csv  {train_s.shape}")
print(f"val_scaled.csv    {val_s.shape}")
print(f"test_scaled.csv   {test_s.shape}")
print(f"scaler.joblib")
print("\nSCALING COMPLETE")
