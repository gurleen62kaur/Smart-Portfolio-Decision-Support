"""
winsorize_features.py
---------------------
Clips engineered features and the target at percentiles fitted on TRAIN only.

Rules
-----
- Features  : clip at train 1st/99th percentile ΓåÆ applied to train, val, test.
- Target     : clip at train 1st/99th percentile ΓåÆ applied to TRAIN ONLY.
               Val and test targets are left unclipped (we want to evaluate
               on true out-of-sample returns, including tail events).

Reads  : data/processed/train_long.csv, val_long.csv, test_long.csv
Writes : data/processed/train_winsorized.csv, val_winsorized.csv,
         test_winsorized.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / "data" / "processed"

# ΓöÇΓöÇ Load long-format splits ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(
        DATA_DIR / f"{name}_long.csv",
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
print(f"Feature columns : {len(FEATURE_COLS)}")

# ΓöÇΓöÇ Fit percentiles on TRAIN only ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
feat_lower = train[FEATURE_COLS].quantile(0.01)
feat_upper = train[FEATURE_COLS].quantile(0.99)

tgt_lower = float(train[TARGET_COL].quantile(0.01))
tgt_upper = float(train[TARGET_COL].quantile(0.99))

print("\n" + "=" * 60)
print("TRAIN PERCENTILES (fitted on train only)")
print("=" * 60)
print(f"\nTarget  1st pct : {tgt_lower:.6f}")
print(f"Target 99th pct : {tgt_upper:.6f}")
print("\nFeature percentile summary (1st / 99th):")
summary = pd.DataFrame({"lower_1pct": feat_lower, "upper_99pct": feat_upper})
print(summary.to_string())

# ΓöÇΓöÇ Clip helper ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
def clip_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[FEATURE_COLS] = out[FEATURE_COLS].clip(
        lower=feat_lower, upper=feat_upper, axis=1
    )
    return out

# ΓöÇΓöÇ Apply winsorization ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
train_w = clip_features(train)
val_w   = clip_features(val)
test_w  = clip_features(test)

# Clip target on train only
train_w[TARGET_COL] = train_w[TARGET_COL].clip(lower=tgt_lower, upper=tgt_upper)
# val/test targets are intentionally left unclipped

# ΓöÇΓöÇ Report how many values changed ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("CLIPPED VALUE COUNTS")
print("=" * 60)

for name, orig, winz in [("Train", train, train_w),
                          ("Val",   val,   val_w),
                          ("Test",  test,  test_w)]:
    feat_clipped = int((orig[FEATURE_COLS] != winz[FEATURE_COLS]).sum().sum())
    tgt_clipped  = int((orig[TARGET_COL]   != winz[TARGET_COL]).sum())
    print(f"\n{name}")
    print(f"  Feature values clipped : {feat_clipped}")
    print(f"  Target values clipped  : {tgt_clipped}"
          + ("" if name == "Train" else "  (not clipped by design)"))

# ΓöÇΓöÇ Sanity checks ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("SANITY CHECKS")
print("=" * 60)

for name, df in [("Train", train_w), ("Val", val_w), ("Test", test_w)]:
    nulls = int(df.isna().sum().sum())
    infs  = int(np.isinf(df.select_dtypes("number").to_numpy()).sum())
    print(f"{name}  nulls={nulls}  infs={infs}  shape={df.shape}")

# Verify features are within bounds on all splits
for name, df in [("Train", train_w), ("Val", val_w), ("Test", test_w)]:
    over  = int((df[FEATURE_COLS] > feat_upper).sum().sum())
    under = int((df[FEATURE_COLS] < feat_lower).sum().sum())
    print(f"{name}  feature values above 99th pct: {over}  "
          f"below 1st pct: {under}")

# Verify train target is within bounds; val/test should have some tail values
train_tgt_over  = int((train_w[TARGET_COL] > tgt_upper).sum())
train_tgt_under = int((train_w[TARGET_COL] < tgt_lower).sum())
print(f"\nTrain target values outside bounds after clipping : "
      f"{train_tgt_over + train_tgt_under}  (expected 0)")
print(f"Val   target values outside train bounds (unclipped): "
      f"{int(((val_w[TARGET_COL] > tgt_upper) | (val_w[TARGET_COL] < tgt_lower)).sum())}")
print(f"Test  target values outside train bounds (unclipped): "
      f"{int(((test_w[TARGET_COL] > tgt_upper) | (test_w[TARGET_COL] < tgt_lower)).sum())}")

# ΓöÇΓöÇ Save ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
train_w.to_csv(DATA_DIR / "train_winsorized.csv")
val_w.to_csv(DATA_DIR   / "val_winsorized.csv")
test_w.to_csv(DATA_DIR  / "test_winsorized.csv")

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)
print(f"train_winsorized.csv  {train_w.shape}")
print(f"val_winsorized.csv    {val_w.shape}")
print(f"test_winsorized.csv   {test_w.shape}")
print("\nWINSORIZATION COMPLETE")
