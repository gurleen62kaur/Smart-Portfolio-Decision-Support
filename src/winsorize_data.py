
from pathlib import Path
import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Read existing raw-data splits
train = pd.read_csv(
    DATA_DIR / "train.csv",
    header=[0, 1], index_col=0, parse_dates=True
)
validation = pd.read_csv(
    DATA_DIR / "validation.csv",
    header=[0, 1], index_col=0, parse_dates=True
)
test = pd.read_csv(
    DATA_DIR / "test.csv",
    header=[0, 1], index_col=0, parse_dates=True
)

# Calculate thresholds using TRAIN data only
lower_limits = train.quantile(0.01)
upper_limits = train.quantile(0.99)

# Apply the same thresholds to every split
def winsorize(data):
    return data.clip(
        lower=lower_limits,
        upper=upper_limits,
        axis=1
    )

train_w = winsorize(train)
validation_w = winsorize(validation)
test_w = winsorize(test)

# Save separate files; originals remain unchanged
train_w.to_csv(DATA_DIR / "train_winsorized.csv")
validation_w.to_csv(DATA_DIR / "validation_winsorized.csv")
test_w.to_csv(DATA_DIR / "test_winsorized.csv")

# Report how many values changed
print("Winsorization complete.")
print("Train values clipped:", (train != train_w).sum().sum())
print("Validation values clipped:", (validation != validation_w).sum().sum())
print("Test values clipped:", (test != test_w).sum().sum())

print("\nSaved files:")
print("train_winsorized.csv")
print("validation_winsorized.csv")
print("test_winsorized.csv")
