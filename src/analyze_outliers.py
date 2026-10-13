from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load the chronologically split stock data
train = pd.read_csv(
   DATA_DIR / "train.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
)

validation = pd.read_csv(
    DATA_DIR / "validation.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
)

test = pd.read_csv(
    DATA_DIR / "test.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
)

# Calculate thresholds using TRAIN data only
lower = train.quantile(0.01)
upper = train.quantile(0.99)

results = []

for column in train.columns:
    train_values = train[column].dropna()
    validation_values = validation[column].dropna()
    test_values = test[column].dropna()

    low = lower[column]
    high = upper[column]

    results.append({
        "Ticker": column[0],
        "Field": column[1],
        "Train_1st_percentile": low,
        "Train_99th_percentile": high,
        "Train_values_below": int((train_values < low).sum()),
        "Train_values_above": int((train_values > high).sum()),
        "Validation_values_outside": int(
            ((validation_values < low) | (validation_values > high)).sum()
        ),
        "Test_values_outside": int(
            ((test_values < low) | (test_values > high)).sum()
        ),
    })

report = pd.DataFrame(results)

output_file = REPORT_DIR / "outlier_analysis.csv"
report.to_csv(output_file, index=False)

print("OUTLIER ANALYSIS COMPLETE")
print("-" * 40)
print(f"Training rows: {len(train)}")
print(f"Validation rows: {len(validation)}")
print(f"Test rows: {len(test)}")
print(f"Columns analyzed: {len(train.columns)}")
print(f"\nReport saved to: {output_file}")

print("\nColumns with the most values outside training thresholds:")
print(
    report.assign(
        Total_outside=lambda df:
            df["Validation_values_outside"] + df["Test_values_outside"]
    )
    .sort_values("Total_outside", ascending=False)
    .head(15)
    .to_string(index=False)
)

print("\nOriginal data files have NOT been modified.")