from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def load_data(filename):
    return pd.read_csv(
        DATA_DIR / filename,
        header=[0, 1],
        index_col=0,
        parse_dates=True
    )

train = load_data("train.csv")
validation = load_data("validation.csv")
test = load_data("test.csv")

# Use closing prices to calculate daily percentage returns.
# Include the previous period's close so returns at split boundaries
# can be calculated correctly.
all_data = pd.concat([train, validation, test]).sort_index()
close = all_data.xs("Close", axis=1, level="Price")

returns = close.pct_change(fill_method=None)

# Thresholds are based ONLY on training-period returns.
train_returns = returns.loc[train.index]
lower = train_returns.quantile(0.01)
upper = train_returns.quantile(0.99)

rows = []

for ticker in close.columns:
    series = returns[ticker].dropna()
    outside = series[(series < lower[ticker]) | (series > upper[ticker])]

    rows.append({
        "Ticker": ticker,
        "Training_1st_percentile_return": lower[ticker],
        "Training_99th_percentile_return": upper[ticker],
        "All_period_returns_outside_thresholds": len(outside),
        "Largest_daily_return": series.max(),
        "Smallest_daily_return": series.min(),
    })

report = pd.DataFrame(rows)
report.to_csv(REPORT_DIR / "return_outlier_analysis.csv", index=False)

print("RETURN OUTLIER ANALYSIS COMPLETE")
print(f"Tickers analyzed: {len(close.columns)}")
print(f"Report saved to: {REPORT_DIR / 'return_outlier_analysis.csv'}")
print("\nTickers with the most returns outside training thresholds:")
print(
    report.sort_values(
        "All_period_returns_outside_thresholds",
        ascending=False
    ).head(10).to_string(index=False)
)
print("\nNo data has been modified.")