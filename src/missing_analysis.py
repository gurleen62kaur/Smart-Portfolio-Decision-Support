

import pandas as pd

file_path = "data/raw/stock_data.csv"

# Read the three-header-row CSV produced by yfinance
data = pd.read_csv(
    file_path,
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True
)

print("Dataset shape:", data.shape)
print("Date range:", data.index.min(), "to", data.index.max())

# Check missing values in every individual column
print("\nMissing values by field and ticker:")
print(data.isna().sum().to_string())

# Calculate missingness separately for each ticker
report = []

tickers = data.columns.get_level_values(1).unique()

for ticker in tickers:
    stock_data = data.xs(ticker, axis=1, level=1)

    missing_count = int(stock_data.isna().sum().sum())
    total_values = stock_data.size
    missing_percent = (missing_count / total_values) * 100

    report.append({
        "Ticker": ticker,
        "Missing_Values": missing_count,
        "Total_Values": total_values,
        "Missing_Percent": round(missing_percent, 2)
    })

report_df = pd.DataFrame(report).sort_values("Ticker")

print("\nMissing-value report by ticker:")
print(report_df.to_string(index=False))

# Apply the project's rule: flag stocks with more than 5% missing
flagged = report_df[report_df["Missing_Percent"] > 5]

print("\nStocks with more than 5% missing:")
if flagged.empty:
    print("None")
else:
    print(flagged.to_string(index=False))

report_df.to_csv("reports/missing_value_report.csv", index=False)
print("\nReport saved to reports/missing_value_report.csv")
