
import numpy as np
import pandas as pd

file_path = "data/raw/stock_data.csv"

data = pd.read_csv(
    file_path,
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True
)

print("1. Dataset shape:", data.shape)

# Check standard missing values
print("\n2. Total NaN/missing cells:", int(data.isna().sum().sum()))

# Check blank strings and common missing-value text
raw = pd.read_csv(
    file_path,
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True,
    keep_default_na=False
)

values = raw.astype(str).apply(lambda col: col.str.strip())
missing_tokens = {"", "NA", "N/A", "NULL", "NaN", "None"}

text_missing = values.apply(
    lambda col: col.isin(missing_tokens)
).sum().sum()

print("3. Blank/common missing-text cells:", int(text_missing))

# Check whether numeric columns contain invalid text
numeric = data.apply(pd.to_numeric, errors="coerce")
invalid = data.notna() & numeric.isna()

print("4. Non-numeric cells in data:", int(invalid.sum().sum()))

# Check infinite numeric values
print("5. Infinite numeric cells:", int(np.isinf(numeric.to_numpy()).sum()))

# Check duplicate dates
print("6. Duplicate dates:", int(data.index.duplicated().sum()))

# Check expected dimensions
print("7. Expected 130 columns:", data.shape[1] == 130)
print("8. Expected 26 tickers:", len(data.columns.get_level_values(1).unique()) == 26)
