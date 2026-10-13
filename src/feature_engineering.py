from ta.momentum import RSIIndicator
from pathlib import Path
import pandas as pd
import numpy as np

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

# Combine chronologically so indicators can use earlier history
# at the beginning of validation and test periods.
all_data = pd.concat([train, validation, test]).sort_index()

# Select the closing prices for all tickers.
close = all_data.xs("Close", axis=1, level="Price")

# Calculate 14-day RSI for every ticker.
rsi = pd.DataFrame(index=close.index)

for ticker in close.columns:
    rsi[ticker] = RSIIndicator(
        close=close[ticker],
        window=14
    ).rsi()

# Name each feature clearly.
rsi.columns = [
    ("RSI_14", ticker)
    for ticker in rsi.columns
]

# Split RSI features by the original date ranges.
train_rsi = rsi.loc[train.index]
validation_rsi = rsi.loc[validation.index]
test_rsi = rsi.loc[test.index]

print("\nRSI FEATURES CREATED")
print("-" * 40)
print("Train:", train_rsi.shape)
print("Validation:", validation_rsi.shape)
print("Test:", test_rsi.shape)
print("\nSample RSI values:")
print(train_rsi.iloc[20:25, :5])

# Calculate MACD features for every ticker.
macd_line = pd.DataFrame(index=close.index)
macd_signal = pd.DataFrame(index=close.index)
macd_histogram = pd.DataFrame(index=close.index)

for ticker in close.columns:
    prices = close[ticker]

    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()

    line = ema12 - ema26
    signal = line.ewm(span=9, adjust=False).mean()

    macd_line[ticker] = line
    macd_signal[ticker] = signal
    macd_histogram[ticker] = line - signal

# Label the features using a two-level column index.
macd_features = pd.concat(
    {
        "MACD_Line": macd_line,
        "MACD_Signal": macd_signal,
        "MACD_Histogram": macd_histogram,
    },
    axis=1
)

macd_features.columns = [
    (feature, ticker)
    for feature, ticker in macd_features.columns
]

# Split by the original date ranges.
train_macd = macd_features.loc[train.index]
validation_macd = macd_features.loc[validation.index]
test_macd = macd_features.loc[test.index]

print("\nMACD FEATURES CREATED")
print("-" * 40)
print("Train:", train_macd.shape)
print("Validation:", validation_macd.shape)
print("Test:", test_macd.shape)
print("\nSample MACD values:")
print(train_macd.iloc[30:33, :6])

# Calculate Bollinger Band features for every ticker.
bollinger_pct_b = pd.DataFrame(index=close.index)
bollinger_bandwidth = pd.DataFrame(index=close.index)

for ticker in close.columns:
    prices = close[ticker]

    middle = prices.rolling(window=20).mean()
    std = prices.rolling(window=20).std()

    upper = middle + (2 * std)
    lower = middle - (2 * std)

    # Position of the closing price within the bands.
    bollinger_pct_b[ticker] = (prices - lower) / (upper - lower)

    # Band width relative to the moving average.
    bollinger_bandwidth[ticker] = (upper - lower) / middle

bollinger_features = pd.concat(
    {
        "Bollinger_PctB": bollinger_pct_b,
        "Bollinger_Bandwidth": bollinger_bandwidth,
    },
    axis=1
)

bollinger_features.columns = [
    (feature, ticker)
    for feature, ticker in bollinger_features.columns
]

train_bollinger = bollinger_features.loc[train.index]
validation_bollinger = bollinger_features.loc[validation.index]
test_bollinger = bollinger_features.loc[test.index]

print("\nBOLLINGER BAND FEATURES CREATED")
print("-" * 40)
print("Train:", train_bollinger.shape)
print("Validation:", validation_bollinger.shape)
print("Test:", test_bollinger.shape)
print("\nSample Bollinger values:")
print(train_bollinger.iloc[25:28, :6])


# Calculate daily returns for every ticker.
daily_returns = close.pct_change(fill_method=None)

# Calculate rolling volatility over 10 and 20 trading days.
volatility_10 = daily_returns.rolling(window=10).std()
volatility_20 = daily_returns.rolling(window=20).std()

# Combine both volatility features.
volatility_features = pd.concat(
    {
        "Volatility_10": volatility_10,
        "Volatility_20": volatility_20
    },
    axis=1
)

# Use (feature name, ticker) as the column structure.
volatility_features.columns = [
    (feature, ticker)
    for feature, ticker in volatility_features.columns
]

# Separate features using the original chronological split dates.
train_volatility = volatility_features.loc[train.index]
validation_volatility = volatility_features.loc[validation.index]
test_volatility = volatility_features.loc[test.index]

print("\nROLLING VOLATILITY FEATURES CREATED")
print("-" * 40)
print("Train:", train_volatility.shape)
print("Validation:", validation_volatility.shape)
print("Test:", test_volatility.shape)
print("\nSample volatility values:")
print(train_volatility.iloc[25:28, :6])



# Calculate momentum features.
momentum = {}
for period in [1, 5, 10, 20]:
    momentum[period] = close / close.shift(period) - 1

# Name the columns clearly.
momentum_df = pd.concat(
    momentum,
    axis=1,
    names=["Period", "Ticker"]
)

momentum_df.columns = [
    (f"Momentum_{period}", ticker)
    for period, ticker in momentum_df.columns
]

# Split the features back into the original date ranges.
train_features = momentum_df.loc[train.index]
validation_features = momentum_df.loc[validation.index]
test_features = momentum_df.loc[test.index]

print("MOMENTUM FEATURES CREATED")
print("-" * 40)
print("Train:", train_features.shape)
print("Validation:", validation_features.shape)
print("Test:", test_features.shape)
print("\nSample features:")
print(train_features.iloc[25:28, :8])
print("\nMissing values are expected at the beginning of each ticker's history.")

# Extract trading volume for every ticker.
volume = all_data.xs("Volume", axis=1, level="Price")

# Feature 1: daily percentage change in volume.
volume_change = volume.pct_change(fill_method=None)

# Feature 2: current volume relative to its 20-day average.
volume_average_20 = volume.rolling(window=20).mean()
volume_ratio = volume / volume_average_20

# Combine both volume features.
volume_features = pd.concat(
    {
        "Volume_Change": volume_change,
        "Volume_Ratio_20": volume_ratio
    },
    axis=1
)

# Use (feature name, ticker) as the column structure.
volume_features.columns = [
    (feature, ticker)
    for feature, ticker in volume_features.columns
]

# Separate features using the original split dates.
train_volume = volume_features.loc[train.index]
validation_volume = volume_features.loc[validation.index]
test_volume = volume_features.loc[test.index]

print("\nVOLUME FEATURES CREATED")
print("-" * 40)
print("Train:", train_volume.shape)
print("Validation:", validation_volume.shape)
print("Test:", test_volume.shape)
print("\nSample volume values:")
print(train_volume.iloc[25:28, :6])

# Combine all six feature groups for each dataset split.
train_features_all = pd.concat(
    [
        train_features,
        train_rsi,
        train_macd,
        train_bollinger,
        train_volatility,
        train_volume
    ],
    axis=1
)

validation_features_all = pd.concat(
    [
        validation_features,
        validation_rsi,
        validation_macd,
        validation_bollinger,
        validation_volatility,
        validation_volume
    ],
    axis=1
)

test_features_all = pd.concat(
    [
        test_features,
        test_rsi,
        test_macd,
        test_bollinger,
        test_volatility,
        test_volume
    ],
    axis=1
)

# Check for duplicate feature columns.
assert train_features_all.columns.is_unique
assert validation_features_all.columns.is_unique
assert test_features_all.columns.is_unique

# Save features separately from the original stock data.
train_features_all.to_csv(DATA_DIR / "train_features.csv")
validation_features_all.to_csv(DATA_DIR / "validation_features.csv")
test_features_all.to_csv(DATA_DIR / "test_features.csv")

print("\nALL FEATURES COMBINED AND SAVED")
print("-" * 40)
print("Train:", train_features_all.shape)
print("Validation:", validation_features_all.shape)
print("Test:", test_features_all.shape)

print("\nMissing values per split:")
print("Train:", train_features_all.isna().sum().sum())
print("Validation:", validation_features_all.isna().sum().sum())
print("Test:", test_features_all.isna().sum().sum())

print("\nSaved feature files to:", DATA_DIR)

# Identify which training features contain missing values.
missing_counts = train_features_all.isna().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(
    ascending=False
)

print("\nFEATURES WITH MISSING VALUES")
print("-" * 40)
print(missing_counts.to_string())

print("\nTotal affected feature columns:", len(missing_counts))
print("Total missing cells:", train_features_all.isna().sum().sum())

# Check whether validation and test have missing values.
print("\nValidation missing cells:", validation_features_all.isna().sum().sum())
print("Test missing cells:", test_features_all.isna().sum().sum())

# Remove training dates with missing engineered features.
train_features_clean = train_features_all.dropna(axis=0, how="any")

print("\nTRAINING DATA AFTER HANDLING INITIAL MISSING VALUES")
print("-" * 50)
print("Original shape:", train_features_all.shape)
print("Cleaned shape:", train_features_clean.shape)
print("Rows removed:", len(train_features_all) - len(train_features_clean))
print("Missing values remaining:", train_features_clean.isna().sum().sum())

# Save the cleaned training features separately.
train_features_clean.to_csv(DATA_DIR / "train_features_clean.csv")

print("\nCleaned training features saved.")

# Verify the saved feature files.
print("\nSAVED FEATURE FILE VERIFICATION")
print("-" * 40)


for filename in [
    "train_features.csv",
    "train_features_clean.csv",
    "validation_features.csv",
    "test_features.csv"
]:
    filepath = DATA_DIR / filename

    saved_data = pd.read_csv(
        filepath,
        header=0,
        index_col=0,
        parse_dates=True
    )

    print(f"\n{filename}")
    print("Shape:", saved_data.shape)
    print("Missing cells:", saved_data.isna().sum().sum())
    print("Duplicate dates:", saved_data.index.duplicated().sum())

print("\nFEATURE SANITY CHECK")
print("-" * 40)

for filename in [
    "train_features_clean.csv",
    "validation_features.csv",
    "test_features.csv"
]:
    filepath = DATA_DIR / filename

    data = pd.read_csv(
        filepath,
        header=0,
        index_col=0,
        parse_dates=True
    )

    numeric_data = data.select_dtypes(include="number")

    print(f"\n{filename}")
    print("Shape:", data.shape)
    print("Missing values:", data.isna().sum().sum())
    print("Infinite values:", np.isinf(numeric_data.to_numpy()).sum())
    print("Duplicate dates:", data.index.duplicated().sum())
    print("Dates in chronological order:", data.index.is_monotonic_increasing)
    print("First date:", data.index.min().date())
    print("Last date:", data.index.max().date())

    # Check RSI feature ranges
    rsi_columns = [
        col for col in data.columns
        if "RSI_14" in col
    ]

    if rsi_columns:
        rsi_values = data[rsi_columns].apply(
            pd.to_numeric, errors="coerce"
        )

        print("RSI minimum:", rsi_values.min().min())
        print("RSI maximum:", rsi_values.max().max())

print("\nSANITY CHECK COMPLETE")

print("\nFEATURE VALUE DIAGNOSTICS")
print("-" * 45)

filepath = DATA_DIR / "train_features_clean.csv"

data = pd.read_csv(
    filepath,
    header=0,
    index_col=0,
    parse_dates=True
)

numeric_data = data.select_dtypes(include="number")

# 1. Check constant and nearly constant columns
nunique = numeric_data.nunique()
constant_columns = nunique[nunique <= 1]
near_constant_columns = nunique[nunique <= 5]

print("\n1. COLUMN VARIATION")
print("Total numeric columns:", numeric_data.shape[1])
print("Constant columns:", len(constant_columns))
print("Columns with 5 or fewer unique values:", len(near_constant_columns))

if len(constant_columns) > 0:
    print("Constant column examples:", constant_columns.index.tolist()[:10])

# 2. Summarize each feature group

feature_groups = [
    "Momentum",
    "RSI_14",
    "MACD_Line",
    "MACD_Signal",
    "MACD_Histogram",
    "Bollinger_PctB",
    "Bollinger_Bandwidth",
    "Volatility_10",
    "Volatility_20",
    "Volume_Change",
    "Volume_Ratio_20",
]

for group in feature_groups:
    count = sum(group in str(col) for col in train_features_clean.columns)
    print(f"{group}: {count} columns")


column_names = [str(col) for col in numeric_data.columns]

for group in feature_groups:
    matching = [col for col in column_names if group in col]
    print(f"{group}: {len(matching)} columns")

# 3. Inspect distributions and unusually large magnitudes
print("\n3. NUMERIC DISTRIBUTION")
print(numeric_data.describe(percentiles=[0.01, 0.50, 0.99]).loc[
    ["min", "1%", "50%", "99%", "max"]
].to_string())

# 4. Check unusually large absolute values in momentum and volume change
print("\n4. LARGE ABSOLUTE VALUES")

for group in ["Momentum", "Volume_change"]:
    matching = [
        col for col in numeric_data.columns
        if group in str(col)
    ]

    if matching:
        values = numeric_data[matching].abs()
        print(f"\n{group}")
        print("Largest absolute value:", values.max().max())
        print("Cells with absolute value > 1:", (values > 1).sum().sum())
        print("Cells with absolute value > 5:", (values > 5).sum().sum())

print("\nDIAGNOSTICS COMPLETE")
