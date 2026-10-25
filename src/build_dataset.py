"""
build_dataset.py
----------------
Builds the modelling dataset in long format (date, ticker, features, target).

Pipeline
--------
1. Load raw adjusted prices from data/raw/stock_data.csv.
2. Compute all technical features over the FULL history per ticker so
   rolling windows warm up correctly before the train period starts.
3. Compute target = next-day close return per ticker:
       target = close.pct_change().shift(-1)
   Drop the last row of each ticker (no forward return available).
4. Reshape to long format: date | ticker | feat_1 ... feat_N | target
5. Split by date:
       Train : 2015-01-01 ΓÇô 2020-12-31
       Val   : 2021-01-01 ΓÇô 2021-12-31
       Test  : 2022-01-01 ΓÇô 2024-12-31
6. Drop any remaining warm-up NaN rows (from rolling windows).
7. Save to data/processed/:
       train_long.csv  /  val_long.csv  /  test_long.csv

Features (match feature_engineering.py exactly)
------------------------------------------------
Momentum_1, Momentum_5, Momentum_10, Momentum_20
RSI_14
MACD_Line, MACD_Signal, MACD_Histogram
Bollinger_PctB, Bollinger_Bandwidth
Volatility_10, Volatility_20
Volume_Change, Volume_Ratio_20
"""

from pathlib import Path
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator

# ΓöÇΓöÇ Paths ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR     = PROJECT_DIR / "data" / "raw"
OUT_DIR     = PROJECT_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Split boundaries (inclusive on both ends, matching split_data.py)
TRAIN_START, TRAIN_END = "2015-01-01", "2020-12-31"
VAL_START,   VAL_END   = "2021-01-01", "2021-12-31"
TEST_START,  TEST_END  = "2022-01-01", "2024-12-31"

# ΓöÇΓöÇ Load raw data ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("=" * 60)
print("LOADING RAW DATA")
print("=" * 60)

raw = pd.read_csv(
    RAW_DIR / "stock_data.csv",
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True,
)
raw = raw.sort_index()

tickers = sorted(set(raw.columns.get_level_values(1)))
print(f"Tickers : {len(tickers)}")
print(f"Dates   : {raw.index.min().date()}  ΓåÆ  {raw.index.max().date()}")
print(f"Rows    : {len(raw)}")

# ΓöÇΓöÇ Extract price/volume wide DataFrames ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
close  = raw.xs("Close",  axis=1, level="Price")[tickers]
volume = raw.xs("Volume", axis=1, level="Price")[tickers]

# ΓöÇΓöÇ Feature computation helpers ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ

def compute_features_wide(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a wide DataFrame indexed by date with MultiIndex columns
    (feature_name, ticker).  All rolling windows run over the full history.
    """
    frames = {}

    # -- Momentum (1, 5, 10, 20 days) -----------------------------------------
    for period in [1, 5, 10, 20]:
        frames[f"Momentum_{period}"] = close / close.shift(period) - 1

    # -- RSI 14 ---------------------------------------------------------------
    rsi_df = pd.DataFrame(index=close.index)
    for ticker in tickers:
        rsi_df[ticker] = RSIIndicator(close=close[ticker], window=14).rsi()
    frames["RSI_14"] = rsi_df

    # -- MACD (12/26/9) -------------------------------------------------------
    macd_line = pd.DataFrame(index=close.index)
    macd_signal = pd.DataFrame(index=close.index)
    macd_hist = pd.DataFrame(index=close.index)
    for ticker in tickers:
        ema12  = close[ticker].ewm(span=12, adjust=False).mean()
        ema26  = close[ticker].ewm(span=26, adjust=False).mean()
        line   = ema12 - ema26
        signal = line.ewm(span=9, adjust=False).mean()
        macd_line[ticker]   = line / close[ticker]
        macd_signal[ticker] = signal / close[ticker]
        macd_hist[ticker]   = (line - signal) / close[ticker]
    frames["MACD_Line"]      = macd_line
    frames["MACD_Signal"]    = macd_signal
    frames["MACD_Histogram"] = macd_hist

    # -- Bollinger Bands (20-day, ┬▒2 std) -------------------------------------
    pct_b = pd.DataFrame(index=close.index)
    bw    = pd.DataFrame(index=close.index)
    for ticker in tickers:
        prices = close[ticker]
        mid    = prices.rolling(20).mean()
        std    = prices.rolling(20).std()
        upper  = mid + 2 * std
        lower  = mid - 2 * std
        pct_b[ticker] = (prices - lower) / (upper - lower)
        bw[ticker]    = (upper - lower) / mid
    frames["Bollinger_PctB"]      = pct_b
    frames["Bollinger_Bandwidth"] = bw

    # -- Rolling Volatility (10, 20 days) -------------------------------------
    daily_ret = close.pct_change(fill_method=None)
    frames["Volatility_10"] = daily_ret.rolling(10).std()
    frames["Volatility_20"] = daily_ret.rolling(20).std()

    # -- Volume features ------------------------------------------------------
    frames["Volume_Change"]    = volume.pct_change(fill_method=None)
    frames["Volume_Ratio_20"]  = volume / volume.rolling(20).mean()

    # -- Combine into MultiIndex wide DataFrame --------------------------------
    combined = pd.concat(frames, axis=1)   # columns: (feature, ticker)
    combined.columns.names = ["feature", "ticker"]
    return combined


# ΓöÇΓöÇ Compute features over full history ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\nComputing features over full history ...")
features_wide = compute_features_wide(close, volume)
print(f"Feature matrix shape (wide): {features_wide.shape}")

FEATURE_NAMES = features_wide.columns.get_level_values("feature").unique().tolist()
print(f"Features ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

# ΓöÇΓöÇ Compute target per ticker ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# target_t = return on day t+1 = (close_{t+1} - close_t) / close_t
# Computed as pct_change shifted back by 1, so row t gets tomorrow's return.
target_wide = close.pct_change(fill_method=None).shift(-1)  # (date, ticker)

# ΓöÇΓöÇ Reshape to long format ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\nReshaping to long format ...")

long_rows = []

for ticker in tickers:
    # Features for this ticker: one column per feature name
    ticker_feats = features_wide.xs(ticker, axis=1, level="ticker").copy()
    ticker_feats.columns.name = None

    # Target for this ticker
    ticker_target = target_wide[ticker].rename("target")

    # Combine
    df = ticker_feats.copy()
    df["target"] = ticker_target
    df.insert(0, "ticker", ticker)
    df.index.name = "date"

    # Drop last row ΓÇö no next-day return available
    df = df.iloc[:-1]

    long_rows.append(df)

long_df = pd.concat(long_rows).sort_index()
long_df.index.name = "date"

print(f"Long format shape (before split/dropna): {long_df.shape}")
print(f"Columns: date (index), ticker, {len(FEATURE_NAMES)} features, target")

# ΓöÇΓöÇ Split by date ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("SPLITTING BY DATE")
print("=" * 60)

train_df = long_df.loc[TRAIN_START:TRAIN_END]
val_df   = long_df.loc[VAL_START:VAL_END]
test_df  = long_df.loc[TEST_START:TEST_END]

print(f"Train (before dropna) : {train_df.shape}  "
      f"[{train_df.index.min().date()} ΓåÆ {train_df.index.max().date()}]")
print(f"Val   (before dropna) : {val_df.shape}  "
      f"[{val_df.index.min().date()} ΓåÆ {val_df.index.max().date()}]")
print(f"Test  (before dropna) : {test_df.shape}  "
      f"[{test_df.index.min().date()} ΓåÆ {test_df.index.max().date()}]")

# ΓöÇΓöÇ Drop warm-up NaN rows ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
# NaNs arise from rolling windows (max lookback = 20 days for Bollinger /
# Volatility_20 / Momentum_20).  Because we compute over full history, these
# only affect the very first ~20 rows at the start of the full dataset ΓÇö
# well before the train period begins ΓÇö so virtually no rows are dropped.

feature_cols = FEATURE_NAMES + ["target"]

train_clean = train_df.dropna(subset=feature_cols)
val_clean   = val_df.dropna(subset=feature_cols)
test_clean  = test_df.dropna(subset=feature_cols)

print("\n" + "=" * 60)
print("AFTER DROPPING WARM-UP NaN ROWS")
print("=" * 60)
print(f"Train : {train_clean.shape}  "
      f"(dropped {len(train_df) - len(train_clean)} rows)")
print(f"Val   : {val_clean.shape}  "
      f"(dropped {len(val_df) - len(val_clean)} rows)")
print(f"Test  : {test_clean.shape}  "
      f"(dropped {len(test_df) - len(test_clean)} rows)")

# ΓöÇΓöÇ Sanity checks ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("SANITY CHECKS")
print("=" * 60)

for name, df in [("Train", train_clean), ("Val", val_clean), ("Test", test_clean)]:
    nulls = int(df.isna().sum().sum())
    infs  = int(np.isinf(df.select_dtypes("number").to_numpy()).sum())
    dups  = int(df.reset_index().duplicated(subset=["date", "ticker"]).sum())
    tck   = sorted(df["ticker"].unique())
    print(f"\n{name}")
    print(f"  Shape          : {df.shape}")
    print(f"  Null values    : {nulls}")
    print(f"  Inf values     : {infs}")
    print(f"  Duplicate rows : {dups}")
    print(f"  Tickers        : {len(tck)}  {tck}")
    print(f"  Date range     : {df.index.min().date()} ΓåÆ {df.index.max().date()}")

# ΓöÇΓöÇ Save ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("SAVING")
print("=" * 60)

train_clean.to_csv(OUT_DIR / "train_long.csv")
val_clean.to_csv(OUT_DIR / "val_long.csv")
test_clean.to_csv(OUT_DIR / "test_long.csv")

print(f"Saved train_long.csv  ΓåÆ {OUT_DIR / 'train_long.csv'}")
print(f"Saved val_long.csv    ΓåÆ {OUT_DIR / 'val_long.csv'}")
print(f"Saved test_long.csv   ΓåÆ {OUT_DIR / 'test_long.csv'}")

print("\n" + "=" * 60)
print("BUILD DATASET COMPLETE")
print("=" * 60)
