"""
check_data.py
-------------
Null / missing value audit on the freshly downloaded raw stock data.
Operates on data/raw/stock_data.csv only.
Saves:
  reports/null_report.csv
  reports/ticker_history_report.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / "data" / "raw"
REPORT_DIR  = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ΓöÇΓöÇ Load ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
data = pd.read_csv(
    DATA_DIR / "stock_data.csv",
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True,
)
data = data.sort_index()

FIELDS  = ["Open", "High", "Low", "Close", "Volume"]
tickers = sorted(set(data.columns.get_level_values(1)))

print("=" * 60)
print("DATA OVERVIEW")
print("=" * 60)
print(f"Total rows    : {len(data)}")
print(f"Total columns : {len(data.columns)}")
print(f"Date range    : {data.index.min().date()}  ΓåÆ  {data.index.max().date()}")
print(f"Tickers       : {len(tickers)}")

# ΓöÇΓöÇ Total nulls ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
total_nulls = int(data.isna().sum().sum())
print("\n" + "=" * 60)
print("NULL SUMMARY")
print("=" * 60)
print(f"Total null values in entire dataset: {total_nulls}")

if total_nulls == 0:
    print("No missing values found")

# ΓöÇΓöÇ Per-ticker / per-field null table ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("NULL COUNT AND % BY TICKER ├ù FIELD")
print("=" * 60)

null_rows = []
for ticker in tickers:
    for field in FIELDS:
        try:
            col  = data[(field, ticker)]
            cnt  = int(col.isna().sum())
            pct  = round(cnt / len(col) * 100, 2)
        except KeyError:
            cnt, pct = len(data), 100.0
        null_rows.append({"Ticker": ticker, "Field": field,
                          "Null_Count": cnt, "Null_Pct": pct})

null_df = pd.DataFrame(null_rows)
print(null_df.to_string(index=False))
null_df.to_csv(REPORT_DIR / "null_report.csv", index=False)
print(f"\nSaved ΓåÆ reports/null_report.csv")

# ΓöÇΓöÇ Per-ticker first/last valid date and trading-day count ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("TICKER HISTORY (first valid date, last valid date, trading days)")
print("=" * 60)

history_rows = []
for ticker in tickers:
    try:
        close = data[("Close", ticker)].dropna()
    except KeyError:
        close = pd.Series(dtype=float)
    first = close.index.min().date() if not close.empty else None
    last  = close.index.max().date() if not close.empty else None
    days  = len(close)
    history_rows.append({"Ticker": ticker,
                          "First_Valid_Date": first,
                          "Last_Valid_Date":  last,
                          "Trading_Days":     days})

history_df = pd.DataFrame(history_rows)
print(history_df.to_string(index=False))
history_df.to_csv(REPORT_DIR / "ticker_history_report.csv", index=False)
print(f"\nSaved ΓåÆ reports/ticker_history_report.csv")

# ΓöÇΓöÇ Common trading calendar check ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("COMMON TRADING CALENDAR CHECK")
print("=" * 60)

ticker_indices = {}
for ticker in tickers:
    try:
        ticker_indices[ticker] = data[("Close", ticker)].dropna().index
    except KeyError:
        ticker_indices[ticker] = pd.DatetimeIndex([])

ref_ticker = tickers[0]
ref_index  = ticker_indices[ref_ticker]
all_same   = all(ticker_indices[t].equals(ref_index) for t in tickers)

if all_same:
    print("Γ£ô All tickers share exactly the same date index (common trading calendar).")
else:
    print("Γ£ù Tickers do NOT share the same date index.")
    for t in tickers:
        diff = len(ref_index.symmetric_difference(ticker_indices[t]))
        if diff:
            print(f"  {t}: {diff} date(s) differ vs {ref_ticker}")

# ΓöÇΓöÇ Non-positive prices ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
print("\n" + "=" * 60)
print("DATA QUALITY CHECKS")
print("=" * 60)

price_fields = ["Open", "High", "Low", "Close"]
nonpos_count = 0
for ticker in tickers:
    for field in price_fields:
        try:
            col = data[(field, ticker)].dropna()
            nonpos_count += int((col <= 0).sum())
        except KeyError:
            pass
print(f"Non-positive price values (Open/High/Low/Close Γëñ 0) : {nonpos_count}")

# ΓöÇΓöÇ Zero-volume days ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
zero_vol_count = 0
for ticker in tickers:
    try:
        col = data[("Volume", ticker)].dropna()
        zero_vol_count += int((col == 0).sum())
    except KeyError:
        pass
print(f"Zero-volume days                                     : {zero_vol_count}")

# ΓöÇΓöÇ Duplicate dates ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
dup_dates = int(data.index.duplicated().sum())
print(f"Duplicate date rows                                  : {dup_dates}")

# ΓöÇΓöÇ If nulls exist: drop >5 % tickers, forward-fill the rest ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
if total_nulls > 0:
    print("\n" + "=" * 60)
    print("MISSING VALUE HANDLING")
    print("=" * 60)

    # Null % per ticker (across all fields)
    ticker_null_pct = {}
    for ticker in tickers:
        try:
            ticker_data = data.loc[:, data.columns.get_level_values(1) == ticker]
            cnt = int(ticker_data.isna().sum().sum())
            pct = cnt / ticker_data.size * 100
        except Exception:
            pct = 100.0
        ticker_null_pct[ticker] = pct

    drop_tickers = [t for t, p in ticker_null_pct.items() if p > 5.0]
    keep_tickers = [t for t in tickers if t not in drop_tickers]

    if drop_tickers:
        print(f"\nDropping tickers with >5% nulls: {drop_tickers}")
        drop_cols = [c for c in data.columns if c[1] in drop_tickers]
        data = data.drop(columns=drop_cols)
    else:
        print("\nNo tickers exceed 5% null threshold ΓÇö none dropped.")

    # Per-ticker forward-fill (no bfill, no interpolation)
    print("\nApplying per-ticker forward-fill (ffill only):")
    for ticker in keep_tickers:
        ticker_cols = [c for c in data.columns if c[1] == ticker]
        before = int(data[ticker_cols].isna().sum().sum())
        data[ticker_cols] = data[ticker_cols].ffill()
        after  = int(data[ticker_cols].isna().sum().sum())
        filled = before - after
        if filled > 0:
            print(f"  {ticker}: filled {filled} value(s)")

    total_nulls_after = int(data.isna().sum().sum())
    print(f"\nTotal null values after forward-fill: {total_nulls_after}")

    # Save cleaned file
    data.to_csv(DATA_DIR / "stock_data_clean.csv")
    print("Cleaned data saved ΓåÆ data/raw/stock_data_clean.csv")

print("\n" + "=" * 60)
print("CHECK COMPLETE")
print("=" * 60)
