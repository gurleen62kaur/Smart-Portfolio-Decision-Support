"""
verify_pipeline.py
------------------
Assertions over the final scaled outputs. Raises AssertionError immediately
if anything is wrong; otherwise prints a clean summary table.

Checks
------
1.  Split date ranges match spec.
2.  Last date in raw data is 2024-12-31; last date in test is 2024-12-30.
3.  No NaN or Inf in features or target across all splits.
4.  Per-ticker target vs raw close:
      - val/test rows  : actual == raw next-day return (exact, atol=1e-9)
      - train unclipped: actual == raw next-day return (exact)
      - train clipped  : actual == clip boundary (tgt_lower or tgt_upper)
5.  Train scaled features have mean ~0 and std ~1 (tolerance 1e-3).
6.  Row counts per split are non-zero.
7.  All 26 tickers present in every split.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR     = PROJECT_DIR / "data" / "raw"
LONG_DIR    = PROJECT_DIR / "data" / "processed" / "long"
PROC_DIR    = PROJECT_DIR / "data" / "processed"

TRAIN_START, TRAIN_END = "2015-01-01", "2020-12-31"
VAL_START,   VAL_END   = "2021-01-01", "2021-12-31"
TEST_START,  TEST_END  = "2022-01-01", "2024-12-31"

EXPECTED_TICKERS = sorted([
    "AAPL", "AMT", "AMZN", "BAC", "CAT", "CVX", "GOOGL", "HD", "HON", "JNJ",
    "JPM", "KO", "LIN", "META", "MRK", "MSFT", "NEE", "NVDA", "PFE", "PG",
    "SPY", "UNH", "V", "VZ", "WMT", "XOM",
])

MEAN_TOL = 1e-3
STD_TOL  = 1e-3

results = []


def ok(label, value="PASS"):
    results.append({"Check": label, "Result": value, "Status": "PASS"})
    print(f"  OK  {label}: {value}")


def fail(label, detail):
    results.append({"Check": label, "Result": detail, "Status": "FAIL"})
    raise AssertionError(f"FAILED -- {label}: {detail}")


# -- Load scaled splits -------------------------------------------------------
print("=" * 65)
print("LOADING SCALED DATA")
print("=" * 65)


def load_scaled(name):
    return pd.read_csv(
        LONG_DIR / f"{name}_scaled.csv",
        index_col=0,
        parse_dates=True,
    )


train = load_scaled("train")
val   = load_scaled("val")
test  = load_scaled("test")

FEATURE_COLS = [c for c in train.columns if c not in ("ticker", "target")]
TARGET_COL   = "target"

print(f"Train : {train.shape}")
print(f"Val   : {val.shape}")
print(f"Test  : {test.shape}")

print("\n" + "=" * 65)
print("RUNNING ASSERTIONS")
print("=" * 65)

# -- 1. Split date ranges -----------------------------------------------------
assert train.index.min() >= pd.Timestamp(TRAIN_START)
assert train.index.max() <= pd.Timestamp(TRAIN_END)
ok("Train date range",
   f"{train.index.min().date()} to {train.index.max().date()}")

assert val.index.min() >= pd.Timestamp(VAL_START)
assert val.index.max() <= pd.Timestamp(VAL_END)
ok("Val date range",
   f"{val.index.min().date()} to {val.index.max().date()}")

assert test.index.min() >= pd.Timestamp(TEST_START)
assert test.index.max() <= pd.Timestamp(TEST_END)
ok("Test date range",
   f"{test.index.min().date()} to {test.index.max().date()}")

assert len(set(train.index) & set(val.index))  == 0, "Train/val date overlap"
assert len(set(val.index)   & set(test.index)) == 0, "Val/test date overlap"
ok("No date overlap between splits", "train/val=0, val/test=0")

# -- 2. Last dates ------------------------------------------------------------
raw_check = pd.read_csv(
    RAW_DIR / "stock_data.csv",
    header=[0, 1], index_col=0, skiprows=[2], parse_dates=True,
).sort_index()
assert str(raw_check.index.max().date()) == "2024-12-31"
ok("Raw data last date", "2024-12-31")

assert str(test.index.max().date()) == "2024-12-30"
ok("Last date in test (target available)", str(test.index.max().date()))

# -- 3. No NaN or Inf ---------------------------------------------------------
for name, df in [("train", train), ("val", val), ("test", test)]:
    nulls = int(df.isna().sum().sum())
    infs  = int(np.isinf(df.select_dtypes("number").to_numpy()).sum())
    assert nulls == 0, f"{name} has {nulls} NaN values"
    assert infs  == 0, f"{name} has {infs} Inf values"
    ok(f"{name} NaN/Inf", f"nulls={nulls}, infs={infs}")

# -- 4. Per-ticker target vs raw close ----------------------------------------
# Recompute ground-truth next-day returns from raw prices.
raw = pd.read_csv(
    RAW_DIR / "stock_data.csv",
    header=[0, 1], index_col=0, skiprows=[2], parse_dates=True,
).sort_index()
close_wide = raw.xs("Close", axis=1, level="Price")

# Recover the exact clip boundaries used in winsorize_features.py.
# These are the train 1st/99th percentiles of the pre-winsorization target.
train_long = pd.read_csv(
    PROC_DIR / "train_long.csv", index_col=0, parse_dates=True,
)
tgt_lower = float(train_long[TARGET_COL].quantile(0.01))
tgt_upper = float(train_long[TARGET_COL].quantile(0.99))
print(f"\nTrain target clip bounds: lower={tgt_lower:.6f}  upper={tgt_upper:.6f}")

ticker_errors = []
for ticker in EXPECTED_TICKERS:
    true_ret = close_wide[ticker].pct_change(fill_method=None).shift(-1).dropna()

    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        subset = df[df["ticker"] == ticker]
        for date, row in subset.iterrows():
            if date not in true_ret.index:
                ticker_errors.append(
                    (ticker, split_name, date, "date missing in raw"))
                continue

            expected_raw = float(true_ret.loc[date])
            actual       = float(row[TARGET_COL])

            if split_name in ("val", "test"):
                # Val/test targets are never clipped -- must equal raw exactly.
                if not np.isclose(actual, expected_raw, rtol=0, atol=1e-9):
                    ticker_errors.append((
                        ticker, split_name, date,
                        f"got {actual:.8f} expected {expected_raw:.8f}",
                    ))
            else:
                # Train: row may have been clipped at the boundary.
                was_clipped_low  = expected_raw < tgt_lower
                was_clipped_high = expected_raw > tgt_upper
                if was_clipped_low or was_clipped_high:
                    boundary = tgt_lower if was_clipped_low else tgt_upper
                    if not np.isclose(actual, boundary, rtol=0, atol=1e-9):
                        ticker_errors.append((
                            ticker, split_name, date,
                            f"clipped: got {actual:.8f} "
                            f"expected boundary {boundary:.8f}",
                        ))
                else:
                    # Not clipped -- must match raw exactly.
                    if not np.isclose(actual, expected_raw, rtol=0, atol=1e-9):
                        ticker_errors.append((
                            ticker, split_name, date,
                            f"unclipped: got {actual:.8f} "
                            f"expected {expected_raw:.8f}",
                        ))

if ticker_errors:
    print(f"\nFirst 5 mismatches:")
    for e in ticker_errors[:5]:
        print(f"  {e}")
    fail("Per-ticker target vs raw close",
         f"{len(ticker_errors)} mismatches")

ok("Per-ticker target vs raw close",
   "val/test exact; train unclipped exact; train clipped=boundary")

# -- 5. Train scaled mean ~0 and std ~1 ---------------------------------------
max_abs_mean = float(train[FEATURE_COLS].mean().abs().max())
max_abs_std  = float((train[FEATURE_COLS].std() - 1.0).abs().max())

assert max_abs_mean <= MEAN_TOL
assert max_abs_std  <= STD_TOL
ok("Train feature mean ~0", f"max |mean| = {max_abs_mean:.2e}")
ok("Train feature std  ~1", f"max |std-1| = {max_abs_std:.2e}")

# -- 6. Row counts ------------------------------------------------------------
n_train, n_val, n_test = len(train), len(val), len(test)
assert n_train > 0 and n_val > 0 and n_test > 0
ok("Train row count", str(n_train))
ok("Val row count",   str(n_val))
ok("Test row count",  str(n_test))
ok("Total rows",      str(n_train + n_val + n_test))

# -- 7. All 26 tickers --------------------------------------------------------
for name, df in [("train", train), ("val", val), ("test", test)]:
    found = sorted(df["ticker"].unique())
    assert found == EXPECTED_TICKERS, \
        f"{name} tickers mismatch: {set(found) ^ set(EXPECTED_TICKERS)}"
    ok(f"{name} tickers", f"{len(found)} tickers")

# -- Summary ------------------------------------------------------------------
print("\n" + "=" * 65)
print("SUMMARY TABLE")
print("=" * 65)
print(pd.DataFrame(results).to_string(index=False))
print("\n" + "=" * 65)
print(f"ALL {len(results)} CHECKS PASSED")
print("=" * 65)
