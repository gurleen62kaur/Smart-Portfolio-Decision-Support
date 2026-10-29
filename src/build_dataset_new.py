"""Build chronological, aligned, 70/15/15 new dataset splits."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / "stock_data.csv"
OUT_DIR = PROJECT_DIR / "data" / "processed"
FEATURE_NAMES = ["Momentum_1", "Momentum_5", "Momentum_10", "Momentum_20", "RSI_14", "MACD_Line", "MACD_Signal", "MACD_Histogram", "Bollinger_PctB", "Bollinger_Bandwidth", "Volatility_10", "Volatility_20", "Volume_Change", "Volume_Ratio_20"]


def compute_features_wide(close: pd.DataFrame, volume: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Use the legacy feature formulas, computed over full history per ticker."""
    frames: dict[str, pd.DataFrame] = {}
    for period in [1, 5, 10, 20]:
        frames[f"Momentum_{period}"] = close / close.shift(period) - 1
    rsi = pd.DataFrame(index=close.index)
    for ticker in tickers:
        rsi[ticker] = RSIIndicator(close=close[ticker], window=14).rsi()
    frames["RSI_14"] = rsi
    macd_line = pd.DataFrame(index=close.index)
    macd_signal = pd.DataFrame(index=close.index)
    macd_hist = pd.DataFrame(index=close.index)
    for ticker in tickers:
        ema12 = close[ticker].ewm(span=12, adjust=False).mean()
        ema26 = close[ticker].ewm(span=26, adjust=False).mean()
        line = ema12 - ema26
        signal = line.ewm(span=9, adjust=False).mean()
        macd_line[ticker] = line / close[ticker]
        macd_signal[ticker] = signal / close[ticker]
        macd_hist[ticker] = (line - signal) / close[ticker]
    frames["MACD_Line"] = macd_line
    frames["MACD_Signal"] = macd_signal
    frames["MACD_Histogram"] = macd_hist
    pct_b = pd.DataFrame(index=close.index)
    bandwidth = pd.DataFrame(index=close.index)
    for ticker in tickers:
        prices = close[ticker]
        mid = prices.rolling(20).mean()
        std = prices.rolling(20).std()
        upper, lower = mid + 2 * std, mid - 2 * std
        pct_b[ticker] = (prices - lower) / (upper - lower)
        bandwidth[ticker] = (upper - lower) / mid
    frames["Bollinger_PctB"] = pct_b
    frames["Bollinger_Bandwidth"] = bandwidth
    daily_ret = close.pct_change(fill_method=None)
    frames["Volatility_10"] = daily_ret.rolling(10).std()
    frames["Volatility_20"] = daily_ret.rolling(20).std()
    frames["Volume_Change"] = volume.pct_change(fill_method=None)
    frames["Volume_Ratio_20"] = volume / volume.rolling(20).mean()
    combined = pd.concat(frames, axis=1)
    combined.columns.names = ["feature", "ticker"]
    return combined


def make_splits(long_df: pd.DataFrame, tickers: list[str]) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Drop incomplete rows, enforce a shared date calendar, split, then purge."""
    clean = long_df.dropna(subset=FEATURE_NAMES + ["target"]).copy()
    per_ticker_dates = [set(clean.loc[clean.ticker == ticker].index) for ticker in tickers]
    shared_dates = sorted(set.intersection(*per_ticker_dates))
    if len(shared_dates) < 10:
        raise ValueError(f"Too few complete shared dates: {len(shared_dates)}")
    clean = clean.loc[clean.index.isin(shared_dates)].sort_index()
    n_dates = len(shared_dates)
    train_cut = int(n_dates * 0.70)
    val_cut = int(n_dates * 0.85)
    train_dates = shared_dates[:train_cut]
    val_dates = shared_dates[train_cut:val_cut]
    test_dates = shared_dates[val_cut:]
    if not train_dates or not val_dates or not test_dates:
        raise ValueError("Chronological split produced an empty partition")
    purged_train = train_dates.pop()
    purged_val = val_dates.pop()
    date_groups = {"train": train_dates, "val": val_dates, "test": test_dates}
    splits = {name: clean.loc[clean.index.isin(dates)].copy() for name, dates in date_groups.items()}
    summary: dict[str, object] = {
        "complete_shared_dates": n_dates,
        "nominal_train_dates": train_cut,
        "nominal_val_dates": val_cut - train_cut,
        "nominal_test_dates": n_dates - val_cut,
        "purged_train_date": purged_train,
        "purged_val_date": purged_val,
        "shared_tickers": tickers,
        "date_groups": date_groups,
    }
    return splits, summary


def build_dataset() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_PATH, header=[0, 1], index_col=0, skiprows=[2], parse_dates=True).sort_index()
    tickers = sorted(set(raw.columns.get_level_values(1)))
    close = raw.xs("Close", axis=1, level="Price")[tickers]
    volume = raw.xs("Volume", axis=1, level="Price")[tickers]
    features = compute_features_wide(close, volume, tickers)
    target = close.pct_change(fill_method=None).shift(-1)
    rows = []
    for ticker in tickers:
        frame = features.xs(ticker, axis=1, level="ticker").copy()
        frame.columns.name = None
        frame["target"] = target[ticker]
        frame.insert(0, "ticker", ticker)
        frame.index.name = "date"
        rows.append(frame.iloc[:-1])
    long_df = pd.concat(rows).sort_index()
    long_df.index.name = "date"
    splits, summary = make_splits(long_df, tickers)
    for name, frame in splits.items():
        frame.to_csv(OUT_DIR / f"{name}_long_new.csv")
        print(f"{name}: rows={len(frame):,}, dates={frame.index.nunique():,}, {frame.index.min().date()}..{frame.index.max().date()}")
    summary["row_counts"] = {name: len(frame) for name, frame in splits.items()}
    summary["date_ranges"] = {name: (frame.index.min(), frame.index.max()) for name, frame in splits.items()}
    print(f"Complete shared dates before purge: {summary['complete_shared_dates']:,}; purged: train={summary['purged_train_date']}, val={summary['purged_val_date']}")
    return summary


def main() -> None:
    build_dataset()

if __name__ == "__main__":
    main()
