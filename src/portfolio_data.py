"""Step 1 of portfolio part: load prices and ensemble forecasts as clean
dates x tickers tables, so every later step uses identical data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "stock_data.csv"
PRED = ROOT / "data" / "predictions"


def load_prices():
    """Close prices, dates x tickers (includes SPY). Why Close: the target
    in the project is the next-day return computed from Close."""
    raw = pd.read_csv(RAW, header=[0, 1], index_col=0, parse_dates=True)
    return raw["Close"].sort_index()


def load_forecasts(split="test"):
    """Ensemble forecast (y_pred_opt) and realized next-day return (y_true),
    both dates x tickers. The date t row is the forecast made at close of t
    for the return from t to t+1."""
    df = pd.read_csv(PRED / f"ensemble_{split}.csv")
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    mu = df.pivot(index="date", columns="ticker", values="y_pred_opt").sort_index()
    realized = df.pivot(index="date", columns="ticker", values="y_true").sort_index()
    return mu, realized


if __name__ == "__main__":
    close = load_prices()
    mu, realized = load_forecasts("test")
    stocks = list(mu.columns)

    print("prices:", close.shape, close.index[0].date(), "->", close.index[-1].date())
    print("SPY in prices:", "SPY" in close.columns)
    print("forecast table:", mu.shape, mu.index[0].date(), "->", mu.index[-1].date())
    print("stocks (should be 25, no SPY):", len(stocks), "SPY" in stocks)
    print("missing values in forecasts:", int(mu.isna().sum().sum()))

    # Alignment check: y_true at date t must equal Close[t+1]/Close[t]-1.
    # If this fails, the backtest would be off by one day (look-ahead bug).
    nxt = close.pct_change().shift(-1).loc[realized.index, stocks]
    print("max |y_true - next-day return from prices|:",
          float((realized[stocks] - nxt).abs().max().max()))