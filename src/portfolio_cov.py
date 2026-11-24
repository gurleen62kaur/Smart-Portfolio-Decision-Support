"""Step 2: rolling Ledoit-Wolf covariance using only data up to date t."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from portfolio_data import load_prices, load_forecasts


def daily_returns(close, stocks):
    """Return ending at date t = Close[t]/Close[t-1]-1 (known at close of t)."""
    return close[stocks].pct_change().dropna(how="all")


def rolling_cov(returns, date, window=252):
    """Ledoit-Wolf covariance from the last `window` daily returns ending at
    `date` (inclusive). Returns (cov DataFrame, shrinkage amount)."""
    hist = returns.loc[:date].iloc[-window:]
    if len(hist) < window:
        raise ValueError(f"only {len(hist)} days of history before {date}")
    lw = LedoitWolf().fit(hist.values)
    cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    return cov, lw.shrinkage_


if __name__ == "__main__":
    close = load_prices()
    mu, _ = load_forecasts("test")
    stocks = list(mu.columns)
    rets = daily_returns(close, stocks)
    dates = mu.index

    for d in [dates[0], dates[-1]]:
        cov, shrink = rolling_cov(rets, d)
        hist = rets.loc[:d].iloc[-252:]
        w = np.full(25, 1 / 25)
        lw_vol = np.sqrt(w @ cov.values @ w * 252)
        raw_vol = np.sqrt(w @ hist.cov().values @ w * 252)
        eig_min = np.linalg.eigvalsh(cov.values).min()
        print(f"\nrebalance date {d.date()}")
        print("  history used:", hist.index[0].date(), "->", hist.index[-1].date(),
              f"({len(hist)} days)")
        print("  shape:", cov.shape, "| symmetric:", np.allclose(cov, cov.T))
        print("  smallest eigenvalue (must be > 0):", f"{eig_min:.2e}")
        print(f"  shrinkage amount: {shrink:.3f}")
        print(f"  equal-weight annual vol: LW {lw_vol:.3f} vs raw sample {raw_vol:.3f}")

    # Leakage test: wreck every return AFTER the date; the covariance must not change.
    d = dates[100]
    cov_a, _ = rolling_cov(rets, d)
    rets_bad = rets.copy()
    rets_bad.loc[rets_bad.index > d] = 9.99
    cov_b, _ = rolling_cov(rets_bad, d)
    print("\nleakage test (must be True, future data changes nothing):",
          np.allclose(cov_a, cov_b))