"""Independent audit of the portfolio part. Re-checks the saved outputs with
separate code (it does not reuse the backtest loop), so mistakes show up.
Run AFTER portfolio_backtest.py and portfolio_metrics.py."""
from pathlib import Path
import numpy as np
import pandas as pd

from portfolio_data import load_prices, load_forecasts
from portfolio_cov import daily_returns, rolling_cov
from portfolio_opt import CAP, min_variance
from portfolio_mv import H, COST

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


W = pd.read_csv(OUT / "weights.csv", parse_dates=["date"])
net = pd.read_csv(OUT / "daily_returns_net.csv", index_col=0, parse_dates=True)
gross = pd.read_csv(OUT / "daily_returns_gross.csv", index_col=0, parse_dates=True)
turn = pd.read_csv(OUT / "turnover.csv", index_col=0, parse_dates=True)
mu_df, real = load_forecasts("test")
stocks = list(mu_df.columns)
dates = mu_df.index
close = load_prices()
strats = [s for s in W.strategy.unique()]

# 1. Weights obey the rules
for s in strats:
    w = W[W.strategy == s][stocks].values
    check(f"constraints {s}", abs(w.sum(axis=1) - 1).max() < 1e-8 and w.min() > -1e-9 and w.max() < CAP + 1e-9,
          f"(sum err {abs(w.sum(axis=1) - 1).max():.1e}, min {w.min():.1e}, max {w.max():.4f})")

# 2. Rebuild every return from the saved weights with separate code
for s in strats:
    tgt = W[W.strategy == s].set_index("date")[stocks]
    cur = np.zeros(len(stocks))
    g_list, t_list = [], {}
    for i, d in enumerate(dates):
        r = real.loc[d, stocks].values
        if d in tgt.index:
            t_list[d] = np.abs(tgt.loc[d].values - cur).sum()
            cur = tgt.loc[d].values.copy()
        g = cur @ r
        g_list.append(g)
        cur = cur * (1 + r) / (1 + g)
    g_re = pd.Series(g_list, index=dates)
    check(f"gross returns {s}", np.allclose(g_re, gross[s], atol=1e-12),
          f"(max diff {np.abs(g_re - gross[s]).max():.1e})")
    t_re = pd.Series(t_list)
    check(f"turnover {s}", np.allclose(t_re.values, turn[s].values, atol=1e-10),
          f"(max diff {np.abs(t_re.values - turn[s].values).max():.1e})")
    cost_re = pd.Series(0.0, index=dates)
    for d, v in t_list.items():
        cost_re[d] = COST * v
    check(f"net = gross - cost {s}", np.allclose(gross[s] - cost_re, net[s], atol=1e-12))

# 3. SPY from prices
spy = close["SPY"].pct_change().shift(-1).reindex(dates)
exp = spy.copy(); exp.iloc[0] -= COST
check("SPY return and single purchase cost", np.allclose(net["SPY"], exp, atol=1e-12))

# 4. Realised returns used = true next-day price return (no off-by-one)
nxt = close[stocks].pct_change().shift(-1).reindex(dates)
check("y_true equals next-day price return", np.abs(real[stocks] - nxt).max().max() < 1e-10)

# 5. No look-ahead: re-solve MinVar with prices TRUNCATED at the rebalance date
for d in [dates[0], dates[H * 20], dates[H * 50]]:
    cut = close.loc[:d]                              # future prices removed entirely
    cov, _ = rolling_cov(daily_returns(cut, stocks), d)
    w_cut = min_variance(cov)
    w_saved = W[(W.strategy == "MinVar") & (W.date == d)][stocks].values[0]
    check(f"MinVar at {d.date()} identical when future prices removed",
          np.abs(w_cut - w_saved).max() < 1e-6, f"(max diff {np.abs(w_cut - w_saved).max():.1e})")

# 6. Metrics recomputed with different code
m = pd.read_csv(OUT / "metrics_net.csv", index_col=0)
for s in net.columns:
    x = net[s].values
    sh = x.mean() / x.std(ddof=1) * np.sqrt(252)
    wealth = np.cumprod(1 + x)
    mdd = (wealth / np.maximum.accumulate(wealth) - 1).min()
    q = np.quantile(x, 0.05)
    ok = (abs(sh - m.loc[s, "sharpe"]) < 1e-9 and abs(mdd - m.loc[s, "max_drawdown"]) < 1e-9
          and abs(-x[x <= q].mean() - m.loc[s, "CVaR95"]) < 1e-9)
    check(f"metrics {s} (Sharpe, max drawdown, CVaR95)", ok)

# 7. PSO vs exact solver: where do the realised differences come from?
print("\n--- PSO vs SLSQP (same problem) diagnostics ---")
wp = W[W.strategy == "PSO+Ensemble"].set_index("date")[stocks]
ws = W[W.strategy == "SLSQP+Ensemble"].set_index("date")[stocks]
print(f"mean |w_PSO - w_SLSQP| per rebalance (sum over stocks): {(wp - ws).abs().sum(axis=1).mean():.3f}")
print(f"positions > 0.1%:  PSO {(wp > 0.001).sum(axis=1).mean():.1f}  vs  SLSQP {(ws > 0.001).sum(axis=1).mean():.1f}")
d = net["PSO+Ensemble"] - net["SLSQP+Ensemble"]
print(f"daily net return difference (PSO - SLSQP): mean {d.mean() * 252:.4f} per year, "
      f"t-stat {d.mean() / d.std(ddof=1) * np.sqrt(len(d)):.2f}")
print("\nSUMMARY:", f"{sum(results)}/{len(results)} checks passed")