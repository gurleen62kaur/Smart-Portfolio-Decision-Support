"""Step 7: (a) block bootstrap of Sharpe differences, (b) regime analysis."""
from pathlib import Path
import numpy as np
import pandas as pd

from portfolio_data import load_prices

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
ANN = 252
FOCUS = "PSO+Ensemble"
BENCH = ["1/N", "MinVar", "ClassicalMV", "SPY", "SLSQP+Ensemble"]
B = 5000
BLOCKS = (10, 20)
SEED = 42


def sharpe_rows(R):
    """Annualised Sharpe of every row of a (resamples x days) array (rf = 0)."""
    return R.mean(axis=1) / R.std(axis=1, ddof=1) * np.sqrt(ANN)


def block_indices(T, L, B, rng):
    """Circular block bootstrap: B resamples of T day-indices, built from
    blocks of L consecutive days (wrapping around the end)."""
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % T
    return idx.reshape(B, nb * L)[:, :T]


def bootstrap_diff(a, b, L, B=B, seed=SEED):
    """Sharpe(a) - Sharpe(b). The SAME resampled days are used for both
    strategies, so their correlation is kept (a paired bootstrap)."""
    rng = np.random.default_rng(seed)
    a, b = a.values, b.values
    idx = block_indices(len(a), L, B, rng)
    d_obs = sharpe_rows(a[None, :])[0] - sharpe_rows(b[None, :])[0]
    d_boot = sharpe_rows(a[idx]) - sharpe_rows(b[idx])
    lo, hi = np.percentile(d_boot, [2.5, 97.5])
    # two-sided p-value for H0: difference = 0 (bootstrap distribution re-centred on 0)
    p = float(np.mean(np.abs(d_boot - d_obs) >= abs(d_obs)))
    return d_obs, lo, hi, p


def regimes(close, dates):
    """Regime label on each date, using ONLY information up to that date.
    vol:   SPY 20-day realised vol above / below its median over all earlier days.
    trend: SPY 60-day return positive (up) / negative (down)."""
    spy = close["SPY"]
    ret = spy.pct_change()
    vol20 = ret.rolling(20).std()
    med = vol20.expanding(min_periods=252).median()
    mom60 = spy / spy.shift(60) - 1
    lab = pd.DataFrame({
        "vol": np.where(vol20 > med, "high_vol", "low_vol"),
        "trend": np.where(mom60 > 0, "up", "down"),
    }, index=spy.index)
    return lab.loc[dates]


def perf(r):
    r = r.astype(float)
    sd = r.std(ddof=1)
    return {"days": len(r), "ann_return": r.mean() * ANN, "ann_vol": sd * np.sqrt(ANN),
            "sharpe": r.mean() / sd * np.sqrt(ANN) if sd > 0 else np.nan}


if __name__ == "__main__":
    net = pd.read_csv(OUT / "daily_returns_net.csv", index_col=0, parse_dates=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:8.3f}")

    # ---------- (a) bootstrap ----------
    rows = []
    for L in BLOCKS:
        for bnch in BENCH:
            d, lo, hi, p = bootstrap_diff(net[FOCUS], net[bnch], L)
            rows.append({"block_days": L, "vs": bnch, "sharpe_diff": d,
                         "CI95_low": lo, "CI95_high": hi, "p_value": p,
                         "CI_contains_0": lo <= 0 <= hi})
    boot = pd.DataFrame(rows)
    boot.to_csv(OUT / "bootstrap_sharpe_diff.csv", index=False)
    print(f"Sharpe difference: {FOCUS} minus benchmark (net of costs), "
          f"{B} paired block-bootstrap resamples, {len(net)} days")
    print(boot.to_string(index=False))

    # ---------- (b) regimes ----------
    lab = regimes(load_prices(), net.index)
    out = []
    for kind in ("vol", "trend"):
        for reg in sorted(lab[kind].unique()):
            mask = lab[kind] == reg
            for s in net.columns:
                out.append({"split": kind, "regime": reg, "strategy": s, **perf(net.loc[mask, s])})
    reg_tbl = pd.DataFrame(out)
    reg_tbl.to_csv(OUT / "regime_analysis.csv", index=False)

    print("\nRegime analysis (net of costs). Regime is known at the close of each day.")
    for kind in ("vol", "trend"):
        print(f"\n--- split by {kind} ---")
        sub = reg_tbl[reg_tbl.split == kind]
        for reg in sub.regime.unique():
            n_days = int(sub[sub.regime == reg].days.iloc[0])
            warn = "   <-- very few days, do not over-interpret" if n_days < 60 else ""
            print(f"\n{reg}: {n_days} days{warn}")
            print(sub[sub.regime == reg].set_index("strategy")[["ann_return", "ann_vol", "sharpe"]])