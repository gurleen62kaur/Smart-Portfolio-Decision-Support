"""Step 9: do the forecasts add anything beyond risk control?
(a) no-forecast control, (b) shuffled-forecast test, (c) lambda / cost sensitivity.
Uses the exact solver (SLSQP) with the same rules as the backtest."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

from portfolio_data import load_prices, load_forecasts
from portfolio_cov import daily_returns, rolling_cov
from portfolio_opt import equal_weight
from portfolio_mv import H, LAM, COST, IC_VAL, shrink_forecast, slsqp_mv
from portfolio_stats import bootstrap_diff

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
ANN = 252


def prepare():
    close = load_prices()
    mu_df, real_df = load_forecasts("test")
    stocks = list(mu_df.columns)
    rets = daily_returns(close, stocks)
    reb = []
    for i, d in enumerate(mu_df.index):
        if i % H == 0:
            cov, _ = rolling_cov(rets, d)
            sigma_d = np.sqrt(np.diag(cov.values))
            mu = H * shrink_forecast(mu_df.loc[d, stocks].values.astype(float), sigma_d)
            reb.append((i, H * cov.values, mu, sigma_d))
    return mu_df.index, real_df[stocks].values.astype(float), reb


def simulate(R, reb, mode="forecast", lam=LAM, cost=COST, seed=0):
    """Same timeline as the backtest: rebalance every H days using information
    up to that day, pay cost*turnover, earn that day's return, drift."""
    n = R.shape[1]
    rng = np.random.default_rng(seed)
    book = {i: (S, mu, sd) for i, S, mu, sd in reb}
    w = np.zeros(n)
    net = np.zeros(len(R))
    turns = []
    for i in range(len(R)):
        c = 0.0
        if i in book:
            S, mu, sd = book[i]
            if mode == "none":
                mu = np.zeros(n)
            elif mode == "shuffle":
                mu = rng.permutation(mu)
            elif mode == "voltilt":      # a "forecast" that only says: riskier stocks earn more
                z = (sd - sd.mean()) / sd.std()
                mu = H * IC_VAL * sd * z
            prev = w if i > 0 else equal_weight(n)
            tgt = slsqp_mv(mu, S, prev, lam=lam, c=cost)
            t = np.abs(tgt - w).sum()
            c = cost * t
            turns.append(t)
            w = tgt
        g = w @ R[i]
        net[i] = g - c
        w = w * (1 + R[i]) / (1 + g)
    return net, float(np.mean(turns))


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(ANN)


def row(x, turn):
    return {"ann_return": x.mean() * ANN, "ann_vol": x.std(ddof=1) * np.sqrt(ANN),
            "sharpe": sharpe(x), "avg_turnover": turn}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="5 shuffles, smaller sensitivity grid")
    args = ap.parse_args()
    n_shuf = 5 if args.quick else 20
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:8.3f}")

    t0 = time.time()
    dates, R, reb = prepare()
    net_saved = pd.read_csv(OUT / "daily_returns_net.csv", index_col=0, parse_dates=True)

    # 0. the simulation must reproduce the saved SLSQP+Ensemble backtest exactly
    net_f, turn_f = simulate(R, reb, "forecast")
    diff = np.abs(net_f - net_saved["SLSQP+Ensemble"].values).max()
    print(f"[{'PASS' if diff < 1e-8 else 'FAIL'}] simulation reproduces saved SLSQP+Ensemble "
          f"returns (max diff {diff:.1e})")

    # 1. no-forecast control
    net_n, turn_n = simulate(R, reb, "none")
    tab = pd.DataFrame({"SLSQP, real forecast": row(net_f, turn_f),
                        "SLSQP, NO forecast": row(net_n, turn_n)}).T
    print("\n1) Real forecast vs no forecast (same optimizer, net of costs)")
    print(tab)
    ser_f = pd.Series(net_f, index=dates)
    ser_n = pd.Series(net_n, index=dates)
    rows = []
    for L in (10, 20):
        for label, a in (("SLSQP real forecast", ser_f), ("PSO+Ensemble", net_saved["PSO+Ensemble"])):
            d, lo, hi, p = bootstrap_diff(a, ser_n, L)
            rows.append({"block_days": L, "strategy": label, "minus": "no forecast",
                         "sharpe_diff": d, "CI95_low": lo, "CI95_high": hi, "p_value": p})
    boot = pd.DataFrame(rows)
    print("\nSharpe difference vs the no-forecast control (paired block bootstrap, 5000 resamples)")
    print(boot.to_string(index=False))

    # 1b. is the forecast just a volatility tilt?
    cors = []
    for i, S, mu, sd in reb:
        cors.append(pd.Series(mu).rank().corr(pd.Series(sd).rank()))
    net_v, turn_v = simulate(R, reb, "voltilt")
    print(f"\n1b) Is the forecast just a volatility tilt?")
    print(f"   average cross-sectional rank correlation between forecast and stock volatility: "
          f"{np.mean(cors):.3f}")
    print(pd.DataFrame({"SLSQP, real forecast": row(net_f, turn_f),
                        "SLSQP, volatility-tilt only": row(net_v, turn_v),
                        "SLSQP, NO forecast": row(net_n, turn_n)}).T)
    d, lo, hi, p = bootstrap_diff(ser_f, pd.Series(net_v, index=dates), 10)
    print(f"   Sharpe difference real forecast minus volatility-tilt: {d:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  p={p:.3f}")

    # 2. shuffled forecasts
    shuf = []
    for s in range(n_shuf):
        x, _ = simulate(R, reb, "shuffle", seed=100 + s)
        shuf.append(sharpe(x))
        print(f"  shuffle {s + 1}/{n_shuf}  Sharpe {shuf[-1]:.3f}  elapsed {time.time() - t0:.0f}s", flush=True)
    shuf = np.array(shuf)
    real_sh = sharpe(net_f)
    print(f"\n2) Shuffled-forecast test ({n_shuf} random reassignments of the same forecasts)")
    print(f"   Sharpe of shuffled forecasts: mean {shuf.mean():.3f}, std {shuf.std(ddof=1):.3f}, "
          f"range {shuf.min():.3f} to {shuf.max():.3f}")
    print(f"   Sharpe of the real forecast : {real_sh:.3f}")
    print(f"   share of shuffles at least as good as the real forecast: "
          f"{np.mean(shuf >= real_sh):.2f}  (about 0.5 or more means the real forecast is no better than noise)")

    # 3. sensitivity to lambda and cost
    grid = [(l, COST) for l in ([2, 20] if args.quick else [2, 5, 10, 20])] + \
           [(LAM, c) for c in ([0.0, 0.002] if args.quick else [0.0, 0.0005, 0.002])]
    sens = []
    for lam, cost in grid:
        a, ta = simulate(R, reb, "forecast", lam=lam, cost=cost)
        b, tb = simulate(R, reb, "none", lam=lam, cost=cost)
        sens.append({"lambda": lam, "cost_bps": cost * 1e4, "sharpe_forecast": sharpe(a),
                     "sharpe_no_forecast": sharpe(b), "difference": sharpe(a) - sharpe(b),
                     "turnover_forecast": ta, "turnover_no_forecast": tb})
    sens = pd.DataFrame(sens)
    print("\n3) Sensitivity: does the forecast help under other lambda / cost settings?")
    print(sens.to_string(index=False))

    pd.DataFrame({"SLSQP, real forecast": row(net_f, turn_f),
                  "SLSQP, volatility-tilt only": row(net_v, turn_v),
                  "SLSQP, NO forecast": row(net_n, turn_n)}).T.to_csv(OUT / "control_forecast_vs_none.csv")
    tab.to_csv(OUT / "control_forecast_vs_none_basic.csv")
    boot.to_csv(OUT / "control_bootstrap.csv", index=False)
    pd.DataFrame({"shuffle_sharpe": shuf}).to_csv(OUT / "control_shuffled.csv", index=False)
    sens.to_csv(OUT / "control_sensitivity.csv", index=False)
    print(f"\nsaved control_*.csv in reports/portfolio  (total {time.time() - t0:.0f}s)")