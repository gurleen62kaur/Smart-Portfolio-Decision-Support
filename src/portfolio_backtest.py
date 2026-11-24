"""Step 5: backtest of all strategies on the test period (net of costs).

Timeline for each test date t (index i):
  * if i is a multiple of H: rebalance using ONLY information up to the close
    of t (covariance from returns up to t, forecast made at t, history up to t);
    pay COST * turnover;
  * the portfolio then earns y_true[t] = return from close t to close t+1;
  * weights drift with that day's returns until the next rebalance.
Every strategy starts from cash, so the first purchase costs COST * 1."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

from portfolio_data import load_prices, load_forecasts
from portfolio_cov import daily_returns, rolling_cov
from portfolio_opt import equal_weight, min_variance
from portfolio_mv import (H, COST, LAM, shrink_forecast, slsqp_mv, pso_mv, objective)

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
STRATS = ["1/N", "MinVar", "ClassicalMV", "PSO+Ensemble", "SLSQP+Ensemble"]


def run(quick=False, seed=42):
    # seed 42 = the main results; any other seed writes to its own folder so nothing is overwritten
    out = OUT if seed == 42 else OUT / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pso_kw = dict(n_particles=60, iters=100, seed=seed) if quick else dict(n_particles=150, iters=400, seed=seed)

    close = load_prices()
    mu_df, real_df = load_forecasts("test")
    stocks = list(mu_df.columns)
    n = len(stocks)
    rets = daily_returns(close, stocks)
    dates = mu_df.index
    spy = close["SPY"].pct_change().shift(-1).reindex(dates)   # return t -> t+1

    w_cur = {s: np.zeros(n) for s in STRATS}      # drifted holdings (cash at start)
    gross = pd.DataFrame(index=dates, columns=STRATS + ["SPY"], dtype=float)
    net = gross.copy()
    turn_rows, weight_rows, gap_rows = [], [], []
    t_start = time.time()

    for i, d in enumerate(dates):
        r = real_df.loc[d, stocks].values.astype(float)
        cost_today = {s: 0.0 for s in STRATS}

        if i % H == 0:
            cov, _ = rolling_cov(rets, d)
            Sd = cov.values
            S = H * Sd
            sigma_d = np.sqrt(np.diag(Sd))
            prev = {s: (w_cur[s] if i > 0 else equal_weight(n)) for s in STRATS}

            mu_ens = H * shrink_forecast(mu_df.loc[d, stocks].values.astype(float), sigma_d)
            mu_hist = H * rets.loc[:d].iloc[-252:].mean().values

            target = {
                "1/N": equal_weight(n),
                "MinVar": min_variance(cov),
                "ClassicalMV": slsqp_mv(mu_hist, S, prev["ClassicalMV"]),
                "PSO+Ensemble": pso_mv(mu_ens, S, prev["PSO+Ensemble"], **pso_kw),
                "SLSQP+Ensemble": slsqp_mv(mu_ens, S, prev["SLSQP+Ensemble"]),
            }
            # validation: exact solver on the SAME problem the PSO strategy just solved
            w_ref = slsqp_mv(mu_ens, S, prev["PSO+Ensemble"])
            gap_rows.append({"date": d,
                "obj_slsqp_bps": 1e4 * objective(w_ref, mu_ens, S, prev["PSO+Ensemble"]),
                "obj_pso_bps": 1e4 * objective(target["PSO+Ensemble"], mu_ens, S, prev["PSO+Ensemble"])})

            trow = {"date": d}
            for s in STRATS:
                turnover = np.abs(target[s] - w_cur[s]).sum()   # real turnover vs drifted holdings
                cost_today[s] = COST * turnover
                trow[s] = turnover
                w_cur[s] = target[s].copy()
                weight_rows.append({"strategy": s, "date": d, **dict(zip(stocks, target[s]))})
            turn_rows.append(trow)
            if (i // H) % 10 == 0:
                print(f"  rebalance {i // H + 1}/{len(range(0, len(dates), H))}  "
                      f"{d.date()}  elapsed {time.time() - t_start:.0f}s", flush=True)

        for s in STRATS:
            g = float(w_cur[s] @ r)
            gross.loc[d, s] = g
            net.loc[d, s] = g - cost_today[s]
            w_cur[s] = w_cur[s] * (1 + r) / (1 + g)           # drift
        gross.loc[d, "SPY"] = spy.loc[d]
        net.loc[d, "SPY"] = spy.loc[d] - (COST if i == 0 else 0.0)   # one purchase, then hold

    gross.to_csv(out / "daily_returns_gross.csv")
    net.to_csv(out / "daily_returns_net.csv")
    pd.DataFrame(turn_rows).set_index("date").to_csv(out / "turnover.csv")
    pd.DataFrame(weight_rows).to_csv(out / "weights.csv", index=False)
    pd.DataFrame(gap_rows).set_index("date").to_csv(out / "pso_vs_slsqp.csv")
    return gross, net, pd.DataFrame(turn_rows).set_index("date"), pd.DataFrame(gap_rows).set_index("date")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer PSO particles/iterations for a fast test")
    ap.add_argument("--seed", type=int, default=42, help="PSO seed; 42 = main results, others go to reports/portfolio/seed_N")
    args = ap.parse_args()
    gross, net, turn, gap = run(quick=args.quick, seed=args.seed)
    print(f"\nPSO seed used: {args.seed}")

    print("\nQuick summary on the test period (annualised, 252 days, no risk-free rate):")
    print(f"{'strategy':16s} {'ret(net)':>9s} {'vol':>7s} {'Sharpe':>7s} {'cum(net)':>9s} "
          f"{'avg turn':>9s} {'cost paid':>10s}")
    for s in net.columns:
        x = net[s].astype(float)
        cost = (gross[s] - net[s]).astype(float).sum()
        at = turn[s].mean() if s in turn.columns else float("nan")
        print(f"{s:16s} {x.mean() * 252:9.3f} {x.std() * np.sqrt(252):7.3f} "
              f"{x.mean() / x.std() * np.sqrt(252):7.2f} {(1 + x).prod() - 1:9.3f} "
              f"{at:9.3f} {cost:10.4f}")
    g = gap["obj_slsqp_bps"] - gap["obj_pso_bps"]
    print(f"\nPSO vs SLSQP on the same problem ({len(g)} rebalances): "
          f"mean gap {g.mean():.4f} bps, max {g.max():.4f}, min {g.min():.4f}, "
          f"PSO better in {(g < -1e-9).sum()} cases")