"""Step 11: independent cross-checks.
(a) Re-solve the same optimisation problems with a different solver (cvxpy) and
    compare with the saved SLSQP and PSO weights.
(b) Recompute the information coefficient (IC) used to scale the forecast."""
from pathlib import Path
import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.stats import spearmanr

from portfolio_data import load_forecasts, PRED
from portfolio_mv import LAM, COST, IC_VAL, objective
from portfolio_opt import CAP, equal_weight
from portfolio_control import prepare

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"


def holdings_before(W, strategy, dates, real, stocks):
    """Drifted holdings just before each rebalance (what the optimiser starts from)."""
    tgt = W[W.strategy == strategy].set_index("date")[stocks]
    cur = np.zeros(len(stocks))
    prev = {}
    for i, d in enumerate(dates):
        r = real.loc[d, stocks].values
        if d in tgt.index:
            prev[i] = cur.copy() if i > 0 else equal_weight(len(stocks))
            cur = tgt.loc[d].values.copy()
        g = cur @ r
        cur = cur * (1 + r) / (1 + g)
    return prev


def solve_cvx(mu, S, w_prev, lam=LAM, c=COST, cap=CAP):
    n = len(mu)
    w = cp.Variable(n)
    obj = 1e4 * (mu @ w - lam * cp.quad_form(w, cp.psd_wrap(S)) - c * cp.norm1(w - w_prev))
    prob = cp.Problem(cp.Maximize(obj), [w >= 0, w <= cap, cp.sum(w) == 1])
    prob.solve()
    return np.clip(w.value, 0, cap), prob.status


if __name__ == "__main__":
    mu_df, real = load_forecasts("test")
    stocks = list(mu_df.columns)
    dates = mu_df.index
    W = pd.read_csv(OUT / "weights.csv", parse_dates=["date"])
    gap = pd.read_csv(OUT / "pso_vs_slsqp.csv", index_col=0, parse_dates=True)
    _, _, reb = prepare()
    book = {i: (S, mu) for i, S, mu, sd in reb}
    prev_s = holdings_before(W, "SLSQP+Ensemble", dates, real, stocks)
    prev_p = holdings_before(W, "PSO+Ensemble", dates, real, stocks)
    tw = {s: W[W.strategy == s].set_index("date")[stocks] for s in ("SLSQP+Ensemble", "PSO+Ensemble")}

    rows = []
    for i in sorted(book)[::5]:                       # every 5th rebalance: 15 dates
        S, mu = book[i]
        d = dates[i]
        obj = lambda w, p: 1e4 * objective(w, mu, S, p)
        w_c, st_c = solve_cvx(mu, S, prev_s[i])
        w_cp, _ = solve_cvx(mu, S, prev_p[i])
        o_cvx_s = obj(w_c, prev_s[i])
        o_slsqp = obj(tw["SLSQP+Ensemble"].loc[d].values, prev_s[i])
        o_cvx_p = obj(w_cp, prev_p[i])
        o_pso = obj(tw["PSO+Ensemble"].loc[d].values, prev_p[i])
        rows.append({"date": d.date(), "status": st_c,
                     "cvx_minus_slsqp_bps": o_cvx_s - o_slsqp,
                     "max_weight_diff_slsqp_vs_cvx": np.abs(w_c - tw["SLSQP+Ensemble"].loc[d].values).max(),
                     "cvx_minus_pso_bps": o_cvx_p - o_pso,
                     "saved_gap_slsqp_minus_pso_bps": gap.loc[d, "obj_slsqp_bps"] - gap.loc[d, "obj_pso_bps"]})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:10.5f}")
    print("(a) Independent solver (cvxpy) vs saved weights, 15 rebalances. Objectives in bps per 5-day period.")
    print(t.to_string(index=False))
    print(f"\n   SLSQP is optimal if cvxpy is not better: max (cvxpy - SLSQP) = {t.cvx_minus_slsqp_bps.max():.6f} bps "
          f"(about 0 or below means SLSQP matches the independent solver)")
    print(f"   largest weight difference between SLSQP and cvxpy solutions: {t.max_weight_diff_slsqp_vs_cvx.max():.5f}")
    print(f"   PSO shortfall measured by cvxpy: mean {t.cvx_minus_pso_bps.mean():.5f} bps, max {t.cvx_minus_pso_bps.max():.5f}; "
          f"saved SLSQP-based gap: mean {t.saved_gap_slsqp_minus_pso_bps.mean():.5f}, max {t.saved_gap_slsqp_minus_pso_bps.max():.5f}")
    t.to_csv(OUT / "crosscheck_cvxpy.csv", index=False)

    # (b) information coefficient used for the forecast scaling
    print("\n(b) Information coefficient (mean per-date Spearman correlation of forecast and next-day return)")
    for split in ("val", "test"):
        f = PRED / f"ensemble_{split}.csv"
        if not f.exists():
            print(f"   ensemble_{split}.csv not found, skipped")
            continue
        df = pd.read_csv(f)
        df.columns = [c.lower() for c in df.columns]
        ics = []
        for _, g in df.groupby("date"):
            if g["y_pred_opt"].nunique() > 1:
                ics.append(spearmanr(g["y_pred_opt"], g["y_true"])[0])
        print(f"   {split}: mean IC {np.mean(ics):.5f} over {len(ics)} dates")
    print(f"   IC_VAL used in the portfolio code: {IC_VAL}  (should match the validation line above)")