"""Step 3: constraint handling, 1/N and minimum variance.
Rules everywhere: long-only, fully invested (sum = 1), max 20% per stock."""
import numpy as np
from scipy.optimize import minimize

CAP = 0.20
ANN = 252


def equal_weight(n):
    return np.full(n, 1.0 / n)


def project_capped_simplex(x, cap=CAP, tol=1e-12):
    """Nearest point to x with 0 <= w <= cap and sum(w) = 1.
    Solution has the form w = clip(x - tau, 0, cap); we find tau by bisection
    because sum(w) falls as tau rises. Exact, so every PSO particle is valid."""
    x = np.asarray(x, dtype=float)
    lo, hi = x.min() - cap, x.max()          # sum(w) = n*cap at lo, 0 at hi
    for _ in range(200):
        tau = 0.5 * (lo + hi)
        s = np.clip(x - tau, 0.0, cap).sum()
        if abs(s - 1.0) < tol:
            break
        if s > 1.0:
            lo = tau
        else:
            hi = tau
    return np.clip(x - tau, 0.0, cap)


def min_variance(cov, cap=CAP):
    """Lowest-risk fully invested long-only portfolio with the cap.
    Uses annualized covariance so the numbers are well scaled for SLSQP."""
    S = np.asarray(cov) * ANN
    n = S.shape[0]
    res = minimize(
        lambda w: w @ S @ w,
        equal_weight(n),
        jac=lambda w: 2 * S @ w,
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"min variance failed: {res.message}")
    return res.x


if __name__ == "__main__":
    from portfolio_data import load_prices, load_forecasts
    from portfolio_cov import daily_returns, rolling_cov

    close = load_prices()
    mu, _ = load_forecasts("test")
    stocks = list(mu.columns)
    rets = daily_returns(close, stocks)

    # ---- projection tests ----
    rng = np.random.default_rng(0)
    ok_bounds, ok_idem, worst_gap = True, True, 0.0
    for _ in range(200):
        x = rng.normal(0, 0.3, 25)
        w = project_capped_simplex(x)
        ok_bounds &= bool(abs(w.sum() - 1) < 1e-9 and w.min() >= -1e-12 and w.max() <= CAP + 1e-12)
        ok_idem &= bool(np.allclose(project_capped_simplex(w), w, atol=1e-9))
    # compare with a trusted solver on one vector: same nearest point?
    x = rng.normal(0, 0.3, 25)
    ref = minimize(lambda w: ((w - x) ** 2).sum(), equal_weight(25),
                   jac=lambda w: 2 * (w - x), bounds=[(0, CAP)] * 25,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"ftol": 1e-14}).x
    worst_gap = np.abs(ref - project_capped_simplex(x)).max()
    print("projection: sum=1, 0<=w<=0.2 on 200 random points:", ok_bounds)
    print("projection: already-valid point unchanged:", ok_idem)
    print(f"projection vs SLSQP reference, max weight gap: {worst_gap:.2e}")

    # ---- portfolios on the first and last rebalance dates ----
    for d in [mu.index[0], mu.index[-1]]:
        cov, _ = rolling_cov(rets, d)
        S = cov.values * ANN
        w_eq, w_mv = equal_weight(25), min_variance(cov)
        vol = lambda w: np.sqrt(w @ S @ w)
        print(f"\n{d.date()}")
        print(f"  1/N     : vol {vol(w_eq):.3f}")
        print(f"  min-var : vol {vol(w_mv):.3f} | sum {w_mv.sum():.6f} | "
              f"max w {w_mv.max():.3f} | min w {w_mv.min():.4f} | "
              f"stocks held (>0.1%): {(w_mv > 0.001).sum()}")
        top = sorted(zip(stocks, w_mv), key=lambda t: -t[1])[:3]
        print("  top 3 holdings:", ", ".join(f"{t} {w:.2f}" for t, w in top))