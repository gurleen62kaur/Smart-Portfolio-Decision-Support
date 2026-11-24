"""Step 4: mean-variance with transaction cost, solved by SLSQP and by PSO.
Maximize  w'mu - lam * w'S w - c * sum|w - w_prev|
s.t. long-only, sum(w)=1, w<=0.20.  mu, S are per holding period (H days)."""
import time
import numpy as np
from scipy.optimize import minimize

from portfolio_opt import CAP, equal_weight, project_capped_simplex

H = 5            # days between rebalances (weekly)
LAM = 5.0        # risk aversion, SAME for SLSQP and PSO
COST = 0.0010    # 10 bps per unit turnover
IC_VAL = 0.0103  # mean validation IC of the ensemble (not from test)


def shrink_forecast(mu_row, sigma_d, ic=IC_VAL):
    """Cross-sectional z-score, then scale so tilts are only as big as an IC of
    `ic` can justify: mu_i = ic * sigma_i * z_i  (daily units)."""
    s = mu_row.std(ddof=0)
    if s < 1e-15:
        return np.zeros_like(mu_row)
    return ic * sigma_d * (mu_row - mu_row.mean()) / s


def objective(w, mu, S, w_prev, lam=LAM, c=COST):
    return w @ mu - lam * (w @ S @ w) - c * np.abs(w - w_prev).sum()


def project_batch(X, cap=CAP, iters=100):
    """Row-wise exact projection onto {0<=w<=cap, sum=1} (same idea as
    project_capped_simplex, vectorised so PSO is fast)."""
    lo = X.min(axis=1) - cap
    hi = X.max(axis=1)
    for _ in range(iters):
        tau = 0.5 * (lo + hi)
        too_big = np.clip(X - tau[:, None], 0, cap).sum(axis=1) > 1
        lo = np.where(too_big, tau, lo)
        hi = np.where(too_big, hi, tau)
    return np.clip(X - (0.5 * (lo + hi))[:, None], 0, cap)


def slsqp_mv(mu, S, w_prev, lam=LAM, c=COST, cap=CAP):
    """Exact solver. The cost term |w - w_prev| is handled with helper
    variables t >= |w - w_prev| (two simple inequality constraints), which
    SLSQP solves reliably. Starts from the nearest valid portfolio to w_prev
    (drifted weights can sit slightly above the cap). If SLSQP's line search
    stalls, it retries with a looser tolerance and then a smaller objective
    scale; the first setting is the default, so normal results are unchanged."""
    n = len(mu)
    I = np.eye(n)
    cons = [
        {"type": "eq", "fun": lambda z: z[:n].sum() - 1,
         "jac": lambda z: np.r_[np.ones(n), np.zeros(n)]},
        {"type": "ineq", "fun": lambda z: z[n:] - (z[:n] - w_prev),
         "jac": lambda z: np.hstack([-I, I])},
        {"type": "ineq", "fun": lambda z: z[n:] + (z[:n] - w_prev),
         "jac": lambda z: np.hstack([I, I])},
    ]
    w0 = project_capped_simplex(w_prev, cap)
    z0 = np.r_[w0, np.abs(w0 - w_prev)]
    for ftol, K in ((1e-9, 1e4), (1e-8, 1e4), (1e-7, 1e4),
                    (1e-7, 1e3), (1e-6, 1e3), (1e-6, 1e2)):
        def f(z, K=K):
            return K * (-(z[:n] @ mu) + lam * (z[:n] @ S @ z[:n]) + c * z[n:].sum())

        def grad(z, K=K):
            g = np.zeros(2 * n)
            g[:n] = K * (-mu + 2 * lam * S @ z[:n])
            g[n:] = K * c
            return g

        res = minimize(f, z0, jac=grad, constraints=cons, method="SLSQP",
                       bounds=[(0, cap)] * n + [(0, None)] * n,
                       options={"ftol": ftol, "maxiter": 3000})
        if res.success:
            # exact projection removes tiny solver round-off (e.g. -1e-12)
            return project_batch(res.x[None, :n], cap)[0]
    raise RuntimeError(res.message)

def pso_mv(mu, S, w_prev, lam=LAM, c=COST, cap=CAP,
           n_particles=150, iters=400, seed=42, history=None):
    """Particle swarm. Fixed seed. Every particle is projected to the feasible
    set after every move. Starts include w_prev and 1/N."""
    rng = np.random.default_rng(seed)
    n = len(mu)

    def fit(X):
        return (X @ mu - lam * np.einsum("pi,ij,pj->p", X, S, X)
                - c * np.abs(X - w_prev).sum(axis=1))

    X = project_batch(rng.random((n_particles, n)), cap)
    X[0], X[1] = project_batch(np.asarray(w_prev)[None, :], cap)[0], equal_weight(n)
    V = np.zeros_like(X)
    pbest, pf = X.copy(), fit(X)
    g = pbest[pf.argmax()].copy()
    for t in range(iters):
        inertia = 0.9 - 0.5 * t / iters
        r1, r2 = rng.random((2, n_particles, n))
        V = inertia * V + 1.5 * r1 * (pbest - X) + 1.5 * r2 * (g - X)
        X = project_batch(X + V, cap)
        f = fit(X)
        better = f > pf
        pbest[better], pf[better] = X[better], f[better]
        g = pbest[pf.argmax()].copy()
        if history is not None:
            history.append(float(pf.max()))
    return g


def problem_at(rets, mu_df, date, cov_fn):
    """Build (mu, S) per H-day period for one rebalance date, past data only."""
    cov, _ = cov_fn(rets, date)
    sigma_d = np.sqrt(np.diag(cov.values))
    mu = H * shrink_forecast(mu_df.loc[date].values, sigma_d)
    return mu, H * cov.values


if __name__ == "__main__":
    from portfolio_data import load_prices, load_forecasts
    from portfolio_cov import daily_returns, rolling_cov

    close = load_prices()
    mu_df, _ = load_forecasts("test")
    stocks = list(mu_df.columns)
    rets = daily_returns(close, stocks)

    # batch projection must equal the single-vector projection
    rng = np.random.default_rng(1)
    Xt = rng.normal(0, 0.3, (50, 25))
    gap = max(np.abs(project_batch(Xt)[i] - project_capped_simplex(Xt[i])).max()
              for i in range(50))
    print(f"batch vs single projection, max gap: {gap:.2e}\n")

    dates = mu_df.index[::H][:10]          # first 10 weekly rebalances
    w_prev = equal_weight(25)
    print("date        obj_eq  obj_SLSQP  obj_PSO   gap(S-P)  turn_S turn_P  maxdiff   secs")
    print("            (all objectives in bps per 5-day period)")
    for d in dates:
        mu, S = problem_at(rets, mu_df, d, rolling_cov)
        t0 = time.time()
        w_s = slsqp_mv(mu, S, w_prev)
        w_p = pso_mv(mu, S, w_prev)
        secs = time.time() - t0
        o = lambda w: 1e4 * objective(w, mu, S, w_prev)
        print(f"{d.date()}  {o(equal_weight(25)):7.3f}  {o(w_s):8.3f}  {o(w_p):8.3f}  "
              f"{o(w_s) - o(w_p):8.4f}  {np.abs(w_s - w_prev).sum():.3f}  "
              f"{np.abs(w_p - w_prev).sum():.3f}  {np.abs(w_s - w_p).max():.4f}  {secs:4.1f}")
        assert abs(w_s.sum() - 1) < 1e-8 and w_s.max() <= CAP + 1e-8 and w_s.min() >= -1e-8
        assert abs(w_p.sum() - 1) < 1e-8 and w_p.max() <= CAP + 1e-8 and w_p.min() >= -1e-8
        w_prev = w_s          # same starting point for both on the next date
    print("\nconstraint checks passed for both solvers")