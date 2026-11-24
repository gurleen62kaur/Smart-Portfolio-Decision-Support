"""Step 10: extra analyses and figures for the report (reads the saved outputs).
Writes PNG figures to reports/portfolio/figures and CSV tables to reports/portfolio."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from portfolio_data import load_forecasts
from portfolio_opt import equal_weight
from portfolio_mv import H, COST, LAM, slsqp_mv, pso_mv, objective
from portfolio_control import prepare, simulate, sharpe

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
FIG = OUT / "figures"
ANN = 252

SECTOR = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication", "META": "Communication", "VZ": "Communication",
    "AMZN": "Cons. Discretionary", "HD": "Cons. Discretionary",
    "KO": "Cons. Staples", "PG": "Cons. Staples", "WMT": "Cons. Staples",
    "BAC": "Financials", "JPM": "Financials", "V": "Financials",
    "JNJ": "Health Care", "MRK": "Health Care", "PFE": "Health Care", "UNH": "Health Care",
    "CAT": "Industrials", "HON": "Industrials",
    "CVX": "Energy", "XOM": "Energy",
    "LIN": "Materials", "NEE": "Utilities", "AMT": "Real Estate",
}
SECTORS = ["Technology", "Communication", "Cons. Discretionary", "Cons. Staples", "Financials",
           "Health Care", "Industrials", "Energy", "Materials", "Utilities", "Real Estate"]
SCOL = dict(zip(SECTORS, list(plt.cm.tab10.colors) + [(0.3, 0.3, 0.3)]))
ORDER = [t for sec in SECTORS for t in sorted(k for k, v in SECTOR.items() if v == sec)]
STRAT_COL = {"1/N": "#7f7f7f", "MinVar": "#2ca02c", "ClassicalMV": "#ff7f0e",
             "PSO+Ensemble": "#d62728", "SLSQP+Ensemble": "#1f77b4", "SPY": "#9467bd"}
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:8.3f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=140)
    plt.close(fig)
    print(f"  saved figures/{name}")


def max_dd(r):
    w = np.cumprod(1 + r)
    return float((w / np.maximum.accumulate(w) - 1).min())


def holdings_before(W, strategy, dates, real, stocks):
    """Drifted holdings just before each rebalance (what the optimizer starts from)."""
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller sensitivity grid")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mu_df, real = load_forecasts("test")
    stocks = list(mu_df.columns)
    assert set(stocks) == set(SECTOR), "sector map does not match the 25 tickers"
    dates = mu_df.index
    r = real[ORDER]
    W = pd.read_csv(OUT / "weights.csv", parse_dates=["date"])
    turn = pd.read_csv(OUT / "turnover.csv", index_col=0, parse_dates=True)
    gap = pd.read_csv(OUT / "pso_vs_slsqp.csv", index_col=0, parse_dates=True)
    boot = pd.read_csv(OUT / "bootstrap_sharpe_diff.csv")
    reg = pd.read_csv(OUT / "regime_analysis.csv")

    # ---------------- 1. per-stock statistics ----------------
    T = len(r)
    rows = []
    for t in ORDER:
        x = r[t].values
        rows.append({"ticker": t, "sector": SECTOR[t],
                     "ann_return": float(np.prod(1 + x) ** (ANN / T) - 1),
                     "ann_vol": float(x.std(ddof=1) * np.sqrt(ANN)),
                     "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(ANN)),
                     "max_drawdown": max_dd(x)})
    ps = pd.DataFrame(rows).set_index("ticker")
    ps.to_csv(OUT / "per_stock_stats.csv")
    print("\n1) Per-stock statistics over the test period (buy-and-hold, rf = 0)")
    print(ps.to_string())
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    for a, col, title in zip(ax.ravel(), ["ann_return", "ann_vol", "sharpe", "max_drawdown"],
                             ["Annualised return", "Annualised volatility", "Sharpe ratio", "Maximum drawdown"]):
        a.barh(ps.index[::-1], ps[col][::-1], color=[SCOL[s] for s in ps.sector[::-1]])
        a.set_title(title)
        a.axvline(0, color="k", lw=0.6)
        a.tick_params(axis="y", labelsize=8)
    fig.legend(handles=[Patch(color=SCOL[s], label=s) for s in SECTORS], loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Per-stock statistics, test period")
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(FIG / "per_stock_stats.png", dpi=140)
    plt.close(fig)
    print("  saved figures/per_stock_stats.png")

    # ---------------- 2. correlation heatmap ----------------
    corr = r.corr()
    corr.to_csv(OUT / "stock_correlation.csv")
    sec_arr = np.array([SECTOR[t] for t in ORDER])
    same = sec_arr[:, None] == sec_arr[None, :]
    off = ~np.eye(len(ORDER), dtype=bool)
    print(f"\n2) Correlation of daily returns: average within same sector "
          f"{corr.values[same & off].mean():.3f}, across sectors {corr.values[~same].mean():.3f}")
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER, fontsize=8)
    pos = 0
    for sec in SECTORS:
        k = int((sec_arr == sec).sum())
        if pos > 0:
            ax.axhline(pos - 0.5, color="k", lw=0.8)
            ax.axvline(pos - 0.5, color="k", lw=0.8)
        ax.text(-2.6, pos + (k - 1) / 2, sec, ha="right", va="center", fontsize=9, color=SCOL[sec], fontweight="bold")
        pos += k
    fig.colorbar(im, ax=ax, shrink=0.8, label="correlation")
    ax.set_title("Correlation of daily returns, stocks grouped by sector (test period)")
    fig.subplots_adjust(left=0.2, right=0.92)
    fig.savefig(FIG / "correlation_heatmap.png", dpi=140)
    plt.close(fig)
    print("  saved figures/correlation_heatmap.png")

    # ---------------- 3. weights analysis ----------------
    names = {"PSO+Ensemble": "PSO", "SLSQP+Ensemble": "SLSQP", "MinVar": "MinVar", "1/N": "1/N"}
    avg_stock, freq, avg_sec = {}, {}, {}
    for s, label in names.items():
        w = W[W.strategy == s].set_index("date")[ORDER]
        avg_stock[label] = w.mean()
        freq[label] = (w > 0.01).mean() * 100
        avg_sec[label] = w.T.groupby(sec_arr).sum().T.mean().reindex(SECTORS)
    avg_stock, freq, avg_sec = pd.DataFrame(avg_stock), pd.DataFrame(freq), pd.DataFrame(avg_sec)
    avg_stock.to_csv(OUT / "weights_avg_by_stock.csv")
    freq.to_csv(OUT / "weights_freq_above_1pct.csv")
    avg_sec.to_csv(OUT / "weights_avg_by_sector.csv")
    print("\n3) Weights analysis over the 75 rebalances")
    print("\nAverage weight by stock (%)")
    print((avg_stock * 100).to_string())
    print("\nShare of rebalances with weight above 1% (%)")
    print(freq.to_string())
    print("\nAverage weight by sector (%)")
    print((avg_sec * 100).to_string())
    for label in avg_stock.columns:
        f = freq[label]
        print(f"\n{label}: stocks above 1% at every rebalance: {int((f >= 99.99).sum())} of 25; "
              f"most frequent: " + ", ".join(f"{t} ({v:.0f}%)" for t, v in f.sort_values(ascending=False).head(5).items())
              + "; least frequent: " + ", ".join(f"{t} ({v:.0f}%)" for t, v in f.sort_values().head(5).items()))
    fig, ax = plt.subplots(2, 1, figsize=(13, 9))
    x = np.arange(len(ORDER))
    for k, label in enumerate(avg_stock.columns):
        ax[0].bar(x + (k - 1.5) * 0.2, avg_stock[label] * 100, 0.2, label=label)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(ORDER, rotation=90, fontsize=8)
    ax[0].set_ylabel("average weight (%)")
    ax[0].set_title("Average weight by stock (stocks grouped by sector)")
    ax[0].legend(ncol=4)
    xs = np.arange(len(SECTORS))
    for k, label in enumerate(avg_sec.columns):
        ax[1].bar(xs + (k - 1.5) * 0.2, avg_sec[label] * 100, 0.2, label=label)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(SECTORS, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("average weight (%)")
    ax[1].set_title("Average weight by sector")
    save(fig, "weights_average.png")

    # ---------------- 4. weights over time (stacked area, by sector) ----------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for a, s, title in zip(ax, ["PSO+Ensemble", "1/N"], ["PSO + ensemble", "1/N"]):
        w = W[W.strategy == s].set_index("date")[ORDER]
        sec_w = w.T.groupby(sec_arr).sum().T[SECTORS]
        a.stackplot(sec_w.index, sec_w.T.values, labels=SECTORS, colors=[SCOL[k] for k in SECTORS])
        a.set_title(f"Weights over time by sector: {title}")
        a.set_ylim(0, 1)
    ax[0].set_ylabel("share of portfolio")
    for a in ax:
        a.tick_params(axis="x", rotation=30)
    ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, "weights_over_time.png")

    # ---------------- 5. turnover per rebalance ----------------
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for s in ["1/N", "MinVar", "ClassicalMV", "PSO+Ensemble", "SLSQP+Ensemble"]:
        ax.plot(turn.index[1:], turn[s].iloc[1:], label=s, color=STRAT_COL[s], lw=1.4)
    ax.set_ylabel("turnover (sum of |weight changes|)")
    ax.set_title("Turnover per rebalance (first purchase excluded)")
    ax.legend(ncol=5, fontsize=8)
    save(fig, "turnover_per_rebalance.png")

    # ---------------- 6. PSO vs SLSQP objective gap ----------------
    g = gap["obj_slsqp_bps"] - gap["obj_pso_bps"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(g.index, g.values, width=4, color="#d62728")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("objective gap (bps per 5-day period)")
    ax.set_title(f"Exact solver (SLSQP) minus PSO on the same problem: mean {g.mean():.3f}, max {g.max():.3f} bps; "
                 f"PSO better in {(g < -1e-9).sum()} of {len(g)} cases", fontsize=10)
    save(fig, "pso_vs_slsqp_gap.png")

    # ---------------- 7. bootstrap forest plot ----------------
    fig, ax = plt.subplots(figsize=(9, 5))
    benches = list(dict.fromkeys(boot.vs))
    for k, L in enumerate(sorted(boot.block_days.unique())):
        b = boot[boot.block_days == L].set_index("vs").loc[benches]
        ypos = np.arange(len(benches)) + (k - 0.5) * 0.3
        ax.errorbar(b.sharpe_diff, ypos, xerr=[b.sharpe_diff - b.CI95_low, b.CI95_high - b.sharpe_diff],
                    fmt="o", capsize=3, label=f"{L}-day blocks")
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(len(benches)))
    ax.set_yticklabels(benches)
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe difference: PSO + ensemble minus benchmark (95% bootstrap interval)")
    ax.set_title("Bootstrap confidence intervals (intervals crossing 0 are not significant)")
    ax.legend()
    save(fig, "bootstrap_forest.png")

    # ---------------- 8. regime Sharpe bars ----------------
    fig, ax = plt.subplots(figsize=(12, 5))
    keys = [("vol", "high_vol"), ("vol", "low_vol"), ("trend", "up"), ("trend", "down")]
    strat_list = ["1/N", "MinVar", "ClassicalMV", "PSO+Ensemble", "SLSQP+Ensemble", "SPY"]
    labels = []
    for k, s in enumerate(strat_list):
        vals = []
        for sp, rg in keys:
            row = reg[(reg.split == sp) & (reg.regime == rg) & (reg.strategy == s)].iloc[0]
            vals.append(row.sharpe)
        ax.bar(np.arange(4) + (k - 2.5) * 0.13, vals, 0.13, label=s, color=STRAT_COL[s])
    for sp, rg in keys:
        d = int(reg[(reg.split == sp) & (reg.regime == rg)].days.iloc[0])
        labels.append(f"{rg}\n({d} days)")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Sharpe ratio (net)")
    ax.set_title("Regime-wise Sharpe ratio (regimes with few days are noisy)")
    ax.legend(ncol=6, fontsize=8)
    save(fig, "regime_sharpe.png")

    # ---------------- 9. PSO convergence, several seeds ----------------
    print("\n4) PSO convergence on three rebalances, three random seeds")
    dates_r, R_all, reb = prepare()
    prev_all = holdings_before(W, "PSO+Ensemble", dates, real, stocks)
    gg = (gap["obj_slsqp_bps"] - gap["obj_pso_bps"])
    want = [gap.index[0], gg.idxmax(), gg.sort_values().index[len(gg) // 2]]
    want = list(dict.fromkeys(want))
    by_date = {dates[i]: (i, S, mu, sd) for i, S, mu, sd in reb}
    picks = [by_date[d] for d in want if d in by_date]
    print("  dates shown: first rebalance, the hardest one (largest gap) and a median one")
    seeds = [42, 7, 123]
    fig, ax = plt.subplots(1, len(picks), figsize=(5 * len(picks), 4.5), squeeze=False)
    for a, (i, S, mu, sd) in zip(ax.ravel(), picks):
        wp = prev_all[i]
        ref = 1e4 * objective(slsqp_mv(mu, S, wp), mu, S, wp)
        finals = []
        for sd_ in seeds:
            hist = []
            w = pso_mv(mu, S, wp, seed=sd_, history=hist)
            h = 1e4 * np.array(hist)
            finals.append(h[-1])
            a.plot(np.arange(1, len(h) + 1), h, label=f"seed {sd_}")
        a.axhline(ref, color="k", ls="--", lw=1, label="exact solver (SLSQP)")
        short = ref - min(finals)
        a.set_ylim(ref - max(3 * short, 0.05), ref + max(0.5 * short, 0.02))
        a.set_title(f"Rebalance {dates[i].date()}")
        a.set_xlabel("iteration")
        a.set_ylabel("best objective (bps)")
        a.legend(fontsize=8)
        print(f"  {dates[i].date()}: SLSQP {ref:.4f} bps | PSO final by seed " +
              ", ".join(f"{s_}: {f:.4f}" for s_, f in zip(seeds, finals)) +
              f" | spread across seeds {max(finals) - min(finals):.4f} bps")
    fig.suptitle("PSO convergence: best objective found so far, three seeds vs the exact solution")
    save(fig, "pso_convergence.png")

    # ---------------- 10. sensitivity heatmap (lambda x cost) ----------------
    lams = [2, 5, 20] if args.quick else [2, 5, 10, 20]
    costs = [0, 10, 20] if args.quick else [0, 5, 10, 20]
    grid = np.zeros((len(lams), len(costs)))
    print("\n5) Sharpe difference (SLSQP real forecast minus no forecast) over a lambda x cost grid")
    for a_, lam in enumerate(lams):
        for b_, c_bps in enumerate(costs):
            f_, _ = simulate(R_all, reb, "forecast", lam=lam, cost=c_bps / 1e4)
            n_, _ = simulate(R_all, reb, "none", lam=lam, cost=c_bps / 1e4)
            grid[a_, b_] = sharpe(f_) - sharpe(n_)
        print(f"  lambda {lam} done  elapsed {time.time() - t0:.0f}s", flush=True)
    gdf = pd.DataFrame(grid, index=[f"lambda={l}" for l in lams], columns=[f"{c} bps" for c in costs])
    gdf.to_csv(OUT / "control_sensitivity_grid.csv")
    print(gdf.to_string())
    fig, ax = plt.subplots(figsize=(7, 5))
    m = np.abs(grid).max()
    im = ax.imshow(grid, cmap="RdBu", vmin=-m, vmax=m)
    ax.set_xticks(range(len(costs)))
    ax.set_xticklabels([f"{c}" for c in costs])
    ax.set_yticks(range(len(lams)))
    ax.set_yticklabels([f"{l}" for l in lams])
    for a_ in range(len(lams)):
        for b_ in range(len(costs)):
            ax.text(b_, a_, f"{grid[a_, b_]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_xlabel("transaction cost (bps)")
    ax.set_ylabel("risk aversion lambda")
    ax.set_title("Sharpe gain from the forecast (real minus no forecast)\nblue = forecast helps, red = hurts")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "forecast_sensitivity_heatmap.png")

    print(f"\ndone in {time.time() - t0:.0f}s. Figures in reports/portfolio/figures, tables as CSV in reports/portfolio")