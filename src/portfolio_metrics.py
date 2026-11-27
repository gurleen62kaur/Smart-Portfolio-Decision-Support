"""Step 6: performance and risk metrics from the backtest output files."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "reports" / "portfolio"
RF = 0.0     # annual risk-free rate used in Sharpe/Sortino (assumption: 0)
ANN = 252


def drawdown_series(r):
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def metrics(r):
    """All metrics for one daily return series."""
    r = r.astype(float).dropna()
    T = len(r)
    cum = (1 + r).prod() - 1
    cagr = (1 + cum) ** (ANN / T) - 1
    vol = r.std() * np.sqrt(ANN)
    ex = r - RF / ANN
    sharpe = ex.mean() / r.std() * np.sqrt(ANN)
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    sortino = ex.mean() / downside * np.sqrt(ANN)
    mdd = drawdown_series(r).min()
    out = {"ann_return": cagr, "ann_vol": vol, "sharpe": sharpe, "sortino": sortino,
           "max_drawdown": mdd, "calmar": cagr / abs(mdd), "cum_return": cum}
    for level in (0.95, 0.99):
        q = np.quantile(r, 1 - level)
        out[f"VaR{int(level * 100)}"] = -q                    # loss, positive number
        out[f"CVaR{int(level * 100)}"] = -r[r <= q].mean()
    return out


def table(ret_df):
    return pd.DataFrame({c: metrics(ret_df[c]) for c in ret_df.columns}).T


if __name__ == "__main__":
    net = pd.read_csv(OUT / "daily_returns_net.csv", index_col=0, parse_dates=True)
    gross = pd.read_csv(OUT / "daily_returns_gross.csv", index_col=0, parse_dates=True)
    turn = pd.read_csv(OUT / "turnover.csv", index_col=0, parse_dates=True)

    m_net, m_gross = table(net), table(gross)
    years = len(net) / ANN
    m_net["avg_turnover_per_rebalance"] = turn.mean().reindex(m_net.index)
    m_net["ann_turnover"] = turn.sum().reindex(m_net.index) / years
    m_net["total_cost_paid"] = (gross - net).sum()
    m_net.to_csv(OUT / "metrics_net.csv")
    m_gross.to_csv(OUT / "metrics_gross.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:8.3f}")
    print(f"Test days: {len(net)}  ({net.index[0].date()} -> {net.index[-1].date()}), "
          f"risk-free = {RF}")
    print("\nNET of transaction costs")
    print(m_net[["ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar"]])
    print("\nTail risk (daily loss, positive number)  [99% uses only about "
          f"{int(0.01 * len(net))} observations]")
    print(m_net[["VaR95", "CVaR95", "VaR99", "CVaR99"]])
    print("\nTrading")
    print(m_net[["avg_turnover_per_rebalance", "ann_turnover", "total_cost_paid"]])
    print("\nSharpe: gross (before costs) vs net")
    print(pd.DataFrame({"gross": m_gross["sharpe"], "net": m_net["sharpe"]}))

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for c in net.columns:
        ax[0].plot((1 + net[c]).cumprod(), label=c)
        ax[1].plot(drawdown_series(net[c]), label=c)
    ax[0].set_title("Cumulative growth of 1 (net of costs)")
    ax[1].set_title("Drawdown")
    ax[0].legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "cumulative_and_drawdown.png", dpi=130)
    print("\nsaved metrics_net.csv, metrics_gross.csv, cumulative_and_drawdown.png")