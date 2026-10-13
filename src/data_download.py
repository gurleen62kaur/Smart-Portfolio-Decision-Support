
import yfinance as yf

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "WMT", "JPM", "XOM",
    "UNH", "V", "JNJ", "PFE", "NVDA", "META", "KO", "PG",
    "HD", "BAC", "CVX", "MRK", "CAT", "HON", "NEE", "LIN",
    "AMT", "VZ", "SPY"
]

data = yf.download(
    tickers,
    start="2015-01-01",
    end="2024-12-31",
    auto_adjust=True,
    group_by="column",
    progress=True
)

print("\nDataset shape:", data.shape)
print("\nAvailable tickers:")
print(sorted(set(data.columns.get_level_values(1))))

data.to_csv("data/raw/stock_data.csv")

print("\nDataset saved to data/raw/stock_data.csv")

