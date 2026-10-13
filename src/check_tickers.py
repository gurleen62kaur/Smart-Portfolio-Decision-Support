
import yfinance as yf
import pandas as pd

print("Checking XOM data separately...\n")

xom = yf.download(
    "XOM",
    start="2015-01-01",
    end="2024-12-31",
    auto_adjust=True,
    progress=False
)

print("XOM dataset shape:", xom.shape)
print("\nFirst five rows:")
print(xom.head())

print("\nLast date:", xom.index.max() if not xom.empty else "No data")
print("\nColumns:")
print(xom.columns.tolist())

print("\nChecking LIN data separately...\n")

lin = yf.download(
    "LIN",
    start="2015-01-01",
    end="2024-12-31",
    auto_adjust=True,
    progress=False
)

print("LIN dataset shape:", lin.shape)
print("First date:", lin.index.min() if not lin.empty else "No data")
print("Last date:", lin.index.max() if not lin.empty else "No data")
