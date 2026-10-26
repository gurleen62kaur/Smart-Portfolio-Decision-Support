import pandas as pd, joblib, os

base = "data/processed/long"
print(os.listdir(base))          # long/long nahi hona chahiye

tr = pd.read_csv(f"{base}/train_scaled.csv", index_col=0, parse_dates=True)
va = pd.read_csv(f"{base}/val_scaled.csv", index_col=0, parse_dates=True)
te = pd.read_csv(f"{base}/test_scaled.csv", index_col=0, parse_dates=True)

for n, d in [("train", tr), ("val", va), ("test", te)]:
    print(n, d.shape, d.index.min().date(), d.index.max().date(),
          "tickers:", d["ticker"].nunique(), "NaN:", int(d.isna().sum().sum()))

feats = [c for c in tr.columns if c not in ("ticker", "target")]
print("train mean max:", round(float(tr[feats].mean().abs().max()), 4),
      "| std range:", round(float(tr[feats].std().min()), 3), round(float(tr[feats].std().max()), 3))
print("scaler:", type(joblib.load(f"{base}/scaler.joblib")).__name__)