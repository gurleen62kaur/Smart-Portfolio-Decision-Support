import pandas as pd, numpy as np, joblib

base = "data/processed/long"
tr = pd.read_csv(f"{base}/train_scaled.csv", index_col=0, parse_dates=True)
va = pd.read_csv(f"{base}/val_scaled.csv", index_col=0, parse_dates=True)
te = pd.read_csv(f"{base}/test_scaled.csv", index_col=0, parse_dates=True)
feats = [c for c in tr.columns if c not in ("ticker", "target")]

print("--- 1. Duplicates (date, ticker)")
for n, d in [("train", tr), ("val", va), ("test", te)]:
    print(n, int(d.reset_index().duplicated(subset=[d.index.name or "index", "ticker"]).sum()))

print("--- 2. Split overlap")
print("train<val:", tr.index.max() < va.index.min(), "| val<test:", va.index.max() < te.index.min())

print("--- 3. Rows per ticker (train)")
print(tr.groupby("ticker").size().agg(["min", "max"]).to_dict())

print("--- 4. Target range")
for n, d in [("train", tr), ("val", va), ("test", te)]:
    print(n, round(d["target"].min(), 4), round(d["target"].max(), 4))

print("--- 5. Leakage check: |corr(feature, target)| on train")
print(tr[feats].corrwith(tr["target"]).abs().sort_values(ascending=False).head(3).round(4))

print("--- 6. Scaler")
sc = joblib.load(f"{base}/scaler.joblib")
print(type(sc).__name__, "| n_features:", sc.n_features_in_)
for f, m, s in zip(feats, sc.mean_, sc.scale_):
    if "MACD" in f or f == "Momentum_1":
        print(f, "mean:", round(m, 5), "std:", round(s, 5))