"""Validate new split alignment, chronology, and numeric completeness."""
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "long"

def check_alignment() -> dict[str, dict[str, object]]:
    frames = {name: pd.read_csv(DATA_DIR / f"{name}_scaled_new.csv", index_col=0, parse_dates=True) for name in ("train", "val", "test")}
    features = [c for c in frames["train"].columns if c not in ("ticker", "target")]
    summary = {}
    seen_dates: set[pd.Timestamp] = set()
    ticker_reference = set(frames["train"].ticker.unique())
    for name, frame in frames.items():
        if [c for c in frame.columns if c not in ("ticker", "target")] != features:
            raise AssertionError(f"Feature schema mismatch in {name}")
        tickers = set(frame.ticker.unique())
        if tickers != ticker_reference:
            raise AssertionError(f"Ticker mismatch in {name}: {len(tickers)} vs {len(ticker_reference)}")
        date_sets = [set(frame.loc[frame.ticker == ticker].index) for ticker in sorted(tickers)]
        if not date_sets or any(ds != date_sets[0] for ds in date_sets[1:]):
            raise AssertionError(f"Ticker calendars are not aligned in {name}")
        dates = sorted(date_sets[0])
        if any(date in seen_dates for date in dates):
            raise AssertionError(f"Date overlap detected in {name}")
        seen_dates.update(dates)
        values = frame[features + ["target"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise AssertionError(f"Non-finite values in {name}")
        summary[name] = {"rows": len(frame), "dates": len(dates), "tickers": len(tickers), "start": dates[0], "end": dates[-1]}
        print(f"{name}: rows={len(frame):,}, dates={len(dates):,}, tickers={len(tickers)}, {dates[0].date()}..{dates[-1].date()}")
    return summary

def main() -> None:
    check_alignment()

if __name__ == "__main__":
    main()
