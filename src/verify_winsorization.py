
from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent.parent / "data" / "processed"

for name in ["train", "validation", "test"]:
    original = pd.read_csv(
        folder / f"{name}.csv",
        header=[0, 1], index_col=0, parse_dates=True
    )
    clipped = pd.read_csv(
        folder / f"{name}_winsorized.csv",
        header=[0, 1], index_col=0, parse_dates=True
    )

    print(f"\n{name.upper()}")
    print("Original shape:", original.shape)
    print("Winsorized shape:", clipped.shape)
    print("Dates unchanged:", original.index.equals(clipped.index))
    print("Columns unchanged:", original.columns.equals(clipped.columns))
    print("Missing values:", clipped.isna().sum().sum())
