
import pandas as pd
from pathlib import Path

# Load the raw dataset
file_path = Path("data/raw/stock_data.csv")

data = pd.read_csv(
    file_path,
    header=[0, 1],
    index_col=0,
    skiprows=[2],
    parse_dates=True
)

# Ensure dates are in chronological order
data = data.sort_index()

# Split according to the project specification
train = data.loc["2015-01-01":"2020-12-31"]
validation = data.loc["2021-01-01":"2021-12-31"]
test = data.loc["2022-01-01":"2024-12-31"]

# Display split details
print("TRAIN")
print("Rows:", len(train))
print("Dates:", train.index.min(), "to", train.index.max())

print("\nVALIDATION")
print("Rows:", len(validation))
print("Dates:", validation.index.min(), "to", validation.index.max())

print("\nTEST")
print("Rows:", len(test))
print("Dates:", test.index.min(), "to", test.index.max())

# Verify that all rows have been assigned
print("\nTotal rows:", len(data))
print("Rows across splits:", len(train) + len(validation) + len(test))

# Save each split
Path("data/processed").mkdir(parents=True, exist_ok=True)

train.to_csv("data/processed/train.csv")
validation.to_csv("data/processed/validation.csv")
test.to_csv("data/processed/test.csv")

print("\nSaved all three datasets in data/processed/")
