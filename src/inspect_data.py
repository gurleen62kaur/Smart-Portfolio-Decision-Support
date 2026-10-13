
from pathlib import Path

file_path = Path("data/raw/stock_data.csv")

if not file_path.exists():
    print("ERROR: CSV not found at", file_path.resolve())
else:
    print("File found:", file_path.resolve())
    print("File size:", round(file_path.stat().st_size / 1024, 2), "KB")
    
    print("\nFirst 5 lines of the CSV:")
    with file_path.open("r", encoding="utf-8-sig") as file:
        for i, line in enumerate(file):
            if i == 5:
                break
            print(line.rstrip())
