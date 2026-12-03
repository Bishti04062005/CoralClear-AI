
from pathlib import Path
import pandas as pd

root = Path("ml")

print("\n========== MANIFEST INVENTORY ==========")

for path in root.rglob("*.csv"):
    if any(word in path.name.lower() for word in ["manifest", "split", "test"]):
        print("\n" + "=" * 65)
        print("FILE:", path)

        try:
            df = pd.read_csv(path)

            print("Columns:", df.columns.tolist())
            print("Rows:", len(df))

            if "split" in df.columns:
                print("Split distribution:")
                print(df["split"].value_counts(dropna=False).to_string())

                test_df = df[
                    df["split"].astype(str).str.lower() == "test"
                ]

                print("\nTest rows:", len(test_df))
                print("First 5 test records:")
                print(test_df.head().to_string(index=False))

            else:
                print("First 5 records:")
                print(df.head().to_string(index=False))

        except Exception as error:
            print("Could not read:", error)

print("\n========== INVENTORY COMPLETE ==========")
