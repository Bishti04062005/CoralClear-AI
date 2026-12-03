from pathlib import Path
import pandas as pd

folder = Path("ml/experiments/Stage4_11_Statistical_Strengthening")

files = [
    "paired_permutation_tests.csv",
    "paired_bootstrap_difference_confidence_intervals.csv",
    "mcnemar_exact_tests.csv",
]

for filename in files:
    path = folder / filename

    print("\n" + "=" * 65)
    print(filename)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("Columns:", df.columns.tolist())
    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
