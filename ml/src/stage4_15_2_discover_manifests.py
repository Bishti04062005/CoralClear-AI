
from pathlib import Path
import pandas as pd

ROOT = Path(".")
SEARCH_DIRS = [
    ROOT / "ml",
    ROOT / "data",
]

print("=" * 75)
print("STAGE 4.15.2 - DATASET MANIFEST DISCOVERY")
print("=" * 75)

found = []

for base in SEARCH_DIRS:
    if not base.exists():
        continue

    for path in base.rglob("*.csv"):
        name = path.name.lower()

        if "manifest" in name:
            try:
                df = pd.read_csv(path)

                found.append({
                    "path": path,
                    "data": df
                })

                print("\nMANIFEST:", path)
                print("Rows:", len(df))
                print("Columns:", df.columns.tolist())

                print("\nFirst five rows:")
                print(df.head().to_string(index=False))

            except Exception as exc:
                print("\nCould not read:", path)
                print("Reason:", exc)

print("\n" + "=" * 75)
print("DISCOVERY SUMMARY")
print("=" * 75)

print("Manifests discovered:", len(found))

for item in found:
    print(item["path"])

if not found:
    print("No manifest CSV files were discovered.")

print("\nDiscovery complete.")
