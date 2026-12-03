
from pathlib import Path

ROOT = Path("ml")

keywords = (
    "prob",
    "prediction",
    "label",
    "metric",
    "manifest",
    "confusion",
)

print("\n========== STAGE 4.14.1 FILE AUDIT ==========")

for folder in [ROOT / "models", ROOT / "experiments"]:
    print(f"\n--- {folder} ---")

    if not folder.exists():
        print("Folder not found.")
        continue

    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".npy", ".csv", ".json", ".npz"
        }:
            continue

        if any(word in path.name.lower() for word in keywords):
            print(path)

print("\n========== AUDIT COMPLETE ==========")
