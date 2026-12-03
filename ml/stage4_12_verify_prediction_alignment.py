
import numpy as np
from pathlib import Path

root = Path("ml/models")

files = {
    "Stage 2": root / "stage2_test_predictions.npy",
    "A1": root / "stage4_6_no_augmentation_test_predictions.npy",
    "A2": root / "stage4_6_A2_test_predictions.npy",
    "Other": root / "test_predictions.npy",
}

predictions = {}

print("\n========== EXACT ARRAY COMPARISON ==========")

for name, path in files.items():
    if path.exists():
        predictions[name] = np.load(path)

names = list(predictions.keys())

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]

        same = np.array_equal(predictions[a], predictions[b])
        disagreements = np.sum(predictions[a] != predictions[b])

        print(f"\n{a} vs {b}")
        print("Exactly identical:", same)
        print("Different predictions:", disagreements)

print("\n========== POSSIBLE LABEL FILES ==========")

for path in root.glob("*.npy"):
    arr = np.load(path, mmap_mode="r")

    if arr.ndim == 1 and len(arr) == 1565:
        unique = np.unique(arr)

        if set(unique.tolist()).issubset({0, 1}):
            print(f"Possible binary labels/predictions: {path}")
            print("Unique values:", unique)

print("\n========== MANIFEST FILES ==========")

for path in Path("ml").rglob("*manifest*.csv"):
    print(path)

print("\n========== COMPARISON COMPLETE ==========")
