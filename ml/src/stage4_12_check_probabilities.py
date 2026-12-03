from pathlib import Path
import numpy as np

root = Path("ml/models")

files = {
    "Stage 2": root / "stage2_test_probabilities.npy",
    "A1": root / "stage4_6_no_augmentation_test_probabilities.npy",
    "A2": root / "stage4_6_A2_test_probabilities.npy",
}

print("\n========== PROBABILITY ARRAY AUDIT ==========")

for name, path in files.items():
    print(f"\n{name}")
    print("Path:", path)
    print("Exists:", path.exists())

    if path.exists():
        arr = np.load(path)
        print("Shape:", arr.shape)
        print("Data type:", arr.dtype)
        print("Finite values:", np.isfinite(arr).all())
        print("Minimum:", float(arr.min()))
        print("Maximum:", float(arr.max()))

print("\n========== AUDIT COMPLETE ==========")
