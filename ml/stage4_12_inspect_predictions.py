
import numpy as np
from pathlib import Path

files = {
    "Stage 2": "ml/models/stage2_test_predictions.npy",
    "A1": "ml/models/stage4_6_no_augmentation_test_predictions.npy",
    "A2": "ml/models/stage4_6_A2_test_predictions.npy",
    "Other": "ml/models/test_predictions.npy",
}

for name, file_path in files.items():
    path = Path(file_path)

    print("\n" + "=" * 55)
    print(f"{name}: {file_path}")

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    arr = np.load(path)

    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)
    print("First 10 values:", arr.flatten()[:10])
    print("Unique values (first 20):", np.unique(arr)[:20])
    print("Minimum:", np.min(arr))
    print("Maximum:", np.max(arr))
    print("Contains NaN:", np.isnan(arr).any())
