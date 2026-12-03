
import numpy as np
from pathlib import Path

root = Path("ml/models")

files = {
    "Stage 2": root / "stage2_test_labels.npy",
    "A1": root / "stage4_6_no_augmentation_test_labels.npy",
    "A2": root / "stage4_6_A2_test_labels.npy",
}

labels = {}

print("\n========== TRAINING LABEL ALIGNMENT ==========")

for name, path in files.items():
    if not path.exists():
        print(f"\n{name}: FILE NOT FOUND - {path}")
        continue

    arr = np.load(path, allow_pickle=False)
    labels[name] = arr

    print(f"\n{name}")
    print("Shape:", arr.shape)
    print("Distribution:", dict(zip(
        *np.unique(arr, return_counts=True)
    )))

reference = labels.get("Stage 2")

if reference is not None:
    for name in ["A1", "A2"]:
        if name not in labels:
            continue

        current = labels[name]

        print(f"\nStage 2 vs {name}")
        print("Same shape:", reference.shape == current.shape)
        print("Same label order:", np.array_equal(reference, current))
        print("Label disagreements:", np.sum(reference != current))

print("\n========== CHECK COMPLETE ==========")
