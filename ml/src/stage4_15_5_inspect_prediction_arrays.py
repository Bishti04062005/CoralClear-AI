
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "ml" / "models"
EXP = ROOT / "ml" / "experiments"

FILES = {
    "Stage 1": [
        MODEL / "test_probabilities.npy",
        MODEL / "test_labels.npy",
    ],
    "Stage 2": [
        MODEL / "stage2_test_probabilities.npy",
        MODEL / "stage2_test_labels.npy",
        MODEL / "stage2_val_probabilities.npy",
        MODEL / "stage2_val_labels.npy",
    ],
    "A1": [
        MODEL / "stage4_6_no_augmentation_test_probabilities.npy",
        MODEL / "stage4_6_no_augmentation_test_labels.npy",
        MODEL / "stage4_6_no_augmentation_val_probabilities.npy",
        MODEL / "stage4_6_no_augmentation_val_labels.npy",
    ],
    "A2": [
        MODEL / "stage4_6_A2_test_probabilities.npy",
        MODEL / "stage4_6_A2_test_labels.npy",
        MODEL / "stage4_6_A2_val_probabilities.npy",
        MODEL / "stage4_6_A2_val_labels.npy",
    ],
}

for name in ["E1_CLAHE", "E2_LAB", "E3_DCP"]:
    folder = EXP / name
    FILES[name] = [
        folder / "test_probabilities.npy",
        folder / "test_labels.npy",
        folder / "val_probabilities.npy",
        folder / "val_labels.npy",
    ]

print("=" * 75)
print("STAGE 4.15.5 — PREDICTION ARRAY INTEGRITY")
print("=" * 75)

loaded = {}

for model_name, paths in FILES.items():
    print(f"\n{model_name}")
    print("-" * 60)

    for path in paths:
        if not path.exists():
            print("MISSING:", path.name)
            continue

        arr = np.load(path, allow_pickle=False)
        loaded[path.name] = arr

        print(
            f"{path.name:48} "
            f"shape={str(arr.shape):12} "
            f"dtype={arr.dtype}"
        )

        if "probabilities" in path.name:
            print(
                "  finite:", bool(np.all(np.isfinite(arr))),
                "| min:", float(np.min(arr)),
                "| max:", float(np.max(arr))
            )

        if "labels" in path.name:
            values, counts = np.unique(arr, return_counts=True)
            print("  class counts:", dict(zip(values.tolist(),
                                               counts.tolist())))

print("\n" + "=" * 75)
print("TEST LABEL ORDER CONSISTENCY")
print("=" * 75)

test_label_names = {
    "Stage 1": "test_labels.npy",
    "Stage 2": "stage2_test_labels.npy",
    "A1": "stage4_6_no_augmentation_test_labels.npy",
    "A2": "stage4_6_A2_test_labels.npy",
    "E1_CLAHE": "test_labels.npy",
    "E2_LAB": "test_labels.npy",
    "E3_DCP": "test_labels.npy",
}

reference = loaded.get("test_labels.npy")

for model_name, filename in test_label_names.items():
    # Resolve experiment-specific duplicate filenames.
    if model_name in ["E1_CLAHE", "E2_LAB", "E3_DCP"]:
        arr = np.load(EXP / model_name / filename)
    else:
        arr = loaded.get(filename)

    if arr is None:
        print(model_name, "— unavailable")
    elif reference is None:
        print(model_name, "— Stage 1 reference unavailable")
    else:
        print(
            model_name,
            "| count:", len(arr),
            "| matches Stage 1 order:", bool(np.array_equal(reference, arr))
        )

print("\nInspection complete.")
