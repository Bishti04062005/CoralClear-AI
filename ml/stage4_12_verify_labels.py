
import numpy as np
from pathlib import Path

root = Path("ml/models")

label_file = root / "stage2_test_labels.npy"

print("\n========== GROUND-TRUTH LABEL VERIFICATION ==========")

if not label_file.exists():
    print("Stage 2 label file not found.")
    raise SystemExit

labels = np.load(label_file, allow_pickle=False)

print("File:", label_file)
print("Shape:", labels.shape)
print("Data type:", labels.dtype)
print("Unique values:", np.unique(labels))
print("Minimum:", labels.min())
print("Maximum:", labels.max())
print("Contains NaN:", np.isnan(labels).any())

print("\nClass distribution:")
unique, counts = np.unique(labels, return_counts=True)

for label, count in zip(unique, counts):
    class_name = "Healthy" if label == 0 else "Bleached"
    print(f"{label} ({class_name}): {count}")

print("\n========== PREDICTION LENGTH CHECK ==========")

prediction_files = [
    "stage2_test_predictions.npy",
    "stage4_6_no_augmentation_test_predictions.npy",
    "stage4_6_A2_test_predictions.npy",
    "test_predictions.npy",
]

for filename in prediction_files:
    path = root / filename

    if path.exists():
        predictions = np.load(path, allow_pickle=False)

        print(
            filename,
            "| Shape:", predictions.shape,
            "| Matches label length:",
            len(predictions) == len(labels)
        )

print("\n========== VERIFICATION COMPLETE ==========")
