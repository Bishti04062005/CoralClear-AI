
from pathlib import Path
import numpy as np

ROOT = Path("ml")
MODEL_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"

files = {
    "Generic test labels": MODEL_DIR / "test_labels.npy",
    "Generic test predictions": MODEL_DIR / "test_predictions.npy",
    "Generic test probabilities": MODEL_DIR / "test_probabilities.npy",
}

print("\n========== GENERIC ARRAY INSPECTION ==========")

for name, path in files.items():
    print(f"\n{name}")
    print("File:", path)
    print("Exists:", path.exists())

    if not path.exists():
        continue

    arr = np.load(path)

    print("Shape:", arr.shape)
    print("Dtype:", arr.dtype)
    print("Finite:", np.isfinite(arr).all())
    print("Minimum:", float(arr.min()))
    print("Maximum:", float(arr.max()))

    if np.unique(arr).size <= 10:
        print("Unique values:", np.unique(arr, return_counts=True))

# Compare generic labels with Stage 2 labels.
generic_labels_path = MODEL_DIR / "test_labels.npy"
stage2_labels_path = MODEL_DIR / "stage2_test_labels.npy"

print("\n========== LABEL ALIGNMENT ==========")

if generic_labels_path.exists() and stage2_labels_path.exists():
    generic_labels = np.load(generic_labels_path)
    stage2_labels = np.load(stage2_labels_path)

    print("Same shape:", generic_labels.shape == stage2_labels.shape)

    if generic_labels.shape == stage2_labels.shape:
        print("Same label order:", np.array_equal(generic_labels, stage2_labels))
        print(
            "Disagreements:",
            int(np.sum(generic_labels != stage2_labels))
        )

# Search source code for generic file save/load references.
print("\n========== SOURCE CODE REFERENCES ==========")

for path in SRC_DIR.rglob("*.py"):
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue

    matched = [
        filename for filename in files
        if filename in content
    ]

    if matched:
        print(f"\n{path}")
        for filename in matched:
            for line_number, line in enumerate(content.splitlines(), 1):
                if filename in line:
                    print(f"  Line {line_number}: {line.strip()}")

print("\n========== INSPECTION COMPLETE ==========")
