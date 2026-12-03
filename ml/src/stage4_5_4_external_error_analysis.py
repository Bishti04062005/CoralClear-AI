import numpy as np
import pandas as pd
from pathlib import Path


MODEL_DIR = Path("ml/models")
EXTERNAL_DIR = Path("ml/external_data/total_dataset")

THRESHOLD = 0.35


# ============================================================
# LOAD RESULTS
# ============================================================

probs = np.load(
    MODEL_DIR / "stage4_5_3_external_probabilities.npy"
)

labels = np.load(
    MODEL_DIR / "stage4_5_3_external_labels.npy"
)

predictions = (probs >= THRESHOLD).astype(int)


# ============================================================
# FIND EVALUATED IMAGES
# ============================================================

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

image_paths = sorted(
    [
        p for p in EXTERNAL_DIR.rglob("*")
        if p.suffix.lower() in image_extensions
        and not p.name.startswith("dead_")
    ]
)


if len(image_paths) != len(labels):

    raise RuntimeError(
        f"Image count mismatch: "
        f"{len(image_paths)} paths vs "
        f"{len(labels)} labels"
    )


# ============================================================
# CREATE ERROR TABLE
# ============================================================

rows = []

for path, label, probability, prediction in zip(
    image_paths,
    labels,
    probs,
    predictions
):

    if label == 0 and prediction == 0:
        category = "TN"

    elif label == 0 and prediction == 1:
        category = "FP"

    elif label == 1 and prediction == 0:
        category = "FN"

    else:
        category = "TP"

    rows.append({
        "filename": path.name,
        "path": str(path),
        "true_label": int(label),
        "prediction": int(prediction),
        "bleaching_probability": float(probability),
        "category": category
    })


df = pd.DataFrame(rows)


# ============================================================
# SAVE ALL PREDICTIONS
# ============================================================

output_all = MODEL_DIR / \
    "stage4_5_4_external_error_analysis.csv"

df.to_csv(output_all, index=False)

print(f"Saved: {output_all}")


# ============================================================
# SAVE FP
# ============================================================

fp = df[df["category"] == "FP"].copy()

fp = fp.sort_values(
    "bleaching_probability",
    ascending=False
)

fp_output = MODEL_DIR / \
    "stage4_5_4_external_false_positives.csv"

fp.to_csv(fp_output, index=False)


# ============================================================
# SAVE FN
# ============================================================

fn = df[df["category"] == "FN"].copy()

fn = fn.sort_values(
    "bleaching_probability",
    ascending=True
)

fn_output = MODEL_DIR / \
    "stage4_5_4_external_false_negatives.csv"

fn.to_csv(fn_output, index=False)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 80)
print("EXTERNAL ERROR ANALYSIS")
print("=" * 80)

print(f"\nTrue Negatives : {len(df[df.category == 'TN'])}")
print(f"False Positives: {len(fp)}")
print(f"False Negatives: {len(fn)}")
print(f"True Positives : {len(df[df.category == 'TP'])}")


print("\n" + "=" * 80)
print("TOP 10 FALSE POSITIVES")
print("=" * 80)

print(
    fp[
        [
            "filename",
            "bleaching_probability"
        ]
    ].head(10).to_string(index=False)
)


print("\n" + "=" * 80)
print("TOP 10 FALSE NEGATIVES")
print("=" * 80)

print(
    fn[
        [
            "filename",
            "bleaching_probability"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved:")
print(fp_output)
print(fn_output)