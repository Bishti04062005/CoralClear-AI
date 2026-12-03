import os
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"ml\models\coral_efficientnetb0_stage2.keras"

DATASET_DIR = r"ml\external_data\total_dataset"

IMAGE_SIZE = (224, 224)

THRESHOLD = 0.35

OUTPUT_DIR = r"ml\models"


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("STAGE 4.5.3 — EXTERNAL VALIDATION")
print("=" * 80)

print("\nExternal evaluation protocol:")
print("Healthy  -> 0")
print("Unhealthy/Bleached -> 1")
print("Dead -> EXCLUDED")
print(f"Threshold -> {THRESHOLD}")
print("Model -> Stage 2 EfficientNetB0")
print("Retraining -> NO")


# ============================================================
# CHECK MODEL
# ============================================================

print("\n")
print("=" * 80)
print("LOADING STAGE 2 MODEL")
print("=" * 80)

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# FIND EXTERNAL IMAGES
# ============================================================

print("\n")
print("=" * 80)
print("LOADING EXTERNAL IMAGES")
print("=" * 80)

if not os.path.exists(DATASET_DIR):

    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR}"
    )


image_records = []

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
)


for root, dirs, files in os.walk(DATASET_DIR):

    for filename in files:

        if not filename.lower().endswith(valid_extensions):
            continue

        path = os.path.join(root, filename)

        filename_lower = filename.lower()

        # ----------------------------------------------------
        # LABEL MAPPING
        # ----------------------------------------------------

        if filename_lower.startswith("healthy_"):

            label = 0
            class_name = "Healthy"

        elif filename_lower.startswith("unhealthy_"):

            label = 1
            class_name = "Bleached/Unhealthy"

        elif filename_lower.startswith("dead_"):

            # Dead coral is excluded
            continue

        else:

            print("WARNING: Unknown file skipped:", filename)
            continue


        image_records.append(
            {
                "path": path,
                "filename": filename,
                "label": label,
                "class_name": class_name
            }
        )


print(f"\nBinary evaluation images: {len(image_records)}")


# ============================================================
# CLASS COUNTS
# ============================================================

labels = [record["label"] for record in image_records]

healthy_count = labels.count(0)
bleached_count = labels.count(1)

print("\nHealthy :", healthy_count)
print("Bleached:", bleached_count)


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(path):

    image = Image.open(path).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image = np.asarray(
        image,
        dtype=np.float32
    )

    return image


# ============================================================
# PREDICTION
# ============================================================

print("\n")
print("=" * 80)
print("RUNNING FROZEN STAGE 2 MODEL")
print("=" * 80)

all_images = []
all_labels = []
all_paths = []
all_filenames = []


for index, record in enumerate(image_records):

    if index % 100 == 0:

        print(
            f"Processing {index}/{len(image_records)}"
        )

    image = load_image(record["path"])

    all_images.append(image)

    all_labels.append(record["label"])

    all_paths.append(record["path"])

    all_filenames.append(record["filename"])


X_external = np.array(
    all_images,
    dtype=np.float32
)

y_external = np.array(
    all_labels,
    dtype=np.int32
)


print("\nInput shape:", X_external.shape)
print("Labels shape:", y_external.shape)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_external,
    batch_size=32,
    verbose=1
).reshape(-1)


predictions = (
    probabilities >= THRESHOLD
).astype(int)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_external,
    predictions
)

precision = precision_score(
    y_external,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_external,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_external,
    predictions,
    zero_division=0
)

auc = roc_auc_score(
    y_external,
    probabilities
)

cm = confusion_matrix(
    y_external,
    predictions
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("EXTERNAL VALIDATION RESULTS")
print("=" * 80)

print(f"\nThreshold : {THRESHOLD}")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("CONFUSION MATRIX")

print(
    """
                Predicted
              Healthy Bleached

Actual Healthy
Actual Bleached
"""
)

print(cm)


if cm.shape == (2, 2):

    tn, fp, fn, tp = cm.ravel()

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)

report = classification_report(
    y_external,
    predictions,
    target_names=[
        "Healthy",
        "Bleached/Unhealthy"
    ],
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

results_df = pd.DataFrame(
    {
        "filename": all_filenames,
        "path": all_paths,
        "true_label": y_external,
        "true_class": [
            "Healthy" if y == 0
            else "Bleached/Unhealthy"
            for y in y_external
        ],
        "bleaching_probability": probabilities,
        "predicted_label": predictions,
        "predicted_class": [
            "Healthy" if p == 0
            else "Bleached"
            for p in predictions
        ]
    }
)


csv_path = os.path.join(
    OUTPUT_DIR,
    "stage4_5_3_external_predictions.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {
    "dataset": "kuwaak/coral-health-classification",
    "evaluation_images": int(len(y_external)),
    "healthy_images": int(healthy_count),
    "bleached_images": int(bleached_count),
    "dead_images_excluded": 430,
    "threshold": THRESHOLD,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "roc_auc": float(auc),
    "confusion_matrix": cm.tolist()
}


json_path = os.path.join(
    OUTPUT_DIR,
    "stage4_5_3_external_metrics.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# SAVE RAW ARRAYS
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "stage4_5_3_external_probabilities.npy"
    ),
    probabilities
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "stage4_5_3_external_predictions.npy"
    ),
    predictions
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "stage4_5_3_external_labels.npy"
    ),
    y_external
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(csv_path)

print(json_path)

print("\nExternal validation completed.")
print("The Stage 2 model was NOT retrained.")
print(f"Threshold remained fixed at {THRESHOLD}.")

print("\n")
print("=" * 80)
print("STAGE 4.5.3 COMPLETE")
print("=" * 80)