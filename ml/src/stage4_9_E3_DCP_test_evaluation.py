
import os
import json

import numpy as np
import pandas as pd
import tensorflow as tf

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
# CORALCLEAR AI - E3 DCP TEST EVALUATION
# Fixed threshold selected using validation data: 0.39
# ============================================================

PROJECT_ROOT = os.getcwd()

EXPERIMENT_DIR = os.path.join(
    PROJECT_ROOT,
    "ml",
    "experiments",
    "E3_DCP"
)

MANIFEST_PATH = os.path.join(
    EXPERIMENT_DIR,
    "manifest.csv"
)

IMAGE_DIR = os.path.join(
    EXPERIMENT_DIR,
    "images",
    "test"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "ml",
    "models",
    "coral_efficientnetb0_E3_DCP.keras"
)

OUTPUT_DIR = EXPERIMENT_DIR

THRESHOLD = 0.39
BATCH_SIZE = 32

CLASS_NAMES = ["healthy", "bleached"]


# ============================================================
# 1. VERIFY FILES AND THRESHOLD
# ============================================================

print("=" * 60)
print("CORALCLEAR AI - E3 DCP TEST EVALUATION")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"E3 model not found: {MODEL_PATH}"
    )

if not os.path.exists(MANIFEST_PATH):
    raise FileNotFoundError(
        f"E3 manifest not found: {MANIFEST_PATH}"
    )

threshold_path = os.path.join(
    EXPERIMENT_DIR,
    "best_validation_threshold.json"
)

if not os.path.exists(threshold_path):
    raise FileNotFoundError(
        "Validation threshold metadata not found."
    )

with open(
    threshold_path,
    "r",
    encoding="utf-8"
) as file:

    threshold_metadata = json.load(file)

saved_threshold = float(
    threshold_metadata["selected_threshold"]
)

if not np.isclose(saved_threshold, THRESHOLD):
    raise ValueError(
        f"Script threshold {THRESHOLD} does not match "
        f"saved validation threshold {saved_threshold}."
    )

print("\nModel and manifest verified.")
print(f"Fixed validation threshold: {THRESHOLD:.2f}")


# ============================================================
# 2. LOAD TEST MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST_PATH)

required_columns = {
    "split",
    "label",
    "output_path"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "E3 manifest is missing required columns."
    )

test_df = df[
    df["split"] == "test"
].copy()

if len(test_df) != 1565:
    raise ValueError(
        f"Expected 1565 test records, found {len(test_df)}"
    )

test_paths = test_df[
    "output_path"
].tolist()

y_test = test_df[
    "label"
].astype(int).to_numpy()

if np.sum(y_test == 0) != 974:
    raise ValueError("Expected 974 healthy test images.")

if np.sum(y_test == 1) != 591:
    raise ValueError("Expected 591 bleached test images.")

for path in test_paths:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Test image not found: {path}"
        )

print("\nTest dataset verified.")
print("Total images:", len(test_paths))
print("Healthy:", int(np.sum(y_test == 0)))
print("Bleached:", int(np.sum(y_test == 1)))


# ============================================================
# 3. LOAD TEST IMAGES
# ============================================================

def load_image(image_path):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(
        image,
        channels=3
    )

    image = tf.ensure_shape(
        image,
        [224, 224, 3]
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image


test_dataset = tf.data.Dataset.from_tensor_slices(
    test_paths
)

test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(
    BATCH_SIZE
)

test_dataset = test_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# 4. LOAD TRAINED E3 MODEL
# ============================================================

print("\nLoading E3 DCP model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("E3 model loaded successfully.")


# ============================================================
# 5. GENERATE TEST PROBABILITIES
# ============================================================

print("\nGenerating test probabilities...")

test_probabilities = model.predict(
    test_dataset,
    verbose=1
).reshape(-1)

if len(test_probabilities) != len(y_test):
    raise ValueError(
        "Prediction count does not match test labels."
    )

if not np.all(np.isfinite(test_probabilities)):
    raise ValueError(
        "Non-finite prediction probabilities detected."
    )

if np.any(test_probabilities < 0) or np.any(test_probabilities > 1):
    raise ValueError(
        "Predicted probabilities are outside [0, 1]."
    )


# ============================================================
# 6. APPLY FIXED VALIDATION THRESHOLD
# ============================================================

test_predictions = (
    test_probabilities >= THRESHOLD
).astype(np.int32)


# ============================================================
# 7. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)

roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)


# ============================================================
# 8. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("E3 DCP - FINAL TEST RESULTS")
print("=" * 60)

print(f"Threshold:   {THRESHOLD:.2f}")
print(f"Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision:   {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:      {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-score:    {f1:.4f} ({f1*100:.2f}%)")
print(f"Specificity: {specificity:.4f} ({specificity*100:.2f}%)")
print(f"ROC-AUC:     {roc_auc:.4f} ({roc_auc*100:.2f}%)")

print("\nConfusion Matrix:")
print("                 Predicted")
print("              Healthy  Bleached")
print(f"Actual Healthy   {tn:4d}     {fp:4d}")
print(f"Actual Bleached {fn:4d}     {tp:4d}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Healthy", "Bleached"],
        zero_division=0
    )
)


# ============================================================
# 9. SAVE TEST METRICS
# ============================================================

metrics = {
    "experiment": "E3_DCP",
    "threshold": float(THRESHOLD),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "specificity": float(specificity),
    "roc_auc": float(roc_auc),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "test_images": int(len(y_test))
}

metrics_path = os.path.join(
    OUTPUT_DIR,
    "test_metrics.json"
)

with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# 10. SAVE PREDICTIONS
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "test_probabilities.npy"
    ),
    test_probabilities
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.npy"
    ),
    test_predictions
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "test_labels.npy"
    ),
    y_test
)


# ============================================================
# 11. SAVE DETAILED PREDICTIONS CSV
# ============================================================

prediction_df = pd.DataFrame({
    "image_path": test_paths,
    "actual_label": y_test,
    "predicted_label": test_predictions,
    "bleaching_probability": test_probabilities,
    "threshold": THRESHOLD
})

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
    ),
    index=False
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("E3 DCP TEST EVALUATION COMPLETED")
print("=" * 60)

print("\nSaved artifacts:")
print("1. test_metrics.json")
print("2. test_probabilities.npy")
print("3. test_predictions.npy")
print("4. test_labels.npy")
print("5. test_predictions.csv")

print("\nThreshold remained fixed at 0.39.")
print("Threshold was selected using validation data only.")
print("No test-based threshold tuning was performed.")
