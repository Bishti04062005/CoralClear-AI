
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
# CORALCLEAR AI - E2 LAB TEST EVALUATION
# Fixed threshold selected using validation data: 0.45
# ============================================================

PROJECT_ROOT = os.getcwd()

EXPERIMENT_DIR = os.path.join(
    PROJECT_ROOT, "ml", "experiments", "E2_LAB"
)

IMAGE_DIR = os.path.join(
    EXPERIMENT_DIR, "images", "test"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT, "ml", "models",
    "coral_efficientnetb0_E2_LAB.keras"
)

OUTPUT_DIR = EXPERIMENT_DIR

THRESHOLD = 0.45
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = ["healthy", "bleached"]

# ============================================================
# 1. CHECK FILES
# ============================================================

print("=" * 60)
print("CORALCLEAR AI - E2 TEST EVALUATION")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

for class_name in CLASS_NAMES:
    class_dir = os.path.join(IMAGE_DIR, class_name)

    if not os.path.isdir(class_dir):
        raise FileNotFoundError(
            f"Test folder not found: {class_dir}"
        )

print("\nModel and test folders verified.")
print(f"Evaluation threshold: {THRESHOLD}")

# ============================================================
# 2. LOAD TEST IMAGES
# ============================================================

images = []
labels = []
image_paths = []

for label, class_name in enumerate(CLASS_NAMES):

    class_dir = os.path.join(IMAGE_DIR, class_name)

    filenames = sorted(os.listdir(class_dir))

    for filename in filenames:

        image_path = os.path.join(class_dir, filename)

        if not os.path.isfile(image_path):
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image, dtype=np.float32
            )

            images.append(image_array)
            labels.append(label)
            image_paths.append(image_path)

        except Exception as error:
            print(f"Skipping {image_path}: {error}")

X_test = np.asarray(images, dtype=np.float32)
y_test = np.asarray(labels, dtype=np.int32)

print("\nTest dataset loaded.")
print(f"Total images: {len(X_test)}")
print(f"Healthy images: {np.sum(y_test == 0)}")
print(f"Bleached images: {np.sum(y_test == 1)}")

if len(X_test) != 1565:
    raise ValueError(
        f"Expected 1565 test images, found {len(X_test)}"
    )

# ============================================================
# 3. LOAD TRAINED E2 MODEL
# ============================================================

print("\nLoading E2 LAB model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("E2 model loaded successfully.")

# ============================================================
# 4. GENERATE TEST PROBABILITIES
# ============================================================

print("\nGenerating test probabilities...")

test_probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
).reshape(-1)

# Apply fixed validation-selected threshold
test_predictions = (
    test_probabilities >= THRESHOLD
).astype(np.int32)

# ============================================================
# 5. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test, test_predictions
)

precision = precision_score(
    y_test, test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test, test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test, test_predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions,
    labels=[0, 1]
).ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

roc_auc = roc_auc_score(
    y_test, test_probabilities
)

# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("E2 LAB - FINAL TEST RESULTS")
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
# 7. SAVE RESULTS
# ============================================================

metrics = {
    "experiment": "E2_LAB",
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
    OUTPUT_DIR, "test_metrics.json"
)

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

np.save(
    os.path.join(OUTPUT_DIR, "test_probabilities.npy"),
    test_probabilities
)

np.save(
    os.path.join(OUTPUT_DIR, "test_predictions.npy"),
    test_predictions
)

np.save(
    os.path.join(OUTPUT_DIR, "test_labels.npy"),
    y_test
)

# Save detailed predictions
prediction_df = pd.DataFrame({
    "image_path": image_paths,
    "actual_label": y_test,
    "predicted_label": test_predictions,
    "bleaching_probability": test_probabilities,
    "threshold": THRESHOLD
})

prediction_df.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

print("\n" + "=" * 60)
print("E2 TEST EVALUATION COMPLETED")
print("=" * 60)

print("\nSaved artifacts:")
print("1. test_metrics.json")
print("2. test_probabilities.npy")
print("3. test_predictions.npy")
print("4. test_labels.npy")
print("5. test_predictions.csv")

print("\nThreshold remained fixed at 0.45.")
print("Test data was evaluated without threshold tuning.")
