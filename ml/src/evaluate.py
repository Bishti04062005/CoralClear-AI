import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from data_pipeline import load_split, create_tf_dataset


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "ml/models/coral_efficientnetb0_stage1.keras"

CLASS_NAMES = [
    "Healthy Hard Coral",
    "Bleached Hard Coral"
]


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

test_paths, test_labels = load_split("test")

test_dataset = create_tf_dataset(
    test_paths,
    test_labels,
    shuffle=False
)

print("\nTest images:", len(test_paths))


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nModel loaded successfully.")


# ============================================================
# GENERATE PROBABILITIES
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TEST PREDICTIONS")
print("=" * 60)

probabilities = model.predict(
    test_dataset,
    verbose=1
)

# Convert shape from (N, 1) → (N,)
probabilities = probabilities.ravel()

# Initial decision threshold
THRESHOLD = 0.50

predictions = (
    probabilities >= THRESHOLD
).astype(int)

true_labels = np.array(test_labels)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    true_labels,
    predictions
)

precision = precision_score(
    true_labels,
    predictions
)

recall = recall_score(
    true_labels,
    predictions
)

f1 = f1_score(
    true_labels,
    predictions
)

auc = roc_auc_score(
    true_labels,
    probabilities
)


# ============================================================
# PRINT METRICS
# ============================================================

print("\n" + "=" * 60)
print("TEST SET RESULTS")
print("=" * 60)

print(
    f"\nAccuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1-score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_labels,
    predictions
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print("\n                Predicted")
print("                Healthy  Bleached")

print(
    f"Actual Healthy  {cm[0,0]:7d}  {cm[0,1]:8d}"
)

print(
    f"Actual Bleached {cm[1,0]:7d}  {cm[1,1]:8d}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        true_labels,
        predictions,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.save(
    "ml/models/test_probabilities.npy",
    probabilities
)

np.save(
    "ml/models/test_predictions.npy",
    predictions
)

np.save(
    "ml/models/test_labels.npy",
    true_labels
)

print("\nPrediction files saved.")

print("\nEvaluation complete!")