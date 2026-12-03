import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

from data_pipeline import load_split, create_tf_dataset


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "ml/models/coral_efficientnetb0_stage1.keras"

# Thresholds we want to investigate
THRESHOLDS = np.arange(
    0.20,
    0.81,
    0.05
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("=" * 60)
print("LOADING VALIDATION DATA")
print("=" * 60)

val_paths, val_labels = load_split("validation")

val_dataset = create_tf_dataset(
    val_paths,
    val_labels,
    shuffle=False
)

true_labels = np.array(val_labels)

print("\nValidation images:", len(true_labels))


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nModel loaded successfully.")


# ============================================================
# GENERATE VALIDATION PROBABILITIES
# ============================================================

print("\n" + "=" * 60)
print("GENERATING VALIDATION PREDICTIONS")
print("=" * 60)

probabilities = model.predict(
    val_dataset,
    verbose=1
)

# Convert (N, 1) → (N,)
probabilities = probabilities.ravel()


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD ANALYSIS")
print("=" * 60)

print(
    "\nThreshold | Accuracy | Precision | Recall | F1"
)

print("-" * 60)

results = []

for threshold in THRESHOLDS:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    precision = precision_score(
        true_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predictions,
        zero_division=0
    )

    results.append(
        {
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }
    )

    print(
        f"{threshold:9.2f} | "
        f"{accuracy:8.4f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f1:6.4f}"
    )


# ============================================================
# FIND BEST F1 THRESHOLD
# ============================================================

best_result = max(
    results,
    key=lambda x: x["f1"]
)


# ============================================================
# PRINT BEST THRESHOLD
# ============================================================

print("\n" + "=" * 60)
print("BEST VALIDATION F1 THRESHOLD")
print("=" * 60)

print(
    f"\nThreshold : {best_result['threshold']:.2f}"
)

print(
    f"Accuracy  : {best_result['accuracy']:.4f}"
)

print(
    f"Precision : {best_result['precision']:.4f}"
)

print(
    f"Recall    : {best_result['recall']:.4f}"
)

print(
    f"F1-score  : {best_result['f1']:.4f}"
)


# ============================================================
# CONFUSION MATRIX AT BEST THRESHOLD
# ============================================================

best_threshold = best_result["threshold"]

best_predictions = (
    probabilities >= best_threshold
).astype(int)

cm = confusion_matrix(
    true_labels,
    best_predictions
)

print("\n" + "=" * 60)
print(
    f"CONFUSION MATRIX "
    f"(Threshold = {best_threshold:.2f})"
)
print("=" * 60)

print("\n                Predicted")
print("                Healthy  Bleached")

print(
    f"Actual Healthy  {cm[0, 0]:7d}  {cm[0, 1]:8d}"
)

print(
    f"Actual Bleached {cm[1, 0]:7d}  {cm[1, 1]:8d}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_path = (
    "ml/models/threshold_analysis.npy"
)

np.save(
    output_path,
    results,
    allow_pickle=True
)

print(
    f"\nResults saved to:\n{output_path}"
)

print("\nThreshold analysis complete!")