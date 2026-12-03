import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_pipeline import load_split, create_tf_dataset


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"

THRESHOLDS = np.arange(0.20, 0.81, 0.05)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("=" * 60)
print("STAGE 2 - VALIDATION THRESHOLD ANALYSIS")
print("=" * 60)

print("\nLoading validation dataset...")

val_paths, val_labels = load_split("validation")

val_dataset = create_tf_dataset(
    val_paths,
    val_labels,
    shuffle=False
)

true_labels = np.array(val_labels)


print(f"Validation samples: {len(true_labels)}")


# ============================================================
# LOAD STAGE 2 MODEL
# ============================================================

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Stage 2 model loaded successfully.")


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

print("\nGenerating validation probabilities...")

probabilities = model.predict(
    val_dataset,
    verbose=1
).ravel()


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n")
print("THRESHOLD ANALYSIS")
print("-" * 60)

print(
    "Threshold | Accuracy | Precision | Recall | F1"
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

    results.append({

        "threshold": float(threshold),

        "accuracy": float(accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1": float(f1)

    })

    print(
        f"{threshold:.2f}      | "
        f"{accuracy:.4f}   | "
        f"{precision:.4f}    | "
        f"{recall:.4f} | "
        f"{f1:.4f}"
    )


# ============================================================
# SELECT BEST VALIDATION THRESHOLD
# ============================================================

best_result = max(
    results,
    key=lambda x: x["f1"]
)

best_threshold = best_result["threshold"]


# ============================================================
# BEST RESULT
# ============================================================

best_predictions = (
    probabilities >= best_threshold
).astype(int)


best_cm = confusion_matrix(
    true_labels,
    best_predictions
)


print("\n")
print("=" * 60)
print("BEST STAGE 2 VALIDATION THRESHOLD")
print("=" * 60)

print(
    f"Threshold : {best_threshold:.2f}"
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
# CONFUSION MATRIX
# ============================================================

print("\nCONFUSION MATRIX")
print("-" * 40)

print("                Predicted")
print("                Healthy  Bleached")

print(
    f"Actual Healthy      "
    f"{best_cm[0,0]:4d}       "
    f"{best_cm[0,1]:4d}"
)

print(
    f"Actual Bleached     "
    f"{best_cm[1,0]:4d}       "
    f"{best_cm[1,1]:4d}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

np.save(
    "ml/models/stage2_threshold_analysis.npy",
    results,
    allow_pickle=True
)

np.save(
    "ml/models/stage2_val_probabilities.npy",
    probabilities
)

np.save(
    "ml/models/stage2_val_labels.npy",
    true_labels
)


print("\nResults saved.")

print(
    "ml/models/stage2_threshold_analysis.npy"
)

print(
    "ml/models/stage2_val_probabilities.npy"
)

print(
    "ml/models/stage2_val_labels.npy"
)