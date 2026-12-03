import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = (
    "ml/models/"
    "coral_efficientnetb0_ablation_no_augmentation.keras"
)

VAL_PROB_PATH = (
    "ml/models/"
    "stage4_6_no_augmentation_val_probabilities.npy"
)

VAL_LABEL_PATH = (
    "ml/models/"
    "stage4_6_no_augmentation_val_labels.npy"
)

RESULT_PATH = (
    "ml/models/"
    "stage4_6_A1_validation_threshold_analysis.csv"
)

BEST_THRESHOLD_PATH = (
    "ml/models/"
    "stage4_6_A1_best_threshold.txt"
)


# ============================================================
# IMPORTANT
# ============================================================
#
# This script expects validation probabilities.
#
# If they don't exist, the main A1 script must first be
# modified to save them.
#
# ============================================================


print("=" * 70)
print("STAGE 4.6 - A1 THRESHOLD ANALYSIS")
print("=" * 70)


# ============================================================
# LOAD VALIDATION RESULTS
# ============================================================

if not os.path.exists(VAL_PROB_PATH):

    print()
    print("Validation probabilities were not saved.")
    print()
    print("We need to modify the A1 training script to")
    print("generate and save validation probabilities.")
    print()
    print("DO NOT run A2 yet.")
    print()
    raise SystemExit


val_probabilities = np.load(
    VAL_PROB_PATH
)

val_labels = np.load(
    VAL_LABEL_PATH
)


# ============================================================
# THRESHOLD SEARCH
# ============================================================

results = []

thresholds = np.arange(
    0.01,
    1.00,
    0.01
)


for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        val_labels,
        predictions
    )

    precision = precision_score(
        val_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        val_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        val_labels,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        val_labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    results.append({

        "threshold": threshold,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "specificity": specificity,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp
    })


df = pd.DataFrame(results)


# ============================================================
# BEST THRESHOLD
# ============================================================

best = df.loc[
    df["f1"].idxmax()
]

best_threshold = float(
    best["threshold"]
)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    RESULT_PATH,
    index=False
)

with open(
    BEST_THRESHOLD_PATH,
    "w"
) as f:

    f.write(
        str(best_threshold)
    )


# ============================================================
# PRINT
# ============================================================

print()
print("=" * 70)
print("BEST A1 VALIDATION THRESHOLD")
print("=" * 70)

print(
    f"Threshold   : {best_threshold:.2f}"
)

print(
    f"Accuracy    : {best['accuracy']:.4f}"
)

print(
    f"Precision   : {best['precision']:.4f}"
)

print(
    f"Recall      : {best['recall']:.4f}"
)

print(
    f"F1          : {best['f1']:.4f}"
)

print(
    f"Specificity : {best['specificity']:.4f}"
)

print()
print("Confusion Matrix:")

print(
    f"TN = {int(best['TN'])}"
)

print(
    f"FP = {int(best['FP'])}"
)

print(
    f"FN = {int(best['FN'])}"
)

print(
    f"TP = {int(best['TP'])}"
)

print()
print("Saved:")
print(RESULT_PATH)
print(BEST_THRESHOLD_PATH)

print("=" * 70)