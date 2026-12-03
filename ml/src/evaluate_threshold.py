import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ============================================================
# SETTINGS
# ============================================================

THRESHOLD = 0.45

PROBABILITIES_PATH = "ml/models/test_probabilities.npy"
LABELS_PATH = "ml/models/test_labels.npy"


# ============================================================
# LOAD TEST RESULTS
# ============================================================

print("=" * 60)
print("TEST SET EVALUATION AT THRESHOLD = 0.45")
print("=" * 60)

probabilities = np.load(PROBABILITIES_PATH)
true_labels = np.load(LABELS_PATH)

print(f"\nNumber of test samples: {len(true_labels)}")


# ============================================================
# APPLY THRESHOLD
# ============================================================

predictions = (probabilities >= THRESHOLD).astype(int)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(true_labels, predictions)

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

roc_auc = roc_auc_score(
    true_labels,
    probabilities
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\nTEST SET RESULTS")
print("-" * 40)

print(f"Threshold : {THRESHOLD:.2f}")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(true_labels, predictions)

print("\nCONFUSION MATRIX")
print("-" * 40)

print("                Predicted")
print("                Healthy  Bleached")
print(f"Actual Healthy  {cm[0, 0]:8d} {cm[0, 1]:9d}")
print(f"Actual Bleached {cm[1, 0]:8d} {cm[1, 1]:9d}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")
print("-" * 40)

print(
    classification_report(
        true_labels,
        predictions,
        target_names=[
            "Healthy Hard Coral",
            "Bleached Hard Coral"
        ],
        zero_division=0
    )
)


# ============================================================
# INTERPRETATION
# ============================================================

print("\nTHRESHOLD INTERPRETATION")
print("-" * 40)

print(f"Probability >= {THRESHOLD:.2f} → Bleached Hard Coral")
print(f"Probability <  {THRESHOLD:.2f} → Healthy Hard Coral")

print("\nEvaluation completed successfully!")