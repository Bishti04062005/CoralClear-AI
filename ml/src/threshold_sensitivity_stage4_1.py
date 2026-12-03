import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# STAGE 4.1
# THRESHOLD SENSITIVITY ANALYSIS
# ============================================================

print("=" * 80)
print("STAGE 4.1 — THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 80)


# ============================================================
# 1. LOAD STAGE 2 TEST RESULTS
# ============================================================

PROB_PATH = "ml/models/stage2_test_probabilities.npy"
LABEL_PATH = "ml/models/stage2_test_labels.npy"

probabilities = np.load(PROB_PATH)
y_true = np.load(LABEL_PATH)

print("\nLoaded test probabilities:", len(probabilities))
print("Loaded test labels:", len(y_true))

assert len(probabilities) == len(y_true), (
    "Number of probabilities and labels must be equal."
)


# ============================================================
# 2. THRESHOLDS TO TEST
# ============================================================

thresholds = np.arange(0.10, 0.91, 0.05)

results = []


# ============================================================
# 3. TEST EACH THRESHOLD
# ============================================================

for threshold in thresholds:

    # Probability >= threshold → Bleached (1)
    # Probability < threshold  → Healthy (0)

    y_pred = (
        probabilities >= threshold
    ).astype(int)


    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    specificity = tn / (tn + fp)


    # --------------------------------------------------------
    # False Positive Rate
    # --------------------------------------------------------

    fpr = fp / (fp + tn)


    # --------------------------------------------------------
    # False Negative Rate
    # --------------------------------------------------------

    fnr = fn / (fn + tp)


    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Specificity": specificity,
        "FPR": fpr,
        "FNR": fnr,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


# ============================================================
# 4. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(results)


# ============================================================
# 5. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 120)
print("THRESHOLD SENSITIVITY RESULTS")
print("=" * 120)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 6. SAVE CSV
# ============================================================

OUTPUT_PATH = (
    "ml/models/stage4_1_threshold_sensitivity.csv"
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n")
print("Results saved to:")
print(OUTPUT_PATH)


# ============================================================
# 7. FIND DESCRIPTIVE BEST F1 THRESHOLD
# ============================================================

best_f1_index = df["F1"].idxmax()

best_f1_row = df.loc[best_f1_index]


print("\n")
print("=" * 80)
print("DESCRIPTIVE BEST TEST-SET F1")
print("=" * 80)

print(
    "Threshold:",
    best_f1_row["Threshold"]
)

print(
    "F1:",
    round(best_f1_row["F1"], 4)
)

print(
    "Accuracy:",
    round(best_f1_row["Accuracy"], 4)
)

print(
    "Precision:",
    round(best_f1_row["Precision"], 4)
)

print(
    "Recall:",
    round(best_f1_row["Recall"], 4)
)

print(
    "Specificity:",
    round(best_f1_row["Specificity"], 4)
)


# ============================================================
# 8. OFFICIAL STAGE 2 THRESHOLD
# ============================================================

OFFICIAL_THRESHOLD = 0.35


official_row = df[
    df["Threshold"] == OFFICIAL_THRESHOLD
].iloc[0]


print("\n")
print("=" * 80)
print("OFFICIAL STAGE 2 THRESHOLD")
print("=" * 80)

print(
    "Threshold:",
    OFFICIAL_THRESHOLD
)

print(
    "Accuracy:",
    round(official_row["Accuracy"], 4)
)

print(
    "Precision:",
    round(official_row["Precision"], 4)
)

print(
    "Recall:",
    round(official_row["Recall"], 4)
)

print(
    "F1:",
    round(official_row["F1"], 4)
)

print(
    "Specificity:",
    round(official_row["Specificity"], 4)
)

print(
    "TN:",
    int(official_row["TN"])
)

print(
    "FP:",
    int(official_row["FP"])
)

print(
    "FN:",
    int(official_row["FN"])
)

print(
    "TP:",
    int(official_row["TP"])
)


# ============================================================
# 9. METHODOLOGICAL NOTE
# ============================================================

print("\n")
print("=" * 80)
print("METHODOLOGICAL NOTE")
print("=" * 80)

print(
    "The official Stage 2 threshold is 0.35."
)

print(
    "It was selected using the validation set."
)

print(
    "This Stage 4.1 analysis evaluates threshold sensitivity "
    "on the held-out test set."
)

print(
    "The best test-set F1 threshold is descriptive only."
)

print(
    "It must NOT replace the official threshold of 0.35."
)

print("\nStage 4.1 analysis completed.")