import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# STAGE 4.2
# BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

print("=" * 80)
print("STAGE 4.2 — BOOTSTRAP CONFIDENCE INTERVALS")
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
# 2. OFFICIAL STAGE 2 THRESHOLD
# ============================================================

THRESHOLD = 0.35

y_pred = (
    probabilities >= THRESHOLD
).astype(int)


# ============================================================
# 3. ORIGINAL TEST-SET METRICS
# ============================================================

original_accuracy = accuracy_score(
    y_true,
    y_pred
)

original_precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

original_recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

original_f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

original_auc = roc_auc_score(
    y_true,
    probabilities
)


print("\n")
print("=" * 80)
print("ORIGINAL STAGE 2 TEST METRICS")
print("=" * 80)

print(
    f"Threshold : {THRESHOLD}"
)

print(
    f"Accuracy  : {original_accuracy:.4f}"
)

print(
    f"Precision : {original_precision:.4f}"
)

print(
    f"Recall    : {original_recall:.4f}"
)

print(
    f"F1-score  : {original_f1:.4f}"
)

print(
    f"ROC-AUC   : {original_auc:.4f}"
)


# ============================================================
# 4. BOOTSTRAP SETTINGS
# ============================================================

N_BOOTSTRAPS = 2000

CONFIDENCE_LEVEL = 0.95

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


print("\n")
print("=" * 80)
print("BOOTSTRAP SETTINGS")
print("=" * 80)

print(
    f"Number of bootstrap samples : {N_BOOTSTRAPS}"
)

print(
    f"Confidence level             : "
    f"{CONFIDENCE_LEVEL * 100:.0f}%"
)

print(
    f"Random seed                  : {RANDOM_SEED}"
)


# ============================================================
# 5. STORAGE FOR BOOTSTRAP RESULTS
# ============================================================

bootstrap_accuracy = []

bootstrap_precision = []

bootstrap_recall = []

bootstrap_f1 = []

bootstrap_auc = []


# ============================================================
# 6. BOOTSTRAP RESAMPLING
# ============================================================

n_samples = len(y_true)


for i in range(N_BOOTSTRAPS):

    # Randomly sample test observations
    # WITH replacement.

    indices = rng.integers(
        low=0,
        high=n_samples,
        size=n_samples
    )


    bootstrap_true = y_true[indices]

    bootstrap_pred = y_pred[indices]

    bootstrap_prob = probabilities[indices]


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        bootstrap_true,
        bootstrap_pred
    )


    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    precision = precision_score(
        bootstrap_true,
        bootstrap_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # Recall
    # --------------------------------------------------------

    recall = recall_score(
        bootstrap_true,
        bootstrap_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = f1_score(
        bootstrap_true,
        bootstrap_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    # A bootstrap sample can occasionally contain
    # only one class. ROC-AUC is undefined in that case.

    if len(np.unique(bootstrap_true)) == 2:

        auc = roc_auc_score(
            bootstrap_true,
            bootstrap_prob
        )

        bootstrap_auc.append(auc)


    # --------------------------------------------------------
    # Store metrics
    # --------------------------------------------------------

    bootstrap_accuracy.append(accuracy)

    bootstrap_precision.append(precision)

    bootstrap_recall.append(recall)

    bootstrap_f1.append(f1)


    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (i + 1) % 500 == 0:

        print(
            f"Completed {i + 1}/{N_BOOTSTRAPS} "
            "bootstrap samples..."
        )


# ============================================================
# 7. CONVERT TO NUMPY ARRAYS
# ============================================================

bootstrap_accuracy = np.array(
    bootstrap_accuracy
)

bootstrap_precision = np.array(
    bootstrap_precision
)

bootstrap_recall = np.array(
    bootstrap_recall
)

bootstrap_f1 = np.array(
    bootstrap_f1
)

bootstrap_auc = np.array(
    bootstrap_auc
)


# ============================================================
# 8. CALCULATE 95% CONFIDENCE INTERVAL
# ============================================================

alpha = 1 - CONFIDENCE_LEVEL

lower_percentile = 100 * (alpha / 2)

upper_percentile = 100 * (1 - alpha / 2)


def calculate_ci(values):

    lower = np.percentile(
        values,
        lower_percentile
    )

    upper = np.percentile(
        values,
        upper_percentile
    )

    return lower, upper


# ============================================================
# 9. CALCULATE CONFIDENCE INTERVALS
# ============================================================

accuracy_lower, accuracy_upper = calculate_ci(
    bootstrap_accuracy
)

precision_lower, precision_upper = calculate_ci(
    bootstrap_precision
)

recall_lower, recall_upper = calculate_ci(
    bootstrap_recall
)

f1_lower, f1_upper = calculate_ci(
    bootstrap_f1
)

auc_lower, auc_upper = calculate_ci(
    bootstrap_auc
)


# ============================================================
# 10. CREATE RESULTS TABLE
# ============================================================

results = [

    {
        "Metric": "Accuracy",
        "Original": original_accuracy,
        "CI_Lower": accuracy_lower,
        "CI_Upper": accuracy_upper
    },

    {
        "Metric": "Precision",
        "Original": original_precision,
        "CI_Lower": precision_lower,
        "CI_Upper": precision_upper
    },

    {
        "Metric": "Recall",
        "Original": original_recall,
        "CI_Lower": recall_lower,
        "CI_Upper": recall_upper
    },

    {
        "Metric": "F1",
        "Original": original_f1,
        "CI_Lower": f1_lower,
        "CI_Upper": f1_upper
    },

    {
        "Metric": "ROC-AUC",
        "Original": original_auc,
        "CI_Lower": auc_lower,
        "CI_Upper": auc_upper
    }
]


df = pd.DataFrame(results)


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 90)
print("STAGE 4.2 — 95% BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 90)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 12. SAVE RESULTS
# ============================================================

OUTPUT_PATH = (
    "ml/models/stage4_2_bootstrap_confidence_intervals.csv"
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\n")
print("Results saved to:")

print(OUTPUT_PATH)


# ============================================================
# 13. SAVE BOOTSTRAP DISTRIBUTIONS
# ============================================================

bootstrap_distributions = pd.DataFrame({

    "Accuracy": bootstrap_accuracy,

    "Precision": bootstrap_precision,

    "Recall": bootstrap_recall,

    "F1": bootstrap_f1,

    "ROC_AUC": bootstrap_auc[:len(bootstrap_accuracy)]
})


DISTRIBUTION_PATH = (
    "ml/models/stage4_2_bootstrap_distributions.csv"
)


bootstrap_distributions.to_csv(
    DISTRIBUTION_PATH,
    index=False
)


print("\nBootstrap distributions saved to:")

print(DISTRIBUTION_PATH)


# ============================================================
# 14. FINAL METHODOLOGICAL NOTE
# ============================================================

print("\n")
print("=" * 80)
print("METHODOLOGICAL NOTE")
print("=" * 80)

print(
    "Bootstrap confidence intervals were calculated using "
    "2,000 resamples of the held-out Stage 2 test set."
)

print(
    "The official classification threshold remains 0.35."
)

print(
    "The confidence intervals quantify uncertainty around "
    "the observed test-set metrics."
)

print(
    "The bootstrap procedure does not change the trained model "
    "or the official test-set predictions."
)

print("\nStage 4.2 analysis completed.")