import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix


# ============================================================
# STAGE 4.4
# CLASS-WISE ERROR ANALYSIS
# ============================================================

print("=" * 80)
print("STAGE 4.4 — CLASS-WISE ERROR ANALYSIS")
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

assert len(probabilities) == len(y_true)


# ============================================================
# 2. OFFICIAL THRESHOLD
# ============================================================

THRESHOLD = 0.35

y_pred = (
    probabilities >= THRESHOLD
).astype(int)


print("\nOfficial threshold:", THRESHOLD)


# ============================================================
# 3. CONFUSION MATRIX
# ============================================================

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()


print("\n")
print("=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives  :", tp)


# ============================================================
# 4. IDENTIFY FOUR PREDICTION GROUPS
# ============================================================

true_negative_mask = (
    (y_true == 0)
    &
    (y_pred == 0)
)

false_positive_mask = (
    (y_true == 0)
    &
    (y_pred == 1)
)

false_negative_mask = (
    (y_true == 1)
    &
    (y_pred == 0)
)

true_positive_mask = (
    (y_true == 1)
    &
    (y_pred == 1)
)


# ============================================================
# 5. EXTRACT PROBABILITIES
# ============================================================

tn_probs = probabilities[
    true_negative_mask
]

fp_probs = probabilities[
    false_positive_mask
]

fn_probs = probabilities[
    false_negative_mask
]

tp_probs = probabilities[
    true_positive_mask
]


# ============================================================
# 6. SUMMARY FUNCTION
# ============================================================

def summarize_group(
    name,
    values
):

    return {

        "Group": name,

        "Count": len(values),

        "Mean_Probability":
            np.mean(values),

        "Median_Probability":
            np.median(values),

        "Minimum_Probability":
            np.min(values),

        "Maximum_Probability":
            np.max(values),

        "Std_Probability":
            np.std(values)
    }


# ============================================================
# 7. CREATE ERROR SUMMARY
# ============================================================

summary = [

    summarize_group(
        "True Negative",
        tn_probs
    ),

    summarize_group(
        "False Positive",
        fp_probs
    ),

    summarize_group(
        "False Negative",
        fn_probs
    ),

    summarize_group(
        "True Positive",
        tp_probs
    )
]


summary_df = pd.DataFrame(
    summary
)


# ============================================================
# 8. PRINT SUMMARY
# ============================================================

print("\n")
print("=" * 110)
print("CLASS-WISE PREDICTION PROBABILITY SUMMARY")
print("=" * 110)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 9. SAVE SUMMARY
# ============================================================

SUMMARY_PATH = (
    "ml/models/stage4_4_classwise_probability_summary.csv"
)

summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)

print("\nSummary saved to:")
print(SUMMARY_PATH)


# ============================================================
# 10. ERROR-ONLY SUMMARY
# ============================================================

error_df = summary_df[
    summary_df["Group"].isin(
        [
            "False Positive",
            "False Negative"
        ]
    )
].copy()


print("\n")
print("=" * 80)
print("ERROR ANALYSIS")
print("=" * 80)

print(
    error_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 11. SAVE RAW PREDICTION TABLE
# ============================================================

prediction_df = pd.DataFrame({

    "True_Label": y_true,

    "Predicted_Label": y_pred,

    "Bleaching_Probability": probabilities
})


prediction_df["Prediction_Type"] = "Unknown"


prediction_df.loc[
    true_negative_mask,
    "Prediction_Type"
] = "True Negative"


prediction_df.loc[
    false_positive_mask,
    "Prediction_Type"
] = "False Positive"


prediction_df.loc[
    false_negative_mask,
    "Prediction_Type"
] = "False Negative"


prediction_df.loc[
    true_positive_mask,
    "Prediction_Type"
] = "True Positive"


PREDICTION_PATH = (
    "ml/models/stage4_4_test_prediction_analysis.csv"
)

prediction_df.to_csv(
    PREDICTION_PATH,
    index=False
)

print("\nPrediction analysis saved to:")
print(PREDICTION_PATH)


# ============================================================
# 12. CREATE PROBABILITY DISTRIBUTION PLOT
# ============================================================

plt.figure(
    figsize=(10, 7)
)


plt.hist(
    tn_probs,
    bins=30,
    alpha=0.5,
    label="True Negative"
)


plt.hist(
    fp_probs,
    bins=30,
    alpha=0.5,
    label="False Positive"
)


plt.hist(
    fn_probs,
    bins=30,
    alpha=0.5,
    label="False Negative"
)


plt.hist(
    tp_probs,
    bins=30,
    alpha=0.5,
    label="True Positive"
)


plt.axvline(
    THRESHOLD,
    linestyle="--",
    linewidth=2,
    label="Official Threshold = 0.35"
)


plt.xlabel(
    "Predicted Bleaching Probability"
)

plt.ylabel(
    "Number of Test Images"
)

plt.title(
    "Stage 2 Prediction Probability Distribution by Error Type"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()


# ============================================================
# 13. SAVE FIGURE
# ============================================================

FIGURE_PATH = (
    "ml/models/stage4_4_probability_distribution.png"
)

plt.savefig(
    FIGURE_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nProbability distribution figure saved to:")
print(FIGURE_PATH)


# ============================================================
# 14. ERROR RATES
# ============================================================

healthy_count = np.sum(
    y_true == 0
)

bleached_count = np.sum(
    y_true == 1
)


false_positive_rate = (
    fp / healthy_count
)

false_negative_rate = (
    fn / bleached_count
)


print("\n")
print("=" * 80)
print("CLASS-WISE ERROR RATES")
print("=" * 80)

print(
    f"Healthy samples: {healthy_count}"
)

print(
    f"Bleached samples: {bleached_count}"
)

print(
    f"False Positive Rate: "
    f"{false_positive_rate:.4f}"
)

print(
    f"False Negative Rate: "
    f"{false_negative_rate:.4f}"
)


# ============================================================
# 15. METHODOLOGICAL NOTE
# ============================================================

print("\n")
print("=" * 80)
print("METHODOLOGICAL NOTE")
print("=" * 80)

print(
    "Class-wise error analysis uses the held-out Stage 2 "
    "test predictions."
)

print(
    "The official classification threshold remains 0.35."
)

print(
    "False positives correspond to healthy coral predicted "
    "as bleached."
)

print(
    "False negatives correspond to bleached coral predicted "
    "as healthy."
)

print(
    "Probability distributions are used to investigate "
    "confidence patterns associated with correct and incorrect "
    "predictions."
)

print("\nStage 4.4 analysis completed.")