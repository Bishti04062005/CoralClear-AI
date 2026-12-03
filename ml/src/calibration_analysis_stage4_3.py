import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


# ============================================================
# STAGE 4.3
# CALIBRATION ANALYSIS
# ============================================================

print("=" * 80)
print("STAGE 4.3 — CALIBRATION ANALYSIS")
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
# 2. BASIC PROBABILITY CHECK
# ============================================================

print("\n")
print("=" * 80)
print("PROBABILITY CHECK")
print("=" * 80)

print("Minimum probability:", probabilities.min())
print("Maximum probability:", probabilities.max())
print("Mean probability:", probabilities.mean())


# ============================================================
# 3. BRIER SCORE
# ============================================================

brier_score = brier_score_loss(
    y_true,
    probabilities
)

print("\n")
print("=" * 80)
print("BRIER SCORE")
print("=" * 80)

print(
    f"Brier Score: {brier_score:.4f}"
)


# ============================================================
# 4. CALIBRATION CURVE
# ============================================================

N_BINS = 10

fraction_of_positives, mean_predicted_value = calibration_curve(
    y_true,
    probabilities,
    n_bins=N_BINS,
    strategy="uniform"
)


# ============================================================
# 5. CALIBRATION BIN TABLE
# ============================================================

bin_edges = np.linspace(
    0.0,
    1.0,
    N_BINS + 1
)

bin_results = []

for i in range(N_BINS):

    lower = bin_edges[i]
    upper = bin_edges[i + 1]

    if i == N_BINS - 1:

        mask = (
            (probabilities >= lower)
            &
            (probabilities <= upper)
        )

    else:

        mask = (
            (probabilities >= lower)
            &
            (probabilities < upper)
        )

    count = np.sum(mask)

    if count > 0:

        mean_probability = probabilities[mask].mean()

        observed_frequency = y_true[mask].mean()

    else:

        mean_probability = np.nan

        observed_frequency = np.nan


    bin_results.append({

        "Bin": i + 1,

        "Probability_Range":
            f"{lower:.1f}-{upper:.1f}",

        "Samples":
            int(count),

        "Mean_Predicted_Probability":
            mean_probability,

        "Observed_Bleached_Frequency":
            observed_frequency,

        "Calibration_Error":
            (
                abs(
                    mean_probability
                    - observed_frequency
                )
                if count > 0
                else np.nan
            )
    })


bin_df = pd.DataFrame(bin_results)


# ============================================================
# 6. PRINT CALIBRATION TABLE
# ============================================================

print("\n")
print("=" * 110)
print("CALIBRATION BIN ANALYSIS")
print("=" * 110)

print(
    bin_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 7. SAVE CALIBRATION TABLE
# ============================================================

TABLE_PATH = (
    "ml/models/stage4_3_calibration_bins.csv"
)

bin_df.to_csv(
    TABLE_PATH,
    index=False
)

print("\nCalibration table saved to:")
print(TABLE_PATH)


# ============================================================
# 8. CREATE CALIBRATION PLOT
# ============================================================

plt.figure(figsize=(8, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    mean_predicted_value,
    fraction_of_positives,
    marker="o",
    label="Stage 2 EfficientNetB0"
)

plt.xlabel(
    "Mean Predicted Probability"
)

plt.ylabel(
    "Observed Bleached Frequency"
)

plt.title(
    "Calibration Curve — Coral Bleaching Classifier"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()


# ============================================================
# 9. SAVE FIGURE
# ============================================================

FIGURE_PATH = (
    "ml/models/stage4_3_calibration_curve.png"
)

plt.savefig(
    FIGURE_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCalibration figure saved to:")
print(FIGURE_PATH)


# ============================================================
# 10. CALIBRATION INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("CALIBRATION INTERPRETATION")
print("=" * 80)

print(
    "A perfectly calibrated model would have predicted "
    "probabilities close to the observed bleaching frequency."
)

print(
    "Points below the diagonal indicate over-confidence "
    "in the predicted bleaching probability."
)

print(
    "Points above the diagonal indicate under-confidence."
)

print(
    "The Brier score summarizes the squared difference "
    "between predicted probabilities and observed outcomes."
)


# ============================================================
# 11. METHODOLOGICAL NOTE
# ============================================================

print("\n")
print("=" * 80)
print("METHODOLOGICAL NOTE")
print("=" * 80)

print(
    "Calibration analysis uses the held-out Stage 2 test "
    "probabilities without retraining the model."
)

print(
    "The official classification threshold remains 0.35."
)

print(
    "Calibration analysis evaluates probability quality "
    "and does not change the classification threshold."
)

print("\nStage 4.3 analysis completed.")