import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


MODEL_DIR = Path("ml/models")

THRESHOLD = 0.35


# ============================================================
# LOAD EXTERNAL RESULTS
# ============================================================

probs = np.load(
    MODEL_DIR / "stage4_5_3_external_probabilities.npy"
)

labels = np.load(
    MODEL_DIR / "stage4_5_3_external_labels.npy"
)

predictions = (probs >= THRESHOLD).astype(int)


print("=" * 80)
print("STAGE 4.5.4 — EXTERNAL PROBABILITY ANALYSIS")
print("=" * 80)

print(f"Samples: {len(probs)}")
print(f"Threshold: {THRESHOLD}")


# ============================================================
# CONFUSION GROUPS
# ============================================================

TN = (labels == 0) & (predictions == 0)
FP = (labels == 0) & (predictions == 1)
FN = (labels == 1) & (predictions == 0)
TP = (labels == 1) & (predictions == 1)


groups = {
    "TN": TN,
    "FP": FP,
    "FN": FN,
    "TP": TP
}


rows = []

for name, mask in groups.items():

    values = probs[mask]

    rows.append({
        "Group": name,
        "Count": len(values),
        "Mean": np.mean(values),
        "Median": np.median(values),
        "Min": np.min(values),
        "Max": np.max(values),
        "Std": np.std(values)
    })


summary = pd.DataFrame(rows)

print("\n")
print(summary.to_string(index=False))


# ============================================================
# SAVE SUMMARY
# ============================================================

output_csv = MODEL_DIR / \
    "stage4_5_4_external_probability_summary.csv"

summary.to_csv(output_csv, index=False)

print(f"\nSaved: {output_csv}")


# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    probs[labels == 0],
    bins=30,
    alpha=0.6,
    label="Healthy"
)

plt.hist(
    probs[labels == 1],
    bins=30,
    alpha=0.6,
    label="Unhealthy/Bleached"
)

plt.axvline(
    THRESHOLD,
    linestyle="--",
    linewidth=2,
    label="Threshold = 0.35"
)

plt.xlabel("Predicted Bleaching Probability")
plt.ylabel("Number of Images")

plt.title(
    "External Dataset: Prediction Probability Distribution"
)

plt.legend()

plt.tight_layout()

output_plot = MODEL_DIR / \
    "stage4_5_4_external_probability_distribution.png"

plt.savefig(
    output_plot,
    dpi=300
)

plt.close()

print(f"Saved: {output_plot}")