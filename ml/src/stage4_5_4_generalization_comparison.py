import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# STAGE 4.5.4 — GENERALIZATION COMPARISON
# ============================================================

MODEL_DIR = Path("ml/models")

ORIGINAL = {
    "Dataset": "Original Test Set",
    "Accuracy": 0.8875,
    "Precision": 0.8257,
    "Recall": 0.8900,
    "F1": 0.8567,
    "ROC-AUC": 0.9512
}

EXTERNAL = {
    "Dataset": "External Dataset",
    "Accuracy": 0.7425,
    "Precision": 0.6757,
    "Recall": 0.7835,
    "F1": 0.7256,
    "ROC-AUC": 0.8309
}


# ------------------------------------------------------------
# Create comparison table
# ------------------------------------------------------------

df = pd.DataFrame([ORIGINAL, EXTERNAL])

print("\n" + "=" * 80)
print("STAGE 4.5.4 — GENERALIZATION COMPARISON")
print("=" * 80)

print("\n")
print(df.to_string(index=False))


# ------------------------------------------------------------
# Calculate performance degradation
# ------------------------------------------------------------

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

comparison = []

for metric in metrics:

    original = ORIGINAL[metric]
    external = EXTERNAL[metric]

    difference = external - original

    comparison.append({
        "Metric": metric,
        "Original": original,
        "External": external,
        "Change": difference,
        "Change_pp": difference * 100
    })

comparison_df = pd.DataFrame(comparison)

print("\n" + "=" * 80)
print("PERFORMANCE CHANGE")
print("=" * 80)

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "Original": "{:.4f}".format,
            "External": "{:.4f}".format,
            "Change": "{:.4f}".format,
            "Change_pp": "{:.2f}".format
        }
    )
)


# ------------------------------------------------------------
# Save CSV
# ------------------------------------------------------------

output_csv = MODEL_DIR / "stage4_5_4_generalization_comparison.csv"

comparison_df.to_csv(output_csv, index=False)

print(f"\nSaved: {output_csv}")


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

plot_df = comparison_df.set_index("Metric")[["Original", "External"]]

ax = plot_df.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title(
    "Stage 2 EfficientNetB0: Original vs External Performance"
)

ax.set_ylabel("Score")
ax.set_xlabel("Metric")

ax.set_ylim(0, 1)

plt.xticks(rotation=0)
plt.tight_layout()

output_plot = MODEL_DIR / "stage4_5_4_generalization_comparison.png"

plt.savefig(output_plot, dpi=300)
plt.close()

print(f"Saved: {output_plot}")


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("GENERALIZATION SUMMARY")
print("=" * 80)

print(
    f"Accuracy decreased by "
    f"{(ORIGINAL['Accuracy'] - EXTERNAL['Accuracy']) * 100:.2f} percentage points."
)

print(
    f"Precision decreased by "
    f"{(ORIGINAL['Precision'] - EXTERNAL['Precision']) * 100:.2f} percentage points."
)

print(
    f"Recall decreased by "
    f"{(ORIGINAL['Recall'] - EXTERNAL['Recall']) * 100:.2f} percentage points."
)

print(
    f"F1 decreased by "
    f"{(ORIGINAL['F1'] - EXTERNAL['F1']) * 100:.2f} percentage points."
)

print(
    f"ROC-AUC decreased by "
    f"{(ORIGINAL['ROC-AUC'] - EXTERNAL['ROC-AUC']) * 100:.2f} percentage points."
)