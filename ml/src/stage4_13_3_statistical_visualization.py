
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path("ml/experiments")

REPORT_DIR = ROOT / "Stage4_13_Research_Reporting"
STATS_DIR = ROOT / "Stage4_12_Training_Statistical_Comparison"

FIGURE_DIR = REPORT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP_FILE = (
    STATS_DIR / "paired_bootstrap_difference_confidence_intervals.csv"
)
PERMUTATION_FILE = STATS_DIR / "paired_permutation_tests.csv"
MCNEMAR_FILE = STATS_DIR / "mcnemar_exact_tests.csv"

# --------------------------------------------------
# LOAD STATISTICAL RESULTS
# --------------------------------------------------

bootstrap = pd.read_csv(BOOTSTRAP_FILE)
permutation = pd.read_csv(PERMUTATION_FILE)
mcnemar = pd.read_csv(MCNEMAR_FILE)

# Merge adjusted permutation p-values
bootstrap = bootstrap.merge(
    permutation[
        ["comparison", "metric", "p_raw", "p_holm"]
    ],
    on=["comparison", "metric"],
    how="left",
)

metric_order = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

metric_labels = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
}

comparison_order = [
    "Stage 2 - A1",
    "Stage 2 - A2",
    "A1 - A2",
]

# --------------------------------------------------
# FIGURE 5: PAIRED BOOTSTRAP FOREST PLOT
# --------------------------------------------------

plot_df = bootstrap.copy()

plot_df["metric"] = pd.Categorical(
    plot_df["metric"],
    categories=metric_order,
    ordered=True,
)

plot_df["comparison"] = pd.Categorical(
    plot_df["comparison"],
    categories=comparison_order,
    ordered=True,
)

plot_df = plot_df.sort_values(
    ["comparison", "metric"]
).reset_index(drop=True)

plot_df["difference_pp"] = (
    plot_df["difference_first_minus_second"] * 100
)

plot_df["lower_pp"] = plot_df["ci_2.5"] * 100
plot_df["upper_pp"] = plot_df["ci_97.5"] * 100

fig, ax = plt.subplots(figsize=(11, 9))

y_positions = np.arange(len(plot_df))

for i, row in plot_df.iterrows():

    difference = row["difference_pp"]
    lower = row["lower_pp"]
    upper = row["upper_pp"]

    ax.errorbar(
        difference,
        y_positions[i],
        xerr=[[difference - lower], [upper - difference]],
        fmt="o",
        capsize=3,
        markersize=5,
    )

    significance = (
        "*" if row["p_holm"] < 0.05 else "ns"
    )

    ax.text(
        upper + 0.15,
        y_positions[i],
        significance,
        va="center",
        fontsize=8,
    )

labels = [
    f'{row["comparison"]} | {metric_labels[row["metric"]]}'
    for _, row in plot_df.iterrows()
]

ax.set_yticks(y_positions)
ax.set_yticklabels(labels)

ax.axvline(0, linestyle="--", linewidth=1)

ax.set_title(
    "Paired Model Performance Differences with 95% Bootstrap CIs"
)

ax.set_xlabel(
    "Difference in performance (percentage points)\n"
    "Positive values favour the first model"
)

ax.set_ylabel("Model comparison and metric")

ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)

ax.text(
    0.01,
    -0.12,
    "* Significant Holm-adjusted permutation test (p < 0.05); "
    "ns = not significant. CIs are pointwise.",
    transform=ax.transAxes,
    fontsize=8,
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "Figure_5_Paired_Bootstrap_Comparisons.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# --------------------------------------------------
# FIGURE 6: MCNEMAR DISCORDANT COUNTS
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(mcnemar))
width = 0.34

first_counts = mcnemar["first_only_correct"].to_numpy()
second_counts = mcnemar["second_only_correct"].to_numpy()

bars1 = ax.bar(
    x - width / 2,
    first_counts,
    width,
    label="First model only correct",
)

bars2 = ax.bar(
    x + width / 2,
    second_counts,
    width,
    label="Second model only correct",
)

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(mcnemar["comparison"])

ax.set_title(
    "McNemar Test: Discordant Correct Predictions"
)

ax.set_xlabel("Model comparison")
ax.set_ylabel("Number of discordant test images")

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "Figure_6_McNemar_Discordant_Counts.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== STAGE 4.13.3 COMPLETE ==========")

print("\nFigure 5: Paired bootstrap confidence intervals")
print("Figure 6: McNemar discordant prediction counts")

print("\nHolm-significant permutation comparisons:")
significant = permutation[
    permutation["p_holm"] < 0.05
]

print(
    significant[
        ["comparison", "metric", "p_holm"]
    ].to_string(index=False)
)

print("\nMcNemar results:")
print(
    mcnemar[
        [
            "comparison",
            "first_only_correct",
            "second_only_correct",
            "p_holm",
        ]
    ].to_string(index=False)
)

print("\nFigures saved to:", FIGURE_DIR)
