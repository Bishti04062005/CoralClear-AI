
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path("ml")
REPORT_DIR = ROOT / "experiments" / "Stage4_13_Research_Reporting"

CSV_PATH = REPORT_DIR / "consolidated_test_results.csv"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

metrics = [
    "accuracy_percent",
    "precision_percent",
    "recall_percent",
    "f1_percent",
    "roc_auc_percent",
]

metric_labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
]

sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# --------------------------------------------------
# FIGURE 1: OVERALL PERFORMANCE
# --------------------------------------------------

plot_df = df.melt(
    id_vars="model",
    value_vars=metrics[:4],
    var_name="metric",
    value_name="score",
)

label_map = dict(zip(metrics[:4], metric_labels[:4]))
plot_df["metric"] = plot_df["metric"].map(label_map)

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    data=plot_df,
    x="model",
    y="score",
    hue="metric",
)

ax.set_title(
    "Comparative Classification Performance Across Experiments"
)
ax.set_xlabel("Experimental configuration")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.legend(title="Evaluation metric", loc="lower right")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "Figure_1_Overall_Performance.png")
plt.close()

# --------------------------------------------------
# FIGURE 2: METRIC HEATMAP
# --------------------------------------------------

heatmap_df = df.set_index("model")[metrics].copy()
heatmap_df.columns = metric_labels

plt.figure(figsize=(10, 5.5))

ax = sns.heatmap(
    heatmap_df,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Performance (%)"},
    vmin=70,
    vmax=100,
)

ax.set_title("Performance Metric Heatmap")
ax.set_xlabel("Evaluation metric")
ax.set_ylabel("Experimental configuration")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "Figure_2_Performance_Heatmap.png")
plt.close()

# --------------------------------------------------
# FIGURE 3: ROC-AUC COMPARISON
# --------------------------------------------------

auc_df = df.sort_values(
    "roc_auc_percent",
    ascending=False
)

plt.figure(figsize=(9, 5.5))

ax = sns.barplot(
    data=auc_df,
    x="model",
    y="roc_auc_percent",
)

ax.set_title("ROC-AUC Comparison Across Experimental Configurations")
ax.set_xlabel("Experimental configuration")
ax.set_ylabel("ROC-AUC (%)")

ax.set_ylim(80, 100)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "Figure_3_ROC_AUC_Comparison.png")
plt.close()

# --------------------------------------------------
# FIGURE 4: EXPERIMENT FAMILY COMPARISON
# --------------------------------------------------

family_order = [
    "Baseline",
    "Training ablation",
    "Image enhancement",
]

family_df = (
    df.groupby("experiment_type")[[
        "accuracy_percent",
        "f1_percent",
        "roc_auc_percent",
    ]]
    .mean()
    .reindex(family_order)
    .reset_index()
)

family_plot = family_df.melt(
    id_vars="experiment_type",
    var_name="metric",
    value_name="score",
)

family_labels = {
    "accuracy_percent": "Accuracy",
    "f1_percent": "F1-score",
    "roc_auc_percent": "ROC-AUC",
}

family_plot["metric"] = family_plot["metric"].map(family_labels)

plt.figure(figsize=(9, 5.5))

ax = sns.barplot(
    data=family_plot,
    x="experiment_type",
    y="score",
    hue="metric",
    order=family_order,
)

ax.set_title("Average Performance by Experiment Family")
ax.set_xlabel("Experiment family")
ax.set_ylabel("Mean score (%)")
ax.set_ylim(0, 105)
ax.legend(title="Metric")

plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "Figure_4_Experiment_Family_Comparison.png")
plt.close()

# --------------------------------------------------
# EXPORT SUMMARY
# --------------------------------------------------

summary = (
    df.loc[df["f1_percent"].idxmax(), ["model", "f1_percent"]]
)

print("\n========== STAGE 4.13.2 COMPLETE ==========")

print("\nGenerated figures:")

for path in sorted(FIGURE_DIR.glob("*.png")):
    print(path.name)

print("\nHighest observed F1-score:")
print(summary.to_string())

print("\nFigure directory:", FIGURE_DIR)
