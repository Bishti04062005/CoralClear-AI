
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix
)

# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent

RESULTS = (
    ROOT / "ml" / "external_validation" / "results"
)

FIGURES = (
    ROOT / "ml" / "external_validation" / "figures"
)

FIGURES.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = (
    RESULTS / "external_per_image_predictions.csv"
)

OVERALL_FILE = (
    RESULTS / "external_overall_metrics.csv"
)

SOURCE_FILE = (
    RESULTS / "external_source_metrics.csv"
)

# ==================================================
# LOAD DATA
# ==================================================

predictions = pd.read_csv(PREDICTIONS_FILE)
overall = pd.read_csv(OVERALL_FILE)
source = pd.read_csv(SOURCE_FILE)

models = [
    "Stage 1",
    "Stage 2",
    "A1",
    "A2",
    "E1 - CLAHE",
    "E2 - LAB",
    "E3 - DCP"
]

# Preserve intended model order.
overall["model"] = pd.Categorical(
    overall["model"],
    categories=models,
    ordered=True
)

overall = overall.sort_values("model")

source["model"] = pd.Categorical(
    source["model"],
    categories=models,
    ordered=True
)

source = source.sort_values(
    ["model", "source"]
)

# Convert labels.
label_map = {
    "healthy": 0,
    "bleached": 1
}

predictions["true_label"] = (
    predictions["true_label"]
    .str.lower()
    .map(label_map)
)

predictions["predicted_label"] = (
    predictions["predicted_label"]
    .astype(str)
    .str.lower()
    .map(label_map)
)

if predictions["true_label"].isna().any():
    raise ValueError("Invalid ground-truth labels.")

# ==================================================
# VALIDATE DATA
# ==================================================

assert len(overall) == 7
assert len(predictions) == 1169 * 7
assert set(predictions["model"]) == set(models)

assert not predictions.duplicated(
    ["filename", "model"]
).any()

print("Prediction records:", len(predictions))
print("Models:", len(models))
print("Unique images:", predictions["filename"].nunique())

# ==================================================
# FIGURE 1: ROC CURVES
# ==================================================

plt.figure(figsize=(9, 7))

for model in models:

    subset = predictions[
        predictions["model"] == model
    ]

    y_true = subset["true_label"].to_numpy()

    y_prob = subset[
        "bleaching_probability"
    ].to_numpy()

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model} (AUC = {roc_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("External Validation ROC Curves")
plt.legend(loc="lower right", fontsize=8)
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURES / "Figure_1_External_ROC_Curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# FIGURE 2: CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    2, 4,
    figsize=(16, 8)
)

axes = axes.flatten()

for i, model in enumerate(models):

    subset = predictions[
        predictions["model"] == model
    ]

    y_true = subset["true_label"].to_numpy()

    y_pred = subset[
        "predicted_label"
    ].to_numpy()

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    image = axes[i].imshow(cm)

    axes[i].set_title(model)
    axes[i].set_xlabel("Predicted label")
    axes[i].set_ylabel("Actual label")

    axes[i].set_xticks([0, 1])
    axes[i].set_yticks([0, 1])

    axes[i].set_xticklabels(
        ["Healthy", "Bleached"],
        rotation=15
    )

    axes[i].set_yticklabels(
        ["Healthy", "Bleached"]
    )

    for row in range(2):
        for col in range(2):
            axes[i].text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=12
            )

axes[-1].axis("off")

fig.suptitle(
    "External Validation Confusion Matrices",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure_2_Confusion_Matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# FIGURE 3: OVERALL MODEL COMPARISON
# ==================================================

metrics = [
    "accuracy",
    "f1_score",
    "roc_auc"
]

metric_labels = [
    "Accuracy",
    "F1-score",
    "ROC-AUC"
]

x = np.arange(len(models))
width = 0.24

fig, ax = plt.subplots(figsize=(12, 7))

for i, (metric, label) in enumerate(
    zip(metrics, metric_labels)
):

    values = overall[metric].to_numpy()

    ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=label
    )

ax.set_xlabel("Model")
ax.set_ylabel("Score")
ax.set_title(
    "Overall External Validation Performance"
)

ax.set_xticks(x)
ax.set_xticklabels(
    models,
    rotation=25,
    ha="right"
)

ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure_3_Overall_Model_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# FIGURE 4: SOURCE-WISE COMPARISON
# ==================================================

source_metrics = [
    "accuracy",
    "f1_score",
    "roc_auc"
]

source_labels = [
    "Accuracy",
    "F1-score",
    "ROC-AUC"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6)
)

for ax, metric, label in zip(
    axes,
    source_metrics,
    source_labels
):

    pivot = source.pivot(
        index="model",
        columns="source",
        values=metric
    )

    pivot = pivot.reindex(models)

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75
    )

    ax.set_title(label)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=35
    )

    ax.grid(axis="y", alpha=0.25)

    ax.legend(title="Source")

fig.suptitle(
    "Source-wise External Validation Performance",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure_4_Source_Wise_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("CORALCLEAR AI RESEARCH FIGURES GENERATED")
print("=" * 60)

for file in sorted(FIGURES.glob("*.png")):
    print(file.name, "|", file.stat().st_size, "bytes")

print("\nOutput folder:", FIGURES)
print("Resolution: 300 DPI")
print("All figures generated from saved evaluation results.")
