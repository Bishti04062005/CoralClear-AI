
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(".")
MODEL_DIR = ROOT / "ml" / "models"
EXPERIMENT_DIR = ROOT / "ml" / "experiments"

OUTPUT_DIR = EXPERIMENT_DIR / "Stage4_14_Manuscript_Validation"
FIGURE_DIR = OUTPUT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Stage 1": {
        "prob": MODEL_DIR / "test_probabilities.npy",
        "labels": MODEL_DIR / "test_labels.npy",
        "threshold": 0.45,
    },
    "Stage 2": {
        "prob": MODEL_DIR / "stage2_test_probabilities.npy",
        "labels": MODEL_DIR / "stage2_test_labels.npy",
        "threshold": 0.35,
    },
    "A1": {
        "prob": MODEL_DIR / "stage4_6_no_augmentation_test_probabilities.npy",
        "labels": MODEL_DIR / "stage4_6_no_augmentation_test_labels.npy",
        "threshold": 0.58,
    },
    "A2": {
        "prob": MODEL_DIR / "stage4_6_A2_test_probabilities.npy",
        "labels": MODEL_DIR / "stage4_6_A2_test_labels.npy",
        "threshold": 0.51,
    },
    "E1 - CLAHE": {
        "prob": EXPERIMENT_DIR / "E1_CLAHE" / "test_probabilities.npy",
        "labels": EXPERIMENT_DIR / "E1_CLAHE" / "test_labels.npy",
        "threshold": 0.47,
    },
    "E2 - LAB": {
        "prob": EXPERIMENT_DIR / "E2_LAB" / "test_probabilities.npy",
        "labels": EXPERIMENT_DIR / "E2_LAB" / "test_labels.npy",
        "threshold": 0.45,
    },
    "E3 - DCP": {
        "prob": EXPERIMENT_DIR / "E3_DCP" / "test_probabilities.npy",
        "labels": EXPERIMENT_DIR / "E3_DCP" / "test_labels.npy",
        "threshold": 0.39,
    },
}

CLASS_NAMES = [
    "Healthy Hard Coral",
    "Bleached Hard Coral"
]

# ============================================================
# LOAD AND VALIDATE
# ============================================================

print("=" * 70)
print("STAGE 4.14.5 - ROC AND CONFUSION MATRIX GENERATION")
print("=" * 70)

results = {}
reference_labels = None

for name, config in MODELS.items():

    for key in ["prob", "labels"]:
        if not config[key].exists():
            raise FileNotFoundError(
                f"{name}: missing {config[key]}"
            )

    y = np.load(config["labels"]).ravel().astype(int)
    p = np.load(config["prob"]).ravel().astype(float)

    if len(y) != len(p):
        raise ValueError(f"{name}: labels/probabilities length mismatch")

    if not np.isfinite(p).all():
        raise ValueError(f"{name}: non-finite probabilities")

    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{name}: invalid labels")

    if np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name}: probabilities outside [0,1]")

    if reference_labels is None:
        reference_labels = y.copy()
    elif not np.array_equal(reference_labels, y):
        raise ValueError(
            f"{name}: test labels/order do not match reference"
        )

    threshold = config["threshold"]
    pred = (p >= threshold).astype(int)

    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    results[name] = {
        "labels": y,
        "probabilities": p,
        "predictions": pred,
        "threshold": threshold,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0,
        "auc": roc_auc_score(y, p),
    }

    print(
        f"{name}: {len(y)} samples | "
        f"threshold={threshold:.2f} | "
        f"AUC={results[name]['auc']:.5f}"
    )

print("\nAll seven models have matching test-label order.")
print("Reference test samples:", len(reference_labels))

# ============================================================
# FIGURE 1: ACTUAL ROC CURVES
# ============================================================

plt.figure(figsize=(10, 8))

for name, result in results.items():

    fpr, tpr, _ = roc_curve(
        result["labels"],
        result["probabilities"]
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC = {result['auc']:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - CoralClear AI Model Comparison")
plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.grid(alpha=0.25)
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()

roc_path = FIGURE_DIR / "Figure_7_Actual_ROC_Curves.png"

plt.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSaved:", roc_path)



# ============================================================
# FIGURE 2: CONFUSION MATRICES
# ============================================================

# Wider GridSpec: four panels on top, three centered below.
# Reduce repeated axis labels to prevent overlap.

fig = plt.figure(figsize=(18, 10))

gs = fig.add_gridspec(
    2, 8,
    left=0.07,
    right=0.98,
    bottom=0.08,
    top=0.91,
    wspace=0.65,
    hspace=0.55
)

axes = []

# Top row: four panels
for col in range(4):
    axes.append(
        fig.add_subplot(gs[0, col * 2:(col + 1) * 2])
    )

# Bottom row: three centered panels
for col in range(3):
    axes.append(
        fig.add_subplot(gs[1, (col * 2) + 1:(col * 2) + 3])
    )

for index, (name, result) in enumerate(results.items()):

    ax = axes[index]
    cm = result["cm"]

    ax.imshow(cm, interpolation="nearest", cmap="Blues")

    ax.set_title(
        f"{name}\nThreshold = {result['threshold']:.2f}",
        fontsize=11,
        pad=10
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Healthy", "Bleached"],
        rotation=20,
        ha="right",
        fontsize=9
    )

    ax.set_yticklabels(
        ["Healthy", "Bleached"],
        fontsize=9
    )

    # Only bottom row gets the Predicted axis title.
    if index >= 4:
        ax.set_xlabel("Predicted", labelpad=8)
    else:
        ax.set_xlabel("")

    # Only the first panel of each row gets the Actual axis title.
    if index in [0, 4]:
        ax.set_ylabel("Actual", labelpad=8)
    else:
        ax.set_ylabel("")

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold"
            )

fig.suptitle(
    "Confusion Matrices - CoralClear AI Test Set",
    fontsize=16,
    y=0.97
)

cm_path = FIGURE_DIR / "Figure_8_Confusion_Matrices.png"

fig.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", cm_path)

# ============================================================
# MANUSCRIPT METRICS TABLE
# ============================================================

rows = []

for name, r in results.items():

    rows.append({
        "Model": name,
        "Threshold": r["threshold"],
        "TN": r["tn"],
        "FP": r["fp"],
        "FN": r["fn"],
        "TP": r["tp"],
        "Accuracy": r["accuracy"],
        "Precision": r["precision"],
        "Recall": r["recall"],
        "Specificity": r["specificity"],
        "F1": r["f1"],
        "ROC_AUC": r["auc"],
    })

metrics_df = pd.DataFrame(rows)

csv_path = OUTPUT_DIR / "stage4_14_5_recomputed_metrics.csv"

metrics_df.to_csv(csv_path, index=False)

print("\nSaved:", csv_path)

print("\nRECOMPUTED TEST METRICS")
print(metrics_df.to_string(index=False))

print("\n" + "=" * 70)
print("STAGE 4.14.5 COMPLETED")
print("=" * 70)
print("ROC figure:", roc_path)
print("Confusion matrix figure:", cm_path)
print("Metrics CSV:", csv_path)
