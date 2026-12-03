import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# STAGE 4.5.4.5 — SOURCE-LEVEL GENERALIZATION ANALYSIS
# ============================================================

MODEL_DIR = Path("ml/models")
EXTERNAL_DIR = Path("ml/external_data/total_dataset")

THRESHOLD = 0.35


print("=" * 80)
print("STAGE 4.5.4.5 — SOURCE-LEVEL ANALYSIS")
print("=" * 80)


# ============================================================
# LOAD MODEL OUTPUTS
# ============================================================

probs = np.load(
    MODEL_DIR / "stage4_5_3_external_probabilities.npy"
)

labels = np.load(
    MODEL_DIR / "stage4_5_3_external_labels.npy"
)

predictions = (
    probs >= THRESHOLD
).astype(int)


# ============================================================
# FIND EVALUATED IMAGES
# ============================================================

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


image_paths = sorted(
    [
        p for p in EXTERNAL_DIR.rglob("*")
        if p.suffix.lower() in image_extensions
        and not p.name.lower().startswith("dead_")
    ]
)


if len(image_paths) != len(labels):

    raise RuntimeError(
        f"Mismatch: {len(image_paths)} images "
        f"but {len(labels)} labels"
    )


# ============================================================
# EXTRACT SOURCE
# ============================================================

rows = []


for path, label, probability, prediction in zip(
    image_paths,
    labels,
    probs,
    predictions
):

    name = path.stem.lower()

    parts = name.split("_")


    # Example:
    # healthy_hbd_703
    # unhealthy_bu_167

    if len(parts) >= 3:

        class_name = parts[0]
        source = parts[1]

    else:

        class_name = "unknown"
        source = "unknown"


    rows.append({

        "filename": path.name,

        "true_label": int(label),

        "prediction": int(prediction),

        "probability": float(probability),

        "source": source,

        "class_name": class_name

    })


df = pd.DataFrame(rows)


# ============================================================
# SOURCE COUNTS
# ============================================================

print("\n" + "=" * 80)
print("SOURCE DISTRIBUTION")
print("=" * 80)

source_counts = (
    df.groupby(
        ["source", "class_name"]
    )
    .size()
    .unstack(fill_value=0)
)

print(source_counts)


# ============================================================
# METRICS PER SOURCE
# ============================================================

results = []


for source, group in df.groupby("source"):

    y_true = group["true_label"].values
    y_pred = group["prediction"].values
    y_prob = group["probability"].values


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


    # AUC requires both classes
    if len(np.unique(y_true)) == 2:

        auc = roc_auc_score(
            y_true,
            y_prob
        )

    else:

        auc = np.nan


    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )


    tn, fp, fn, tp = cm.ravel()


    results.append({

        "Source": source,

        "N": len(group),

        "Healthy": int(
            (y_true == 0).sum()
        ),

        "Unhealthy": int(
            (y_true == 1).sum()
        ),

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "ROC-AUC": auc,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp

    })


results_df = pd.DataFrame(results)


# ============================================================
# PRINT
# ============================================================

print("\n" + "=" * 80)
print("SOURCE-LEVEL PERFORMANCE")
print("=" * 80)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format
        }
    )
)


# ============================================================
# SAVE
# ============================================================

output_file = (
    MODEL_DIR /
    "stage4_5_4_source_level_analysis.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print(
    f"\nSaved: {output_file}"
)


# ============================================================
# SOURCE ERROR RATES
# ============================================================

results_df["FPR"] = (
    results_df["FP"] /
    (
        results_df["FP"] +
        results_df["TN"]
    )
)

results_df["FNR"] = (
    results_df["FN"] /
    (
        results_df["FN"] +
        results_df["TP"]
    )
)


print("\n" + "=" * 80)
print("SOURCE ERROR RATES")
print("=" * 80)

print(
    results_df[
        [
            "Source",
            "FPR",
            "FNR"
        ]
    ].to_string(
        index=False,
        formatters={
            "FPR": "{:.4f}".format,
            "FNR": "{:.4f}".format
        }
    )
)