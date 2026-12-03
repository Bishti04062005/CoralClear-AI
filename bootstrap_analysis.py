
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT
    / "ml/external_validation/results/"
    / "external_per_image_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "ml/external_validation/results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

METRICS = [
    "accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "f1_score",
    "roc_auc"
]

# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

print("Loading saved external predictions...")

df = pd.read_csv(INPUT_FILE)

required = {
    "model",
    "source",
    "true_label",
    "bleaching_probability",
    "threshold"
}

if not required.issubset(df.columns):
    raise ValueError(
        f"Missing columns: {required - set(df.columns)}"
    )

label_map = {
    "healthy": 0,
    "bleached": 1
}

df["true_label"] = (
    df["true_label"].str.lower().map(label_map)
)

if df["true_label"].isna().any():
    raise ValueError("Invalid ground-truth labels found.")

print("Prediction records:", len(df))
print("Models:", df["model"].nunique())

# --------------------------------------------------
# METRIC FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else np.nan
    )

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "recall_sensitivity": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        )
    }


# --------------------------------------------------
# STRATIFIED BOOTSTRAP
# --------------------------------------------------

def bootstrap_confidence_intervals(
    subset,
    model_name,
    source_name,
    rng
):

    y = subset["true_label"].to_numpy(
        dtype=int
    )

    probabilities = subset[
        "bleaching_probability"
    ].to_numpy(dtype=float)

    thresholds = subset["threshold"].unique()

    if len(thresholds) != 1:
        raise ValueError(
            f"Inconsistent thresholds for {model_name}"
        )

    threshold = float(thresholds[0])

    healthy_indices = np.where(y == 0)[0]
    bleached_indices = np.where(y == 1)[0]

    if len(healthy_indices) == 0 or len(bleached_indices) == 0:
        raise ValueError(
            f"Both classes are required: {source_name}"
        )

    # Original observed metrics
    observed = calculate_metrics(
        y, probabilities, threshold
    )

    bootstrap_values = {
        metric: [] for metric in METRICS
    }

    for iteration in range(N_BOOTSTRAPS):

        # Resample each class separately.
        sampled_healthy = rng.choice(
            healthy_indices,
            size=len(healthy_indices),
            replace=True
        )

        sampled_bleached = rng.choice(
            bleached_indices,
            size=len(bleached_indices),
            replace=True
        )

        sampled_indices = np.concatenate([
            sampled_healthy,
            sampled_bleached
        ])

        rng.shuffle(sampled_indices)

        y_sample = y[sampled_indices]

        p_sample = probabilities[
            sampled_indices
        ]

        result = calculate_metrics(
            y_sample,
            p_sample,
            threshold
        )

        for metric in METRICS:
            bootstrap_values[metric].append(
                result[metric]
            )

    alpha = 1.0 - CONFIDENCE_LEVEL

    rows = []

    for metric in METRICS:

        values = np.asarray(
            bootstrap_values[metric],
            dtype=float
        )

        lower = np.percentile(
            values,
            100 * alpha / 2
        )

        upper = np.percentile(
            values,
            100 * (1 - alpha / 2)
        )

        rows.append({
            "model": model_name,
            "source": source_name,
            "samples": len(subset),
            "threshold": threshold,
            "metric": metric,
            "observed_value": observed[metric],
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "bootstrap_resamples": N_BOOTSTRAPS,
            "random_seed": RANDOM_SEED
        })

    return rows


# --------------------------------------------------
# RUN ALL MODELS AND SUBSETS
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

all_results = []

source_groups = {
    "Overall": None,
    "BU": "BU",
    "HBD": "HBD"
}

models = sorted(df["model"].unique())

for model_name in models:

    model_df = df[
        df["model"] == model_name
    ]

    for source_name, source_filter in source_groups.items():

        if source_filter is None:
            subset = model_df.copy()
        else:
            subset = model_df[
                model_df["source"] == source_filter
            ].copy()

        print(
            f"Bootstrapping {model_name} | "
            f"{source_name} | n={len(subset)}"
        )

        rows = bootstrap_confidence_intervals(
            subset,
            model_name,
            source_name,
            rng
        )

        all_results.extend(rows)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

output_file = (
    OUTPUT_DIR
    / "external_bootstrap_confidence_intervals.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# DISPLAY OVERALL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 75)
print("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS COMPLETED")
print("=" * 75)

overall = results_df[
    results_df["source"] == "Overall"
]

for model_name in models:

    print(f"\n{model_name}")

    model_results = overall[
        overall["model"] == model_name
    ]

    for _, row in model_results.iterrows():

        print(
            f"{row['metric']:22s} "
            f"{row['observed_value']:.4f} "
            f"[{row['ci_95_lower']:.4f}, "
            f"{row['ci_95_upper']:.4f}]"
        )

print("\nSaved:", output_file)
print("Bootstrap resamples:", N_BOOTSTRAPS)
print("Random seed:", RANDOM_SEED)
print("Confidence level: 95%")
print("Thresholds and predictions were unchanged.")
