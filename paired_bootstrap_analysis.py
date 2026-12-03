
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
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

REFERENCE_MODEL = "A1"

COMPARISON_MODELS = [
    "Stage 1",
    "Stage 2",
    "A2",
    "E1 - CLAHE",
    "E2 - LAB",
    "E3 - DCP"
]

METRICS = [
    "accuracy",
    "f1_score",
    "roc_auc"
]

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading saved per-image predictions...")

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "filename",
    "model",
    "true_label",
    "bleaching_probability",
    "threshold"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing columns: "
        f"{required_columns - set(df.columns)}"
    )

label_map = {
    "healthy": 0,
    "bleached": 1
}

df["true_label"] = (
    df["true_label"].str.lower().map(label_map)
)

if df["true_label"].isna().any():
    raise ValueError("Invalid labels found.")

if df.duplicated(["filename", "model"]).any():
    raise ValueError(
        "Duplicate filename/model prediction records found."
    )

# --------------------------------------------------
# ALIGN ALL MODELS BY IMAGE
# --------------------------------------------------

metadata = (
    df[["filename", "true_label"]]
    .drop_duplicates()
    .set_index("filename")
)

if metadata.index.duplicated().any():
    raise ValueError(
        "An image has inconsistent ground-truth labels."
    )

probability_table = df.pivot(
    index="filename",
    columns="model",
    values="bleaching_probability"
)

threshold_table = df[
    ["model", "threshold"]
].drop_duplicates().set_index("model")["threshold"]

required_models = [
    REFERENCE_MODEL
] + COMPARISON_MODELS

for model in required_models:
    if model not in probability_table.columns:
        raise ValueError(f"Missing model: {model}")

    if model not in threshold_table.index:
        raise ValueError(f"Missing threshold: {model}")

probability_table = probability_table[
    required_models
]

if probability_table.isna().any().any():
    raise ValueError(
        "Missing predictions detected for one or more images."
    )

if len(probability_table) != 1169:
    raise ValueError(
        f"Expected 1169 unique images, "
        f"found {len(probability_table)}"
    )

metadata = metadata.loc[probability_table.index]

y = metadata["true_label"].to_numpy(dtype=int)

probabilities = probability_table.to_numpy(
    dtype=float
)

thresholds = np.array([
    float(threshold_table[model])
    for model in required_models
])

print("Unique images:", len(y))
print("Models aligned:", len(required_models))
print("Healthy:", int((y == 0).sum()))
print("Bleached:", int((y == 1).sum()))

# --------------------------------------------------
# METRIC FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, probs, threshold):

    predictions = (
        probs >= threshold
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probs
        )
    }


# --------------------------------------------------
# OBSERVED PAIRED DIFFERENCES
# --------------------------------------------------

reference_index = required_models.index(
    REFERENCE_MODEL
)

observed_results = []

for comparison_model in COMPARISON_MODELS:

    comparison_index = required_models.index(
        comparison_model
    )

    reference_metrics = calculate_metrics(
        y,
        probabilities[:, reference_index],
        thresholds[reference_index]
    )

    comparison_metrics = calculate_metrics(
        y,
        probabilities[:, comparison_index],
        thresholds[comparison_index]
    )

    for metric in METRICS:

        difference = (
            reference_metrics[metric]
            - comparison_metrics[metric]
        )

        observed_results.append({
            "comparison_model": comparison_model,
            "metric": metric,
            "A1_value": reference_metrics[metric],
            "comparison_value": comparison_metrics[metric],
            "difference_A1_minus_comparison": difference
        })

# --------------------------------------------------
# PAIRED STRATIFIED BOOTSTRAP
# --------------------------------------------------

print("\nStarting paired bootstrap analysis...")

rng = np.random.default_rng(RANDOM_SEED)

healthy_indices = np.where(y == 0)[0]
bleached_indices = np.where(y == 1)[0]

bootstrap_differences = {
    (model, metric): []
    for model in COMPARISON_MODELS
    for metric in METRICS
}

for iteration in range(N_BOOTSTRAPS):

    # Same sampled images for every model.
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

    reference_probs = probabilities[
        sampled_indices,
        reference_index
    ]

    reference_metrics = calculate_metrics(
        y_sample,
        reference_probs,
        thresholds[reference_index]
    )

    for comparison_model in COMPARISON_MODELS:

        comparison_index = required_models.index(
            comparison_model
        )

        comparison_probs = probabilities[
            sampled_indices,
            comparison_index
        ]

        comparison_metrics = calculate_metrics(
            y_sample,
            comparison_probs,
            thresholds[comparison_index]
        )

        for metric in METRICS:

            difference = (
                reference_metrics[metric]
                - comparison_metrics[metric]
            )

            bootstrap_differences[
                (comparison_model, metric)
            ].append(difference)

    if (iteration + 1) % 500 == 0:
        print(
            f"Completed {iteration + 1}/"
            f"{N_BOOTSTRAPS} resamples"
        )

# --------------------------------------------------
# CONFIDENCE INTERVALS
# --------------------------------------------------

observed_df = pd.DataFrame(observed_results)

final_rows = []

for _, row in observed_df.iterrows():

    model = row["comparison_model"]
    metric = row["metric"]

    values = np.asarray(
        bootstrap_differences[(model, metric)]
    )

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)

    excludes_zero = (
        lower > 0 or upper < 0
    )

    final_rows.append({
        **row.to_dict(),
        "ci_95_lower": lower,
        "ci_95_upper": upper,
        "ci_excludes_zero": excludes_zero,
        "bootstrap_resamples": N_BOOTSTRAPS,
        "random_seed": RANDOM_SEED
    })

results_df = pd.DataFrame(final_rows)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_file = (
    OUTPUT_DIR
    / "paired_bootstrap_A1_comparisons.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 85)
print("PAIRED BOOTSTRAP COMPARISON: A1 VS OTHER MODELS")
print("=" * 85)

for _, row in results_df.iterrows():

    print(
        f"\nA1 vs {row['comparison_model']} | "
        f"{row['metric']}"
    )

    print(
        f"Difference: "
        f"{row['difference_A1_minus_comparison']:.4f}"
    )

    print(
        f"95% CI: "
        f"[{row['ci_95_lower']:.4f}, "
        f"{row['ci_95_upper']:.4f}]"
    )

    print(
        "CI excludes zero:",
        row["ci_excludes_zero"]
    )

print("\nSaved:", output_file)
print("Original thresholds preserved.")
print("No model retraining or tuning performed.")
