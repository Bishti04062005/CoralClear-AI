
from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ============================================================
# STAGE 4.10 — PAIRED STATISTICAL ANALYSIS
# E1 CLAHE vs E2 LAB vs E3 DCP
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = {
    "E1_CLAHE": {
        "directory": ROOT / "ml/experiments/E1_CLAHE",
        "threshold": 0.47,
    },
    "E2_LAB": {
        "directory": ROOT / "ml/experiments/E2_LAB",
        "threshold": 0.45,
    },
    "E3_DCP": {
        "directory": ROOT / "ml/experiments/E3_DCP",
        "threshold": 0.39,
    },
}

N_BOOTSTRAP = 10000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

OUTPUT_DIR = ROOT / "ml/experiments/Stage4_10_Statistical_Analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD SAVED TEST PREDICTIONS
# ============================================================

def load_experiment(name, config):

    directory = config["directory"]

    probability_path = directory / "test_probabilities.npy"
    labels_path = directory / "test_labels.npy"

    if not probability_path.exists():
        raise FileNotFoundError(
            f"Missing probabilities file for {name}:\n"
            f"{probability_path}"
        )

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing labels file for {name}:\n"
            f"{labels_path}"
        )

    probabilities = np.load(probability_path).ravel()
    labels = np.load(labels_path).ravel().astype(int)

    if len(probabilities) != len(labels):
        raise ValueError(f"Length mismatch in {name}")

    if not np.isfinite(probabilities).all():
        raise ValueError(f"Invalid probability values in {name}")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Unexpected labels in {name}")

    if not np.isin(labels, [0, 1]).any():
        raise ValueError(f"Invalid labels in {name}")

    predictions = (
        probabilities >= config["threshold"]
    ).astype(int)

    return {
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
        "threshold": config["threshold"],
    }


print("=" * 75)
print("STAGE 4.10 — PAIRED STATISTICAL ANALYSIS")
print("=" * 75)

results = {}

for name, config in EXPERIMENTS.items():

    results[name] = load_experiment(name, config)

    print(
        f"{name}: "
        f"{len(results[name]['labels'])} test samples | "
        f"threshold={results[name]['threshold']}"
    )


# ============================================================
# 2. VERIFY COMMON TEST LABELS
# ============================================================

reference_labels = results["E1_CLAHE"]["labels"]

for name, result in results.items():

    if len(result["labels"]) != len(reference_labels):
        raise ValueError(
            f"Different test sample count in {name}"
        )

    if not np.array_equal(
        result["labels"],
        reference_labels
    ):
        raise ValueError(
            f"Test labels/order mismatch in {name}. "
            "Do not compare until sample alignment is verified."
        )

y_true = reference_labels

if len(np.unique(y_true)) != 2:
    raise ValueError("Both classes must be present.")

print("\nCommon label arrays verified.")
print("Test samples:", len(y_true))
print("Healthy:", int(np.sum(y_true == 0)))
print("Bleached:", int(np.sum(y_true == 1)))


# IMPORTANT:
# Equal label arrays verify label consistency, but do not
# independently prove image-by-image ordering. The three
# prediction arrays must have been generated using the same
# deterministic test image order.


# ============================================================
# 3. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    labels,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            labels,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            labels,
            probabilities
        )
    }


# ============================================================
# 4. OBSERVED METRICS
# ============================================================

observed_metrics = {}

for name, result in results.items():

    observed_metrics[name] = calculate_metrics(
        y_true,
        result["probabilities"],
        result["threshold"]
    )

metrics_df = pd.DataFrame(
    observed_metrics
).T

metrics_df.to_csv(
    OUTPUT_DIR / "observed_metrics.csv"
)

print("\nOBSERVED TEST METRICS")
print(metrics_df.round(4))


# ============================================================
# 5. STRATIFIED PAIRED BOOTSTRAP
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

healthy_indices = np.where(y_true == 0)[0]
bleached_indices = np.where(y_true == 1)[0]

bootstrap_scores = {
    name: {
        metric: []
        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    }
    for name in EXPERIMENTS
}

bootstrap_differences = {}

pairs = [
    ("E1_CLAHE", "E2_LAB"),
    ("E1_CLAHE", "E3_DCP"),
    ("E2_LAB", "E3_DCP"),
]

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

for first, second in pairs:

    bootstrap_differences[
        (first, second)
    ] = {
        metric: []
        for metric in metric_names
    }


print(
    f"\nRunning {N_BOOTSTRAP:,} "
    "stratified paired bootstrap resamples..."
)

for iteration in range(N_BOOTSTRAP):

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

    # Same sampled test indices for all three models.
    sampled_indices = np.concatenate([
        sampled_healthy,
        sampled_bleached
    ])

    sampled_labels = y_true[sampled_indices]

    current_scores = {}

    for name, result in results.items():

        sampled_probabilities = (
            result["probabilities"][sampled_indices]
        )

        current_scores[name] = calculate_metrics(
            sampled_labels,
            sampled_probabilities,
            result["threshold"]
        )

        for metric in metric_names:

            bootstrap_scores[name][metric].append(
                current_scores[name][metric]
            )

    for first, second in pairs:

        for metric in metric_names:

            difference = (
                current_scores[first][metric]
                - current_scores[second][metric]
            )

            bootstrap_differences[
                (first, second)
            ][metric].append(difference)


# ============================================================
# 6. 95% BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

alpha = 1 - CONFIDENCE_LEVEL

ci_rows = []

for name in EXPERIMENTS:

    for metric in metric_names:

        values = np.asarray(
            bootstrap_scores[name][metric]
        )

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2]
        )

        ci_rows.append({
            "Experiment": name,
            "Metric": metric,
            "Observed": observed_metrics[name][metric],
            "CI_95_Lower": lower,
            "CI_95_Upper": upper,
        })


ci_df = pd.DataFrame(ci_rows)

ci_df.to_csv(
    OUTPUT_DIR / "bootstrap_confidence_intervals.csv",
    index=False
)

print("\n95% BOOTSTRAP CONFIDENCE INTERVALS")
print(ci_df.round(4).to_string(index=False))


# ============================================================
# 7. PAIRED BOOTSTRAP DIFFERENCES
# ============================================================

comparison_rows = []

for first, second in pairs:

    for metric in metric_names:

        observed_difference = (
            observed_metrics[first][metric]
            - observed_metrics[second][metric]
        )

        values = np.asarray(
            bootstrap_differences[
                (first, second)
            ][metric]
        )

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2]
        )

        # Centered bootstrap distribution for an
        # approximate two-sided test of difference = 0.
        centered_values = (
            values - observed_difference
        )

        p_value = (
            1 + np.sum(
                np.abs(centered_values)
                >= abs(observed_difference)
            )
        ) / (N_BOOTSTRAP + 1)

        comparison_rows.append({
            "Comparison": f"{first} vs {second}",
            "Metric": metric,
            "Difference_First_Minus_Second":
                observed_difference,
            "CI_95_Lower": lower,
            "CI_95_Upper": upper,
            "Bootstrap_P_Value": p_value,
        })


comparison_df = pd.DataFrame(comparison_rows)


# ============================================================
# 8. HOLM MULTIPLE-COMPARISON CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(p_values, dtype=float)

    count = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(count)

    running_max = 0.0

    for rank, index in enumerate(order):

        adjusted_value = (
            (count - rank) * p_values[index]
        )

        running_max = max(
            running_max,
            adjusted_value
        )

        adjusted[index] = min(
            running_max,
            1.0
        )

    return adjusted


comparison_df["Holm_Adjusted_P_Value"] = (
    comparison_df.groupby("Metric")[
        "Bootstrap_P_Value"
    ].transform(
        lambda values: holm_adjust(values.to_numpy())
    )
)

comparison_df["Significant_At_0.05"] = (
    comparison_df["Holm_Adjusted_P_Value"] < 0.05
)

comparison_df.to_csv(
    OUTPUT_DIR / "paired_bootstrap_comparisons.csv",
    index=False
)

print("\nPAIRED BOOTSTRAP COMPARISONS")
print(comparison_df.round(5).to_string(index=False))


# ============================================================
# 9. MCNEMAR'S EXACT TEST
# ============================================================

mcnemar_rows = []

for first, second in pairs:

    pred_first = results[first]["predictions"]
    pred_second = results[second]["predictions"]

    correct_first = (
        pred_first == y_true
    )

    correct_second = (
        pred_second == y_true
    )

    # First correct, second incorrect.
    first_only_correct = int(np.sum(
        correct_first & ~correct_second
    ))

    # Second correct, first incorrect.
    second_only_correct = int(np.sum(
        ~correct_first & correct_second
    ))

    discordant = (
        first_only_correct + second_only_correct
    )

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = binomtest(
            first_only_correct,
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    mcnemar_rows.append({
        "Comparison": f"{first} vs {second}",
        "First_Only_Correct": first_only_correct,
        "Second_Only_Correct": second_only_correct,
        "Discordant_Pairs": discordant,
        "McNemar_Exact_P_Value": p_value,
    })


mcnemar_df = pd.DataFrame(mcnemar_rows)

mcnemar_df["Holm_Adjusted_P_Value"] = holm_adjust(
    mcnemar_df["McNemar_Exact_P_Value"].to_numpy()
)

mcnemar_df["Significant_At_0.05"] = (
    mcnemar_df["Holm_Adjusted_P_Value"] < 0.05
)

mcnemar_df.to_csv(
    OUTPUT_DIR / "mcnemar_exact_tests.csv",
    index=False
)

print("\nMCNEMAR EXACT TESTS")
print(mcnemar_df.round(5).to_string(index=False))


# ============================================================
# 10. SAVE SUMMARY JSON
# ============================================================

summary = {
    "analysis": "E1 E2 E3 paired statistical comparison",
    "test_samples": int(len(y_true)),
    "healthy_samples": int(np.sum(y_true == 0)),
    "bleached_samples": int(np.sum(y_true == 1)),
    "bootstrap_resamples": N_BOOTSTRAP,
    "random_seed": RANDOM_SEED,
    "confidence_level": CONFIDENCE_LEVEL,
    "thresholds": {
        name: config["threshold"]
        for name, config in EXPERIMENTS.items()
    },
    "observed_metrics": {
        name: {
            metric: float(value)
            for metric, value in values.items()
        }
        for name, values in observed_metrics.items()
    }
}

with open(
    OUTPUT_DIR / "statistical_analysis_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


print("\n" + "=" * 75)
print("STATISTICAL ANALYSIS COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("1. observed_metrics.csv")
print("2. bootstrap_confidence_intervals.csv")
print("3. paired_bootstrap_comparisons.csv")
print("4. mcnemar_exact_tests.csv")
print("5. statistical_analysis_summary.json")
