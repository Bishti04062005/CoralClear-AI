
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from scipy.stats import binomtest

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path("ml/models")
OUT = Path("ml/experiments/Stage4_12_Training_Statistical_Comparison")
OUT.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 10_000
N_PERMUTATIONS = 50_000
SEED_BOOTSTRAP = 412
SEED_PERMUTATION = 413

models = {
    "Stage 2": {
        "labels": "stage2_test_labels.npy",
        "probabilities": "stage2_test_probabilities.npy",
        "predictions": "stage2_test_predictions.npy",
        "threshold": 0.35,
    },
    "A1": {
        "labels": "stage4_6_no_augmentation_test_labels.npy",
        "probabilities": "stage4_6_no_augmentation_test_probabilities.npy",
        "predictions": "stage4_6_no_augmentation_test_predictions.npy",
        "threshold": 0.58,
    },
    "A2": {
        "labels": "stage4_6_A2_test_labels.npy",
        "probabilities": "stage4_6_A2_test_probabilities.npy",
        "predictions": "stage4_6_A2_test_predictions.npy",
        "threshold": 0.51,
    },
}

pairs = [
    ("Stage 2", "A1"),
    ("Stage 2", "A2"),
    ("A1", "A2"),
]

# --------------------------------------------------
# Load and validate arrays
# --------------------------------------------------

data = {}

for name, cfg in models.items():
    y = np.load(ROOT / cfg["labels"]).astype(int)
    prob = np.load(ROOT / cfg["probabilities"]).astype(float)
    pred = np.load(ROOT / cfg["predictions"]).astype(int)

    if not (len(y) == len(prob) == len(pred)):
        raise ValueError(f"{name}: array lengths do not match.")

    if not np.isfinite(prob).all():
        raise ValueError(f"{name}: non-finite probabilities found.")

    if not np.array_equal(pred, (prob >= cfg["threshold"]).astype(int)):
        raise ValueError(f"{name}: threshold consistency check failed.")

    data[name] = {"y": y, "prob": prob, "pred": pred}

reference_y = data["Stage 2"]["y"]

for name in models:
    if not np.array_equal(reference_y, data[name]["y"]):
        raise ValueError(f"Label alignment failed for {name}.")

y = reference_y
n = len(y)

print("\n========== TRAINING MODEL STATISTICAL ANALYSIS ==========")
print("Test samples:", n)
print("Healthy:", int(np.sum(y == 0)))
print("Bleached:", int(np.sum(y == 1)))
print("Bootstrap resamples:", N_BOOTSTRAP)
print("Permutation resamples:", N_PERMUTATIONS)

# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def calculate_metrics(y_true, pred, prob):
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(
            y_true, pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, prob),
    }


observed_rows = []

for name, values in data.items():
    metrics = calculate_metrics(y, values["pred"], values["prob"])

    row = {
        "model": name,
        "threshold": models[name]["threshold"],
        "n_test": n,
        **metrics,
    }
    observed_rows.append(row)

observed_df = pd.DataFrame(observed_rows)
observed_df.to_csv(OUT / "observed_metrics.csv", index=False)

print("\n========== OBSERVED TEST METRICS ==========")
print(observed_df.to_string(index=False))

# --------------------------------------------------
# Paired stratified bootstrap confidence intervals
# Difference = first model minus second model
# --------------------------------------------------

rng_boot = np.random.default_rng(SEED_BOOTSTRAP)

class_0 = np.where(y == 0)[0]
class_1 = np.where(y == 1)[0]

bootstrap_rows = []

for first, second in pairs:
    a = data[first]
    b = data[second]

    differences = {
        metric: np.empty(N_BOOTSTRAP)
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]
    }

    for i in range(N_BOOTSTRAP):
        sample = np.concatenate([
            rng_boot.choice(class_0, size=len(class_0), replace=True),
            rng_boot.choice(class_1, size=len(class_1), replace=True),
        ])

        ma = calculate_metrics(
            y[sample], a["pred"][sample], a["prob"][sample]
        )
        mb = calculate_metrics(
            y[sample], b["pred"][sample], b["prob"][sample]
        )

        for metric in differences:
            differences[metric][i] = ma[metric] - mb[metric]

    for metric, values in differences.items():
        bootstrap_rows.append({
            "comparison": f"{first} - {second}",
            "metric": metric,
            "difference_first_minus_second": float(np.mean(values)),
            "ci_2.5": float(np.percentile(values, 2.5)),
            "ci_97.5": float(np.percentile(values, 97.5)),
            "bootstrap_resamples": N_BOOTSTRAP,
        })

bootstrap_df = pd.DataFrame(bootstrap_rows)
bootstrap_df.to_csv(
    OUT / "paired_bootstrap_difference_confidence_intervals.csv",
    index=False,
)

# --------------------------------------------------
# Paired permutation tests
# Independently swap model outputs within each image
# --------------------------------------------------

def permutation_test(y, a, b, metric, rng):
    observed_a = calculate_metrics(y, a["pred"], a["prob"])[metric]
    observed_b = calculate_metrics(y, b["pred"], b["prob"])[metric]
    observed_diff = observed_a - observed_b

    exceedances = 0

    for _ in range(N_PERMUTATIONS):
        swap = rng.random(len(y)) < 0.5

        pred_a = np.where(swap, b["pred"], a["pred"])
        pred_b = np.where(swap, a["pred"], b["pred"])

        prob_a = np.where(swap, b["prob"], a["prob"])
        prob_b = np.where(swap, a["prob"], b["prob"])

        if metric == "accuracy":
            score_a = accuracy_score(y, pred_a)
            score_b = accuracy_score(y, pred_b)
        elif metric == "precision":
            score_a = precision_score(y, pred_a, zero_division=0)
            score_b = precision_score(y, pred_b, zero_division=0)
        elif metric == "recall":
            score_a = recall_score(y, pred_a, zero_division=0)
            score_b = recall_score(y, pred_b, zero_division=0)
        elif metric == "f1":
            score_a = f1_score(y, pred_a, zero_division=0)
            score_b = f1_score(y, pred_b, zero_division=0)
        else:
            score_a = roc_auc_score(y, prob_a)
            score_b = roc_auc_score(y, prob_b)

        permuted_diff = score_a - score_b

        if abs(permuted_diff) >= abs(observed_diff) - 1e-12:
            exceedances += 1

    p_value = (exceedances + 1) / (N_PERMUTATIONS + 1)

    return observed_diff, p_value


permutation_rows = []
rng_perm = np.random.default_rng(SEED_PERMUTATION)

for first, second in pairs:
    print(f"\nRunning permutation tests: {first} vs {second}")

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        difference, p_value = permutation_test(
            y, data[first], data[second], metric, rng_perm
        )

        permutation_rows.append({
            "comparison": f"{first} - {second}",
            "metric": metric,
            "difference_first_minus_second": difference,
            "p_raw": p_value,
        })

permutation_df = pd.DataFrame(permutation_rows)

# --------------------------------------------------
# Holm multiple-comparison correction
# --------------------------------------------------

def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0

    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max

    return adjusted


# Primary exploratory endpoint: recall, three comparisons
primary_mask = permutation_df["metric"] == "recall"
permutation_df.loc[primary_mask, "p_holm"] = holm_adjust(
    permutation_df.loc[primary_mask, "p_raw"].values
)
permutation_df.loc[primary_mask, "correction_family"] = (
    "Primary exploratory recall family (3 tests)"
)

# Secondary family: accuracy, precision, F1, ROC-AUC
secondary_mask = permutation_df["metric"] != "recall"
permutation_df.loc[secondary_mask, "p_holm"] = holm_adjust(
    permutation_df.loc[secondary_mask, "p_raw"].values
)
permutation_df.loc[secondary_mask, "correction_family"] = (
    "Secondary metrics family (12 tests)"
)

permutation_df["significant_holm_0.05"] = (
    permutation_df["p_holm"] < 0.05
)

permutation_df.to_csv(
    OUT / "paired_permutation_tests.csv",
    index=False,
)

# --------------------------------------------------
# Exact McNemar tests
# --------------------------------------------------

mcnemar_rows = []

for first, second in pairs:
    pred_a = data[first]["pred"]
    pred_b = data[second]["pred"]

    correct_a = pred_a == y
    correct_b = pred_b == y

    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    discordant = a_only + b_only

    p_value = (
        binomtest(a_only, discordant, 0.5).pvalue
        if discordant > 0 else 1.0
    )

    mcnemar_rows.append({
        "comparison": f"{first} - {second}",
        "first_only_correct": a_only,
        "second_only_correct": b_only,
        "discordant_pairs": discordant,
        "p_raw": p_value,
    })

mcnemar_df = pd.DataFrame(mcnemar_rows)
mcnemar_df["p_holm"] = holm_adjust(mcnemar_df["p_raw"].values)
mcnemar_df["significant_holm_0.05"] = mcnemar_df["p_holm"] < 0.05

mcnemar_df.to_csv(OUT / "mcnemar_exact_tests.csv", index=False)

# --------------------------------------------------
# Save summary
# --------------------------------------------------

summary = {
    "analysis": "Stage 4.12 training model comparison",
    "test_samples": int(n),
    "healthy_samples": int(np.sum(y == 0)),
    "bleached_samples": int(np.sum(y == 1)),
    "thresholds": {
        name: cfg["threshold"] for name, cfg in models.items()
    },
    "bootstrap_resamples": N_BOOTSTRAP,
    "permutation_resamples": N_PERMUTATIONS,
    "bootstrap_seed": SEED_BOOTSTRAP,
    "permutation_seed": SEED_PERMUTATION,
    "primary_endpoint": (
        "Recall; exploratory/post-hoc, not preregistered"
    ),
    "permutation_method": (
        "Paired Monte Carlo permutation by independently swapping "
        "model outputs within each test image"
    ),
    "bootstrap_method": (
        "Stratified paired bootstrap; 95% percentile confidence intervals"
    ),
    "multiple_testing": (
        "Holm correction separately for primary recall, "
        "secondary metrics, and McNemar tests"
    ),
}

with open(OUT / "stage4_12_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n========== PAIRED PERMUTATION RESULTS ==========")
print(permutation_df.to_string(index=False))

print("\n========== MCNEMAR RESULTS ==========")
print(mcnemar_df.to_string(index=False))

print("\n========== BOOTSTRAP DIFFERENCE CIs ==========")
print(bootstrap_df.to_string(index=False))

print("\nSaved all outputs to:", OUT)
print("\n========== STAGE 4.12 ANALYSIS COMPLETE ==========")
