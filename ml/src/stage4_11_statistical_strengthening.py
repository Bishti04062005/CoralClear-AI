from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {
    "E1_CLAHE": {"directory": ROOT / "ml/experiments/E1_CLAHE", "probability_column": "predicted_probability", "threshold": 0.47},
    "E2_LAB": {"directory": ROOT / "ml/experiments/E2_LAB", "probability_column": "bleaching_probability", "threshold": 0.45},
    "E3_DCP": {"directory": ROOT / "ml/experiments/E3_DCP", "probability_column": "bleaching_probability", "threshold": 0.39},
}
N_BOOTSTRAP = 10000
N_PERMUTATIONS = 50000
SEED = 411
ALPHA = 0.05
OUT = ROOT / "ml/experiments/Stage4_11_Statistical_Strengthening"
OUT.mkdir(parents=True, exist_ok=True)
PAIRS = [("E1_CLAHE", "E2_LAB"), ("E1_CLAHE", "E3_DCP"), ("E2_LAB", "E3_DCP")]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def predictions(p, threshold):
    return (p >= threshold).astype(np.int8)


def binary_metrics(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    acc = (tp + tn) / len(y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def metrics(y, p, threshold):
    result = binary_metrics(y, predictions(p, threshold))
    result["roc_auc"] = float(roc_auc_score(y, p))
    return result


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def path_key(value):
    # Match generated image paths independent of drive/root separators.
    parts = str(value).replace("/", "\\").strip().split("\\")
    return "\\\\".join(parts[-2:]).casefold()


def load_data(name, cfg):
    d = cfg["directory"]
    frame = pd.read_csv(d / "test_predictions.csv")
    manifest = pd.read_csv(d / "manifest.csv")

    source_column = "original_path" if name == "E1_CLAHE" else "source_path"
    output_column = "enhanced_path" if name == "E1_CLAHE" else "output_path"

    test_manifest = manifest[manifest["split"].astype(str).str.lower() == "test"]
    output_to_source = {}
    for _, row in test_manifest.iterrows():
        key = path_key(row[output_column])
        if key in output_to_source:
            raise ValueError(f"{name}: duplicate output path in test manifest: {key}")
        output_to_source[key] = str(row[source_column]).replace("/", "\\").strip().casefold()

    csv_source_paths = []
    for image_path in frame["image_path"].astype(str):
        key = path_key(image_path)
        if key not in output_to_source:
            raise ValueError(f"{name}: prediction image missing from manifest: {image_path}")
        csv_source_paths.append(output_to_source[key])

    if len(test_manifest) != 1565:
        raise ValueError(f"{name}: expected 1565 test manifest rows, got {len(test_manifest)}")

    p_csv = frame[cfg["probability_column"]].to_numpy(float)
    y_csv = frame["actual_label"].to_numpy(int)
    p_npy = np.load(d / "test_probabilities.npy").ravel().astype(float)
    y_npy = np.load(d / "test_labels.npy").ravel().astype(int)
    if len(frame) != 1565 or not np.allclose(p_csv, p_npy, rtol=1e-5, atol=1e-6):
        raise ValueError(f"{name}: CSV/NumPy probabilities or row count mismatch")
    if not np.array_equal(y_csv, y_npy):
        raise ValueError(f"{name}: CSV/NumPy labels mismatch")
    if not np.isfinite(p_csv).all() or np.any((p_csv < 0) | (p_csv > 1)):
        raise ValueError(f"{name}: invalid probabilities")
    pred = predictions(p_csv, cfg["threshold"])
    if "predicted_label" in frame and not np.array_equal(pred, frame["predicted_label"].to_numpy(int)):
        raise ValueError(f"{name}: predicted labels mismatch")
    return {"y": y_csv, "p": p_csv, "pred": pred, "source_paths": csv_source_paths, "threshold": cfg["threshold"]}


print("=" * 72)
print("STAGE 4.11 - STATISTICAL METHODOLOGY STRENGTHENING")
print("=" * 72)
data = {name: load_data(name, cfg) for name, cfg in EXPERIMENTS.items()}
ref = data["E1_CLAHE"]
y = ref["y"]
for name, r in data.items():
    if not np.array_equal(r["y"], y) or r["source_paths"] != ref["source_paths"]:
        raise ValueError(f"{name}: original source-image order/labels do not match")
print("Verified 1,565 original source-image paths, labels, and CSV/NumPy arrays.")
print("Healthy:", int(np.sum(y == 0)), "| Bleached:", int(np.sum(y == 1)))

observed = {name: metrics(y, r["p"], r["threshold"]) for name, r in data.items()}
pd.DataFrame(observed).T.rename_axis("Experiment").to_csv(OUT / "observed_metrics.csv")
print("\nObserved metrics:")
print(pd.DataFrame(observed).T.round(5).to_string())

# Stratified paired bootstrap confidence intervals for differences.
rng = np.random.default_rng(SEED)
idx0, idx1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
boot = {pair: {m: np.empty(N_BOOTSTRAP) for m in METRICS} for pair in PAIRS}
print(f"\nBootstrap: {N_BOOTSTRAP:,} resamples")
for b in range(N_BOOTSTRAP):
    ix = np.concatenate([rng.choice(idx0, len(idx0), replace=True), rng.choice(idx1, len(idx1), replace=True)])
    yb = y[ix]
    scores = {n: metrics(yb, r["p"][ix], r["threshold"]) for n, r in data.items()}
    for a, c in PAIRS:
        for m in METRICS:
            boot[(a, c)][m][b] = scores[a][m] - scores[c][m]
    if (b + 1) % 2000 == 0:
        print(f"  {b + 1:,}/{N_BOOTSTRAP:,}")

ci_rows = []
for a, c in PAIRS:
    for m in METRICS:
        vals = boot[(a, c)][m]
        ci_rows.append({
            "Comparison": f"{a} vs {c}", "Metric": m,
            "Observed_Difference_First_Minus_Second": observed[a][m] - observed[c][m],
            "CI_95_Lower": np.quantile(vals, 0.025), "CI_95_Upper": np.quantile(vals, 0.975),
            "Bootstrap_Resamples": N_BOOTSTRAP,
        })
ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(OUT / "paired_bootstrap_difference_confidence_intervals.csv", index=False)

# Paired randomization test: swap model assignments independently within each
# matched image. Ground-truth labels remain fixed.
def perm_test(y, x1, x2, metric, rng):
    if metric == "roc_auc":
        obs = roc_auc_score(y, x1) - roc_auc_score(y, x2)
    else:
        obs = binary_metrics(y, x1)[metric] - binary_metrics(y, x2)[metric]
    exceed = 0
    for _ in range(N_PERMUTATIONS):
        swap = rng.integers(0, 2, len(y), dtype=np.int8).astype(bool)
        q1 = np.where(swap, x2, x1)
        q2 = np.where(swap, x1, x2)
        if metric == "roc_auc":
            diff = roc_auc_score(y, q1) - roc_auc_score(y, q2)
        else:
            diff = binary_metrics(y, q1)[metric] - binary_metrics(y, q2)[metric]
        if abs(diff) >= abs(obs) - 1e-15:
            exceed += 1
    return obs, (exceed + 1) / (N_PERMUTATIONS + 1), exceed

prng = np.random.default_rng(SEED + 1)
perm_rows = []
print(f"\nPaired permutations: {N_PERMUTATIONS:,} per pair/metric")
for a, c in PAIRS:
    for m in METRICS:
        if m == "roc_auc":
            x1, x2 = data[a]["p"], data[c]["p"]
        else:
            x1, x2 = data[a]["pred"], data[c]["pred"]
        diff, pval, exceed = perm_test(y, x1, x2, m, prng)
        perm_rows.append({
            "Comparison": f"{a} vs {c}", "Metric": m,
            "Difference_First_Minus_Second": diff, "Permutation_P_Value": pval,
            "Permutation_Exceedances": exceed, "Number_of_Permutations": N_PERMUTATIONS,
        })
        print(f"{a} vs {c} | {m}: difference={diff:.5f}, p={pval:.6f}")

perm_df = pd.DataFrame(perm_rows)
is_recall = perm_df["Metric"].eq("recall")
perm_df["Testing_Family"] = np.where(is_recall, "Primary_recall_3_tests", "Secondary_12_tests")
perm_df["Holm_Adjusted_P_Value"] = np.nan
perm_df.loc[is_recall, "Holm_Adjusted_P_Value"] = holm(perm_df.loc[is_recall, "Permutation_P_Value"])
perm_df.loc[~is_recall, "Holm_Adjusted_P_Value"] = holm(perm_df.loc[~is_recall, "Permutation_P_Value"])
perm_df["Significant_At_0.05"] = perm_df["Holm_Adjusted_P_Value"] < ALPHA
perm_df.to_csv(OUT / "paired_permutation_tests.csv", index=False)

# Exact McNemar tests, Holm-corrected over the three pairwise comparisons.
mc_rows = []
for a, c in PAIRS:
    ca = data[a]["pred"] == y
    cc = data[c]["pred"] == y
    a_only = int(np.sum(ca & ~cc))
    c_only = int(np.sum(~ca & cc))
    discordant = a_only + c_only
    pval = 1.0 if discordant == 0 else binomtest(a_only, discordant, p=0.5).pvalue
    mc_rows.append({"Comparison": f"{a} vs {c}", "First_Only_Correct": a_only,
                    "Second_Only_Correct": c_only, "Discordant_Pairs": discordant,
                    "McNemar_Exact_P_Value": pval})
mc_df = pd.DataFrame(mc_rows)
mc_df["Holm_Adjusted_P_Value"] = holm(mc_df["McNemar_Exact_P_Value"])
mc_df["Significant_At_0.05"] = mc_df["Holm_Adjusted_P_Value"] < ALPHA
mc_df.to_csv(OUT / "mcnemar_exact_tests.csv", index=False)

summary = {
    "analysis": "Stage 4.11 paired permutation and bootstrap strengthening",
    "test_samples": int(len(y)), "healthy_samples": int(np.sum(y == 0)),
    "bleached_samples": int(np.sum(y == 1)), "image_path_order_verified": True,
    "csv_numpy_match_verified": True, "bootstrap_resamples": N_BOOTSTRAP,
    "permutations_per_pair_per_metric": N_PERMUTATIONS, "random_seed": SEED,
    "confidence_level": 0.95, "primary_endpoint": "bleached_coral_recall",
    "primary_family": "three pairwise recall tests, Holm corrected",
    "secondary_family": "accuracy, precision, F1 and ROC-AUC; 12 tests, Holm corrected",
    "mcnemar_family": "three pairwise exact tests, Holm corrected",
    "thresholds": {n: c["threshold"] for n, c in EXPERIMENTS.items()},
    "observed_metrics": observed,
}
(OUT / "stage4_11_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
report = """STAGE 4.11 STATISTICAL METHODOLOGY
- 1,565 matched test images: 974 healthy and 591 bleached.
- Image paths, labels, and CSV/NumPy predictions checked before analysis.
- Metrics use the existing validation-selected thresholds; ROC-AUC uses continuous probabilities.
- Paired class-stratified bootstrap: 10,000 resamples; same sampled image indices for every model.
- Paired permutation: model assignments swapped independently within matched images; labels fixed.
- 50,000 Monte Carlo permutations per pair and metric; two-sided plus-one p-value correction.
- Primary family: three recall comparisons, Holm corrected.
- Secondary family: 12 accuracy, precision, F1 and ROC-AUC comparisons, Holm corrected.
- Supporting family: three exact McNemar tests, Holm corrected.
- Permutation inference assumes exchangeability of paired model outputs under the null.
- These comparisons apply to this test set and do not establish external-site generalization.
"""
(OUT / "methodology_report.txt").write_text(report, encoding="utf-8")

print("\nPERMUTATION RESULTS")
print(perm_df[["Comparison", "Metric", "Difference_First_Minus_Second",
               "Permutation_P_Value", "Holm_Adjusted_P_Value",
               "Significant_At_0.05"]].round(6).to_string(index=False))
print("\nMCNEMAR RESULTS")
print(mc_df.round(6).to_string(index=False))
print("\nSTAGE 4.11 COMPLETED. Outputs:", OUT)
for f in ["observed_metrics.csv", "paired_bootstrap_difference_confidence_intervals.csv",
          "paired_permutation_tests.csv", "mcnemar_exact_tests.csv",
          "stage4_11_summary.json", "methodology_report.txt"]:
    print(" -", f)
