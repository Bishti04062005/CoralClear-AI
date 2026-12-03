
from pathlib import Path
import pandas as pd

ROOT = Path(".")
EXP = ROOT / "ml" / "experiments"

VALIDATION = EXP / "Stage4_14_Manuscript_Validation"
REPORTING = EXP / "Stage4_13_Research_Reporting"

new = pd.read_csv(
    VALIDATION / "stage4_14_5_recomputed_metrics.csv"
)

old = pd.read_csv(
    REPORTING / "consolidated_test_results.csv"
)

OUTPUT = VALIDATION / "audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

def normalize(value):
    return (
        str(value).lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )

def identify_model(value):
    key = normalize(value)

    if key in ["stage1", "stage2", "a1", "a2"]:
        return key

    if "e1" in key or "clahe" in key:
        return "e1"
    if "e2" in key or "lab" in key:
        return "e2"
    if "e3" in key or "dcp" in key:
        return "e3"

    return key

new["audit_key"] = new["Model"].apply(identify_model)
old["audit_key"] = old["model"].apply(identify_model)

metric_mapping = {
    "Accuracy": "accuracy_percent",
    "Precision": "precision_percent",
    "Recall": "recall_percent",
    "F1": "f1_percent",
    "ROC_AUC": "roc_auc_percent",
}

audit_rows = []

print("=" * 75)
print("CORRECTED NUMERICAL CROSS-CHECK")
print("=" * 75)

for _, row in new.iterrows():

    matches = old[old["audit_key"] == row["audit_key"]]

    if len(matches) != 1:
        print(
            f"CHECK MODEL MATCH: {row['Model']} "
            f"({len(matches)} matches)"
        )
        continue

    previous = matches.iloc[0]

    for new_metric, old_metric in metric_mapping.items():

        new_value = float(row[new_metric]) * 100
        old_value = float(previous[old_metric])

        difference = new_value - old_value

        # Allow small rounding differences in consolidated CSV.
        passed = abs(difference) <= 0.02

        audit_rows.append({
            "Model": row["Model"],
            "Metric": new_metric,
            "Stage4_13_Percent": old_value,
            "Recomputed_Percent": new_value,
            "Difference_Percentage_Points": difference,
            "Status": "PASS" if passed else "REVIEW",
        })

        print(
            f"{row['Model']:12s} {new_metric:10s} "
            f"old={old_value:.5f} "
            f"new={new_value:.5f} "
            f"diff={difference:+.5f} "
            f"{'PASS' if passed else 'REVIEW'}"
        )

audit = pd.DataFrame(audit_rows)

audit.to_csv(
    OUTPUT / "metric_crosscheck.csv",
    index=False
)

# ------------------------------------------------------------
# Check thresholds and confusion matrices
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("THRESHOLD AND CONFUSION MATRIX RECORD")
print("=" * 75)

for _, row in new.iterrows():
    print(
        f"{row['Model']:12s} "
        f"threshold={row['Threshold']:.2f} "
        f"TN={row['TN']} FP={row['FP']} "
        f"FN={row['FN']} TP={row['TP']}"
    )

# ------------------------------------------------------------
# Statistical files: verify expected records
# ------------------------------------------------------------

stat_files = {
    "Stage 4.11": [
        EXP / "Stage4_11_Statistical_Strengthening"
        / "paired_bootstrap_difference_confidence_intervals.csv",
        EXP / "Stage4_11_Statistical_Strengthening"
        / "paired_permutation_tests.csv",
        EXP / "Stage4_11_Statistical_Strengthening"
        / "mcnemar_exact_tests.csv",
    ],
    "Stage 4.12": [
        EXP / "Stage4_12_Training_Statistical_Comparison"
        / "paired_bootstrap_difference_confidence_intervals.csv",
        EXP / "Stage4_12_Training_Statistical_Comparison"
        / "paired_permutation_tests.csv",
        EXP / "Stage4_12_Training_Statistical_Comparison"
        / "mcnemar_exact_tests.csv",
    ],
}

print("\n" + "=" * 75)
print("STATISTICAL OUTPUT VALIDATION")
print("=" * 75)

for group, paths in stat_files.items():

    for path in paths:

        if not path.exists():
            print("MISSING:", path)
        else:
            df = pd.read_csv(path)
            print(
                f"{group} | {path.name} | "
                f"Rows={len(df)}"
            )

# ------------------------------------------------------------
# Final audit summary
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("FINAL AUDIT SUMMARY")
print("=" * 75)

if len(audit):
    passed = (audit["Status"] == "PASS").sum()
    reviewed = (audit["Status"] == "REVIEW").sum()

    print("Total metric comparisons:", len(audit))
    print("Passed:", passed)
    print("Require review:", reviewed)

    if reviewed == 0 and len(audit) == 35:
        print("\nALL 35 METRIC COMPARISONS PASSED.")
    else:
        print("\nSome comparisons need further inspection.")
else:
    print("No comparisons completed.")

print("\nAudit file:", OUTPUT / "metric_crosscheck.csv")
print("Audit complete.")
