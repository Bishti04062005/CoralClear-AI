
from pathlib import Path
import pandas as pd

ROOT = Path(".")
OUTPUT = ROOT / "ml" / "experiments" / "Stage4_14_Manuscript_Validation"

ARTIFACTS = {
    "Models": [
        "ml/models/coral_efficientnetb0_stage1.keras",
        "ml/models/stage2_test_labels.npy",
        "ml/models/stage2_test_probabilities.npy",
        "ml/models/stage4_6_no_augmentation_test_probabilities.npy",
        "ml/models/stage4_6_A2_test_probabilities.npy",
    ],
    "Stage 1 outputs": [
        "ml/models/test_labels.npy",
        "ml/models/test_predictions.npy",
        "ml/models/test_probabilities.npy",
    ],
    "Enhancement outputs": [
        "ml/experiments/E1_CLAHE/test_metrics.json",
        "ml/experiments/E2_LAB/test_metrics.json",
        "ml/experiments/E3_DCP/test_metrics.json",
    ],
    "Statistical analysis": [
        "ml/experiments/Stage4_11_Statistical_Strengthening/paired_bootstrap_difference_confidence_intervals.csv",
        "ml/experiments/Stage4_11_Statistical_Strengthening/paired_permutation_tests.csv",
        "ml/experiments/Stage4_11_Statistical_Strengthening/mcnemar_exact_tests.csv",
        "ml/experiments/Stage4_12_Training_Statistical_Comparison/paired_bootstrap_difference_confidence_intervals.csv",
        "ml/experiments/Stage4_12_Training_Statistical_Comparison/paired_permutation_tests.csv",
        "ml/experiments/Stage4_12_Training_Statistical_Comparison/mcnemar_exact_tests.csv",
    ],
    "Figures": [
        "ml/experiments/Stage4_14_Manuscript_Validation/figures/Figure_7_Actual_ROC_Curves.png",
        "ml/experiments/Stage4_14_Manuscript_Validation/figures/Figure_8_Confusion_Matrices.png",
    ],
    "Manuscript tables": [
        "ml/experiments/Stage4_14_Manuscript_Validation/final_manuscript_tables/Table_1_Test_Performance.csv",
        "ml/experiments/Stage4_14_Manuscript_Validation/final_manuscript_tables/Table_2_Training_Comparisons.csv",
        "ml/experiments/Stage4_14_Manuscript_Validation/final_manuscript_tables/Table_3_Enhancement_Comparisons.csv",
        "ml/experiments/Stage4_14_Manuscript_Validation/final_manuscript_tables/Table_4_McNemar_Tests.csv",
        "ml/experiments/Stage4_14_Manuscript_Validation/final_manuscript_tables/CoralClear_AI_Final_Manuscript_Tables.md",
    ],
    "Numerical audit": [
        "ml/experiments/Stage4_14_Manuscript_Validation/audit/metric_crosscheck.csv",
    ],
}

rows = []

print("=" * 70)
print("CORALCLEAR AI - FINAL ARTIFACT INVENTORY")
print("=" * 70)

for category, files in ARTIFACTS.items():
    print(f"\n{category}")

    for filename in files:
        path = ROOT / filename
        exists = path.exists()

        size = path.stat().st_size if exists else 0

        rows.append({
            "Category": category,
            "File": filename,
            "Exists": exists,
            "Size_Bytes": size,
        })

        print(
            f"{'FOUND' if exists else 'MISSING'} | "
            f"{filename}"
        )

df = pd.DataFrame(rows)

OUTPUT.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT / "stage4_15_1_artifact_inventory.csv"
df.to_csv(report_path, index=False)

print("\n" + "=" * 70)
print("INVENTORY SUMMARY")
print("=" * 70)

print("Total files:", len(df))
print("Found:", int(df["Exists"].sum()))
print("Missing:", int((~df["Exists"]).sum()))

print("\nSaved:", report_path)
