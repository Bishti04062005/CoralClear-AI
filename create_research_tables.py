
from pathlib import Path
import pandas as pd

# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "ml" / "external_validation" / "results"

OUTPUT = (
    ROOT
    / "ml"
    / "external_validation"
    / "CoralClear_AI_Research_Results.xlsx"
)

# ==================================================
# INPUT FILES
# ==================================================

files = {
    "external": RESULTS / "external_overall_metrics.csv",
    "source": RESULTS / "external_source_metrics.csv",
    "bootstrap": RESULTS / "external_bootstrap_confidence_intervals.csv",
    "paired": RESULTS / "paired_bootstrap_A1_comparisons.csv",
}

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} file: {path}"
        )

# ==================================================
# LOAD DATA
# ==================================================

external = pd.read_csv(files["external"])
source = pd.read_csv(files["source"])
bootstrap = pd.read_csv(files["bootstrap"])
paired = pd.read_csv(files["paired"])

# ==================================================
# ORIGINAL NOAA TEST RESULTS
# Values are proportions, not percentages.
# ==================================================

noaa_data = [
    ["Stage 1", 0.45, 0.854313, 0.800995, 0.817259,
     0.876797, 0.809045, 0.917903, 854, 120, 108, 483],

    ["Stage 2", 0.35, 0.887540, 0.825746, 0.890017,
     0.886037, 0.856678, 0.951162, 863, 111, 65, 526],

    ["A1", 0.58, 0.894569, 0.871080, 0.846024,
     0.924025, 0.858369, 0.948563, 900, 74, 91, 500],

    ["A2", 0.51, 0.861981, 0.807882, 0.832487,
     0.879877, 0.820000, 0.920849, 857, 117, 99, 492],

    ["E1 - CLAHE", 0.47, 0.842812, 0.776000, 0.820643,
     0.856263, 0.797697, 0.910288, 834, 140, 106, 485],

    ["E2 - LAB", 0.45, 0.852396, 0.775229, 0.857868,
     0.849076, 0.814458, 0.917521, 827, 147, 84, 507],

    ["E3 - DCP", 0.39, 0.842812, 0.763359, 0.846024,
     0.840862, 0.802568, 0.912422, 819, 155, 91, 500],
]

noaa_columns = [
    "model", "threshold", "accuracy", "precision",
    "recall_sensitivity", "specificity", "f1_score",
    "roc_auc", "TN", "FP", "FN", "TP"
]

noaa = pd.DataFrame(
    noaa_data,
    columns=noaa_columns
)

# ==================================================
# METHODOLOGY AND FIXED THRESHOLDS
# ==================================================

methodology = pd.DataFrame([
    ["Project", "CoralClear AI"],
    ["Task", "Binary coral health classification"],
    ["Class 0", "Healthy coral (CORAL)"],
    ["Class 1", "Bleached coral (CORAL_BL)"],
    ["Architecture", "EfficientNetB0"],
    ["Input dimensions", "224 x 224 RGB"],
    ["Output", "Sigmoid probability"],
    ["Original dataset", "NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"],
    ["Original test samples", 1565],
    ["External dataset", "esahit/coral-health-classification"],
    ["External binary samples", 1169],
    ["External healthy samples", 661],
    ["External bleached samples", 508],
    ["External BU samples", 258],
    ["External HBD samples", 911],
    ["External dead samples", "Excluded from binary evaluation"],
    ["External label status", "Dataset-provided labels; not independently verified"],
    ["Filename/card discrepancy", "Filename uses HBD; dataset card says BHD"],
    ["Threshold policy", "Existing thresholds retained without external tuning"],
    ["Bootstrap method", "Stratified image-level bootstrap"],
    ["Bootstrap resamples", 2000],
    ["Bootstrap random seed", 42],
    ["Paired comparison", "Same resampled images for A1 and comparator"],
    ["Paired metrics", "Accuracy, F1-score, ROC-AUC"],
    ["Duplicate audit", "No exact SHA256 matches; no pHash candidates at distance <= 8"],
    ["Independence caveat", "Image similarity audit does not establish colony or site independence"],
    ["License status", "Dataset card declares CC; exact version and terms require verification"],
], columns=["Parameter", "Description"])

# ==================================================
# DATA VALIDATION
# ==================================================

assert len(noaa) == 7
assert len(external) == 7
assert len(source) == 14
assert len(bootstrap) == 126
assert len(paired) == 18

assert set(external["model"]) == set(noaa["model"])

assert external["samples"].eq(1169).all()

assert set(source["source"]) == {"BU", "HBD"}

assert paired["ci_excludes_zero"].astype(bool).all()

# ==================================================
# EXPORT WORKBOOK
# ==================================================

with pd.ExcelWriter(
    OUTPUT,
    engine="openpyxl"
) as writer:

    noaa.to_excel(
        writer,
        sheet_name="NOAA_Test_Results",
        index=False
    )

    external.to_excel(
        writer,
        sheet_name="External_Overall",
        index=False
    )

    source.to_excel(
        writer,
        sheet_name="Source_Wise",
        index=False
    )

    bootstrap.to_excel(
        writer,
        sheet_name="Bootstrap_CI",
        index=False
    )

    paired.to_excel(
        writer,
        sheet_name="Paired_A1",
        index=False
    )

    methodology.to_excel(
        writer,
        sheet_name="Methodology",
        index=False
    )

    # --------------------------------------------------
    # FORMATTING
    # --------------------------------------------------

    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    for worksheet in writer.sheets.values():

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )
            cell.fill = PatternFill(
                fill_type="solid",
                fgColor="234B70"
            )
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        for column_cells in worksheet.columns:

            max_length = max(
                len(str(cell.value or ""))
                for cell in column_cells
            )

            column_letter = get_column_letter(
                column_cells[0].column
            )

            worksheet.column_dimensions[
                column_letter
            ].width = min(max(max_length + 3, 12), 48)

        worksheet.row_dimensions[1].height = 30

print("\n" + "=" * 60)
print("CORALCLEAR AI RESEARCH TABLES CREATED")
print("=" * 60)

print("Workbook:", OUTPUT)
print("Sheets: 6")
print("NOAA models:", len(noaa))
print("External models:", len(external))
print("Source-wise records:", len(source))
print("Bootstrap records:", len(bootstrap))
print("Paired comparisons:", len(paired))

print("\nAll validation checks passed.")
