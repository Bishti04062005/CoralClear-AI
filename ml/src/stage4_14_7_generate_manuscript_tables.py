
from pathlib import Path
import pandas as pd

ROOT = Path(".")
EXP = ROOT / "ml" / "experiments"

VALIDATION = EXP / "Stage4_14_Manuscript_Validation"
AUDIT = VALIDATION / "audit"
OUTPUT = VALIDATION / "final_manuscript_tables"

OUTPUT.mkdir(parents=True, exist_ok=True)

STAGE11 = EXP / "Stage4_11_Statistical_Strengthening"
STAGE12 = EXP / "Stage4_12_Training_Statistical_Comparison"

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def format_numeric(df, columns, multiplier=1):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") * multiplier
    return df

def save_table(df, name):
    path = OUTPUT / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved: {path} | Rows: {len(df)}")

# ------------------------------------------------------------
# TABLE 1: DESCRIPTIVE MODEL PERFORMANCE
# ------------------------------------------------------------

performance = read_csv(
    VALIDATION / "stage4_14_5_recomputed_metrics.csv"
)

table1 = performance.rename(columns={
    "Model": "Model",
    "Threshold": "Decision threshold",
    "TN": "True negatives",
    "FP": "False positives",
    "FN": "False negatives",
    "TP": "True positives",
    "Accuracy": "Accuracy (%)",
    "Precision": "Precision (%)",
    "Recall": "Recall (%)",
    "Specificity": "Specificity (%)",
    "F1": "F1-score (%)",
    "ROC_AUC": "ROC-AUC (%)",
})

percentage_columns = [
    "Accuracy (%)", "Precision (%)", "Recall (%)",
    "Specificity (%)", "F1-score (%)", "ROC-AUC (%)"
]

table1 = format_numeric(table1, percentage_columns, 100)
save_table(table1, "Table_1_Test_Performance")

# ------------------------------------------------------------
# COMBINE BOOTSTRAP AND PERMUTATION RESULTS
# ------------------------------------------------------------

def build_pairwise_table(bootstrap_path, permutation_path, family):

    boot = read_csv(bootstrap_path)
    perm = read_csv(permutation_path)

    # Normalize column names from the two experiment scripts.
    boot = boot.rename(columns={
        "Comparison": "Comparison",
        "comparison": "Comparison",
        "Metric": "Metric",
        "metric": "Metric",
        "Observed_Difference_First_Minus_Second":
            "Observed_Difference",
        "difference_first_minus_second":
            "Observed_Difference",
        "CI_95_Lower": "CI_Lower",
        "ci_2.5": "CI_Lower",
        "CI_95_Upper": "CI_Upper",
        "ci_97.5": "CI_Upper",
        "Bootstrap_Resamples": "Bootstrap_Resamples",
        "bootstrap_resamples": "Bootstrap_Resamples",
    })

    perm = perm.rename(columns={
        "Comparison": "Comparison",
        "comparison": "Comparison",
        "Metric": "Metric",
        "metric": "Metric",
        "Difference_First_Minus_Second": "Permutation_Difference",
        "difference_first_minus_second": "Permutation_Difference",
        "Permutation_P_Value": "Raw_P_Value",
        "p_raw": "Raw_P_Value",
        "Holm_Adjusted_P_Value": "Holm_Adjusted_P_Value",
        "p_holm": "Holm_Adjusted_P_Value",
        "Significant_At_0.05": "Significant",
        "significant_holm_0.05": "Significant",
        "Testing_Family": "Correction_Family",
        "correction_family": "Correction_Family",
    })

    required_boot = [
        "Comparison", "Metric", "Observed_Difference",
        "CI_Lower", "CI_Upper"
    ]

    required_perm = [
        "Comparison", "Metric", "Permutation_Difference",
        "Raw_P_Value", "Holm_Adjusted_P_Value", "Significant"
    ]

    for col in required_boot:
        if col not in boot.columns:
            raise ValueError(
                f"{family}: missing bootstrap column {col}"
            )

    for col in required_perm:
        if col not in perm.columns:
            raise ValueError(
                f"{family}: missing permutation column {col}"
            )

    # Merge on exact comparison and metric.
    merged = boot.merge(
        perm,
        on=["Comparison", "Metric"],
        how="outer",
        validate="one_to_one"
    )
    merged["Observed_Difference"] = merged["Permutation_Difference"]

    # Differences and confidence intervals are proportions.
    # Convert to percentage points for manuscript readability.
    merged = format_numeric(
        merged,
        [
            "Observed_Difference",
            "CI_Lower",
            "CI_Upper",
            "Permutation_Difference",
        ],
        100
    )

    merged["Experiment_Family"] = family

    columns = [
        "Experiment_Family",
        "Comparison",
        "Metric",
        "Observed_Difference",
        "CI_Lower",
        "CI_Upper",
        "Raw_P_Value",
        "Holm_Adjusted_P_Value",
        "Significant",
    ]

    merged = merged[columns]

    merged = merged.rename(columns={
        "Observed_Difference": "Difference (percentage points)",
        "CI_Lower": "95% CI lower (percentage points)",
        "CI_Upper": "95% CI upper (percentage points)",
        "Raw_P_Value": "Raw permutation p-value",
        "Holm_Adjusted_P_Value": "Holm-adjusted p-value",
        "Significant": "Significant after correction",
    })

    return merged

# ------------------------------------------------------------
# TABLE 2: TRAINING ABLATION COMPARISONS
# ------------------------------------------------------------

training_table = build_pairwise_table(
    STAGE12 / "paired_bootstrap_difference_confidence_intervals.csv",
    STAGE12 / "paired_permutation_tests.csv",
    "Training ablations"
)

save_table(training_table, "Table_2_Training_Comparisons")

# ------------------------------------------------------------
# TABLE 3: IMAGE ENHANCEMENT COMPARISONS
# ------------------------------------------------------------

enhancement_table = build_pairwise_table(
    STAGE11 / "paired_bootstrap_difference_confidence_intervals.csv",
    STAGE11 / "paired_permutation_tests.csv",
    "Image enhancement"
)

save_table(enhancement_table, "Table_3_Enhancement_Comparisons")

# ------------------------------------------------------------
# TABLE 4: MCNEMAR TESTS
# ------------------------------------------------------------

def build_mcnemar_table(path, family):

    df = read_csv(path)

    df = df.rename(columns={
        "Comparison": "Comparison",
        "comparison": "Comparison",
        "First_Only_Correct": "First_Only_Correct",
        "first_only_correct": "First_Only_Correct",
        "Second_Only_Correct": "Second_Only_Correct",
        "second_only_correct": "Second_Only_Correct",
        "Discordant_Pairs": "Discordant_Pairs",
        "discordant_pairs": "Discordant_Pairs",
        "McNemar_Exact_P_Value": "Raw_P_Value",
        "p_raw": "Raw_P_Value",
        "Holm_Adjusted_P_Value": "Holm_Adjusted_P_Value",
        "p_holm": "Holm_Adjusted_P_Value",
        "Significant_At_0.05": "Significant",
        "significant_holm_0.05": "Significant",
    })

    df["Experiment_Family"] = family

    required = [
        "Comparison",
        "First_Only_Correct",
        "Second_Only_Correct",
        "Discordant_Pairs",
        "Raw_P_Value",
        "Holm_Adjusted_P_Value",
        "Significant",
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing McNemar column: {col}")

    return df[["Experiment_Family"] + required]

mcnemar_training = build_mcnemar_table(
    STAGE12 / "mcnemar_exact_tests.csv",
    "Training ablations"
)

mcnemar_enhancement = build_mcnemar_table(
    STAGE11 / "mcnemar_exact_tests.csv",
    "Image enhancement"
)

mcnemar_table = pd.concat(
    [mcnemar_training, mcnemar_enhancement],
    ignore_index=True
)

save_table(mcnemar_table, "Table_4_McNemar_Tests")

# ------------------------------------------------------------
# MARKDOWN MANUSCRIPT TABLES
# ------------------------------------------------------------

tables = [
    ("Table 1. Test-set model performance", table1),
    ("Table 2. Training-ablation paired comparisons", training_table),
    ("Table 3. Image-enhancement paired comparisons", enhancement_table),
    ("Table 4. McNemar exact tests", mcnemar_table),
]


markdown = [
    "# CoralClear AI - Final Manuscript Tables",
    "",
    "All performance metrics in Table 1 are percentages.",
    "Pairwise differences and confidence intervals in Tables 2 and 3",
    "are expressed in percentage points.",
    "",
    "Bootstrap confidence intervals are pointwise 95% intervals.",
    "Permutation p-values are reported before and after Holm correction.",
    "",
]

def dataframe_to_markdown(df):
    columns = [str(c) for c in df.columns]

    def clean(value):
        if pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")

    for _, row in df.iterrows():
        values = [clean(value) for value in row.tolist()]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)

for title, df in tables:
    markdown.append(f"## {title}")
    markdown.append("")
    markdown.append(dataframe_to_markdown(df))
    markdown.append("")

md_path = OUTPUT / "CoralClear_AI_Final_Manuscript_Tables.md"
md_path.write_text("\n".join(markdown), encoding="utf-8")

print("\n" + "=" * 70)
print("FINAL MANUSCRIPT TABLE GENERATION COMPLETE")
print("=" * 70)

for title, df in tables:
    print(f"{title}: {len(df)} rows")

print("\nOutput directory:", OUTPUT)
print("Markdown manuscript tables:", md_path)
