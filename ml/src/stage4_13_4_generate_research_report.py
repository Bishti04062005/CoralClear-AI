
from pathlib import Path
import pandas as pd
from datetime import date

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path("ml/experiments")

REPORT_DIR = ROOT / "Stage4_13_Research_Reporting"
TRAINING_DIR = ROOT / "Stage4_12_Training_Statistical_Comparison"
ENHANCEMENT_DIR = ROOT / "Stage4_11_Statistical_Strengthening"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

results = pd.read_csv(
    REPORT_DIR / "consolidated_test_results.csv"
)

training_bootstrap = pd.read_csv(
    TRAINING_DIR / "paired_bootstrap_difference_confidence_intervals.csv"
)

training_permutation = pd.read_csv(
    TRAINING_DIR / "paired_permutation_tests.csv"
)

training_mcnemar = pd.read_csv(
    TRAINING_DIR / "mcnemar_exact_tests.csv"
)

enhancement_permutation_path = (
    ENHANCEMENT_DIR / "paired_permutation_tests.csv"
)

enhancement_bootstrap_path = (
    ENHANCEMENT_DIR /
    "paired_bootstrap_difference_confidence_intervals.csv"
)

enhancement_mcnemar_path = (
    ENHANCEMENT_DIR / "mcnemar_exact_tests.csv"
)

# --------------------------------------------------
# MARKDOWN TABLE HELPER
# --------------------------------------------------

def markdown_table(df, columns=None, digits=4):
    if columns is not None:
        df = df[columns]

    if df.empty:
        return "_No records available._"

    headers = list(df.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():
        values = []

        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.{digits}f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


# --------------------------------------------------
# FORMAT MAIN RESULTS
# --------------------------------------------------

metric_columns = [
    "accuracy_percent",
    "precision_percent",
    "recall_percent",
    "f1_percent",
    "roc_auc_percent",
]

main_table = results[
    ["model", "method"] + metric_columns
].copy()

main_table.columns = [
    "Model",
    "Experimental configuration",
    "Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1-score (%)",
    "ROC-AUC (%)",
]

# --------------------------------------------------
# TRAINING STATISTICAL TABLES
# --------------------------------------------------

training_perm_table = training_permutation[
    [
        "comparison",
        "metric",
        "difference_first_minus_second",
        "p_raw",
        "p_holm",
        "significant_holm_0.05",
    ]
].copy()

training_boot_table = training_bootstrap[
    [
        "comparison",
        "metric",
        "difference_first_minus_second",
        "ci_2.5",
        "ci_97.5",
    ]
].copy()

training_mcnemar_table = training_mcnemar[
    [
        "comparison",
        "first_only_correct",
        "second_only_correct",
        "discordant_pairs",
        "p_raw",
        "p_holm",
        "significant_holm_0.05",
    ]
].copy()

# --------------------------------------------------
# ENHANCEMENT STATISTICAL RESULTS
# --------------------------------------------------

enhancement_sections = ""

if enhancement_permutation_path.exists():

    enhancement_perm = pd.read_csv(
        enhancement_permutation_path
        ).rename(columns={
            "Comparison": "comparison",
            "Metric": "metric",
            "Difference_First_Minus_Second": "difference_first_minus_second",
            "Permutation_P_Value": "p_raw",
            "Holm_Adjusted_P_Value": "p_holm",
            "Significant_At_0.05": "significant_holm_0.05",
            })

    enhancement_sections += (
        "\n### E1, E2 and E3 paired permutation tests\n\n"
    )

    enhancement_sections += markdown_table(
        enhancement_perm,
        [
            "comparison",
            "metric",
            "difference_first_minus_second",
            "p_raw",
            "p_holm",
        ],
    )

    enhancement_sections += "\n"

if enhancement_bootstrap_path.exists():

    enhancement_boot = pd.read_csv(
        enhancement_bootstrap_path
    ).rename(columns={
        "Comparison": "comparison",
        "Metric": "metric",
        "Observed_Difference_First_Minus_Second": "difference_first_minus_second",
        "CI_95_Lower": "ci_2.5",
        "CI_95_Upper": "ci_97.5",
    })

    enhancement_sections += (
        "\n### E1, E2 and E3 bootstrap confidence intervals\n\n"
    )

    enhancement_sections += markdown_table(
        enhancement_boot,
        [
            "comparison",
            "metric",
            "difference_first_minus_second",
            "ci_2.5",
            "ci_97.5",
        ],
    )

    enhancement_sections += "\n"

if enhancement_mcnemar_path.exists():

    enhancement_mcnemar = pd.read_csv(
        enhancement_mcnemar_path
    ).rename(columns={
        "Comparison": "comparison",
        "First_Only_Correct": "first_only_correct",
        "Second_Only_Correct": "second_only_correct",
        "Discordant_Pairs": "discordant_pairs",
        "McNemar_Exact_P_Value": "p_raw",
        "Holm_Adjusted_P_Value": "p_holm",
        "Significant_At_0.05": "significant_holm_0.05",
        })

    enhancement_sections += (
        "\n### E1, E2 and E3 McNemar tests\n\n"
    )

    enhancement_sections += markdown_table(
        enhancement_mcnemar,
        [
            "comparison",
            "first_only_correct",
            "second_only_correct",
            "discordant_pairs",
            "p_raw",
            "p_holm",
        ],
    )

    enhancement_sections += "\n"

# --------------------------------------------------
# FIGURE INVENTORY
# --------------------------------------------------

figure_names = [
    "Figure_1_Overall_Performance.png",
    "Figure_2_Performance_Heatmap.png",
    "Figure_3_ROC_AUC_Comparison.png",
    "Figure_4_Experiment_Family_Comparison.png",
    "Figure_5_Paired_Bootstrap_Comparisons.png",
    "Figure_6_McNemar_Discordant_Counts.png",
]

figure_inventory = "\n".join(
    f"- `{name}`"
    for name in figure_names
    if (REPORT_DIR / "figures" / name).exists()
)

# --------------------------------------------------
# CREATE REPORT
# --------------------------------------------------

report = f"""
# Coral Reef Health Assessment Using Deep Learning

## Comparative Experimental Results and Statistical Analysis

**Research project:** CoralClear AI
**Dataset:** NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset
**Report date:** {date.today().isoformat()}
**Classification task:** Healthy hard coral vs bleached hard coral

---

## 1. Experimental overview

This report consolidates the recorded results of seven experimental
configurations developed for binary coral health classification.

The experiments comprise:

- Stage 1 and Stage 2: baseline EfficientNetB0 training.
- A1 and A2: training ablation experiments.
- E1, E2 and E3: image-enhancement experiments.

The classification labels are:

- 0: Healthy hard coral.
- 1: Bleached hard coral.

The test set contains 1,565 images:

- Healthy: 974.
- Bleached: 591.

The input images were processed at 224 × 224 pixels.

## 2. Experimental configurations

| Model | Experimental configuration |
|---|---|
| Stage 1 | Frozen EfficientNetB0 |
| Stage 2 | Partially fine-tuned EfficientNetB0 |
| A1 | Fine-tuning without augmentation |
| A2 | Frozen backbone without augmentation |
| E1 | CLAHE image enhancement |
| E2 | LAB colour correction |
| E3 | Dark Channel Prior dehazing |

## 3. Consolidated test performance

All metrics are expressed as percentages.

{markdown_table(main_table, digits=2)}

The highest observed accuracy was achieved by A1 (89.46%).
The highest observed recall and ROC-AUC were achieved by Stage 2
(89.00% and 95.12%, respectively).

A1 achieved the highest observed precision (87.11%) and F1-score
(85.84%). The differences between configurations must be interpreted
using the paired statistical tests reported below.

## 4. Training ablation analysis

### 4.1 Stage 2 compared with A1

Stage 2 achieved higher recall than A1, with an observed difference
of approximately 4.40 percentage points. The paired permutation
test found this difference statistically significant after Holm
correction.

A1 achieved higher precision than Stage 2, with an observed
difference of approximately 4.53 percentage points in favour of A1.
This difference was also significant after correction.

The accuracy, F1-score and ROC-AUC differences were not significant
under the specified corrected permutation tests.

This indicates a precision-recall trade-off between these
configurations rather than an unambiguous overall winner.

### 4.2 Stage 2 compared with A2

Stage 2 showed significantly higher accuracy, recall, F1-score
and ROC-AUC than A2 under the specified paired permutation tests.

The precision difference was not statistically significant.

### 4.3 A1 compared with A2

A1 showed significantly higher accuracy, precision, F1-score
and ROC-AUC than A2. The recall difference was not significant.

These results are consistent with a benefit from partial
fine-tuning in this particular no-augmentation comparison.
They do not establish a universal causal effect across datasets
or training conditions.

### 4.4 Paired permutation results

Differences are calculated as first model minus second model.
The p-values shown below include Holm correction.

{markdown_table(training_perm_table, digits=6)}

### 4.5 Paired bootstrap confidence intervals

The following intervals are 95% pointwise paired bootstrap
percentile confidence intervals.

{markdown_table(training_boot_table, digits=6)}

### 4.6 McNemar exact tests

{markdown_table(training_mcnemar_table, digits=6)}

The Stage 2 versus A1 McNemar comparison was not significant.
Stage 2 versus A2 and A1 versus A2 were significant after
Holm correction.

## 5. Image-enhancement experiment analysis

The enhancement experiments evaluated:

- E1: CLAHE.
- E2: LAB colour correction.
- E3: Dark Channel Prior dehazing.

E2 achieved the highest observed accuracy, recall, F1-score and
ROC-AUC among the three enhancement configurations. E1 achieved
slightly higher observed precision.

The Stage 4.11 paired statistical analysis identified a
significant recall difference between E2 and E1:

- Recall advantage for E2: approximately 3.72 percentage points.
- Holm-adjusted permutation p-value: approximately 0.00990.

No pairwise accuracy comparison among E1, E2 and E3 was significant.
No McNemar comparison among these three enhancement configurations
was significant after correction.

{enhancement_sections}

The primary recall analysis was designated after earlier results
had been examined. It should therefore be described as exploratory
or post-hoc, not as a preregistered confirmatory endpoint.

## 6. Interpretation of research figures

The following figures were generated:

{figure_inventory}

Figure 1 compares accuracy, precision, recall and F1-score.

Figure 2 provides a heatmap of all five evaluation metrics.

Figure 3 compares ROC-AUC values. It is a bar-chart comparison,
not a set of ROC curves.

Figure 4 shows descriptive mean performance by experiment family.
The family sizes differ, so these averages should not be treated
as controlled comparisons or inferential evidence.

Figure 5 visualizes paired bootstrap differences and confidence
intervals, with significance annotations derived from adjusted
permutation tests.

Figure 6 visualizes discordant correct-prediction counts used
in the McNemar comparisons.

## 7. Overall findings

The experiments demonstrate that training configuration and
image enhancement can produce different classification trade-offs.

Stage 2 is the strongest configuration for observed recall and
ROC-AUC. A1 achieves the strongest observed accuracy, precision
and F1-score.

The image-enhancement experiments did not outperform the strongest
baseline or training-ablation configurations on the recorded
test metrics. E2 nevertheless showed a recall improvement over
E1 in the paired exploratory analysis.

These results suggest that the training strategy had a stronger
observed influence on performance than the tested enhancement
methods in this experimental setup.

## 8. Limitations and threats to validity

1. The evaluation uses one held-out NOAA test split. Geographic,
   temporal and environmental independence of test images has not
   been established here.

2. Results do not demonstrate generalization to all coral species,
   reef regions, camera systems or underwater conditions.

3. Individual thresholds were selected using validation data.
   Performance comparisons therefore reflect each configuration
   at its selected operating threshold.

4. The primary recall endpoint in Stage 4.11 was selected
   post-hoc. The associated inference is exploratory.

5. Bootstrap intervals are pointwise and not multiplicity-adjusted.

6. Paired permutation tests rely on exchangeability assumptions
   under the null hypothesis.

7. Traditional image-enhancement methods used here are experimental
   transformations, not physically calibrated underwater restoration.

8. The external dataset experiment used an unhealthy class whose
   semantic definition is not necessarily identical to NOAA's
   bleached hard coral category.

9. The family-level averages are descriptive and based on unequal
   numbers of configurations.

10. Stage 1 metrics in the consolidated table were recorded at
    rounded precision. They should not be interpreted as
    higher-precision estimates.

## 9. Reproducibility

The analysis artifacts include:

- Consolidated test metrics in CSV and JSON format.
- Paired bootstrap confidence intervals.
- Paired permutation test results.
- Exact McNemar test results.
- Generated research figures.
- Experiment-specific prediction and probability arrays.

The analysis scripts and original experiment outputs should be
retained together with the report to support reproducibility.

## 10. Conclusion

The comparative experiments identify Stage 2 and A1 as the
strongest training configurations under different evaluation
priorities. Stage 2 provides higher bleaching recall, while A1
provides higher precision and the highest observed F1-score.

The tested image-enhancement transformations produced more modest
results. LAB correction showed a statistically significant
recall advantage over CLAHE in the exploratory paired analysis,
but the enhancement configurations did not demonstrate a
significant pairwise accuracy advantage.

Further validation on geographically independent coral imagery,
additional acquisition conditions and larger external datasets
is required before making claims about operational reef-monitoring
generalization.
"""

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report_path = REPORT_DIR / "CoralClear_AI_Research_Results_Report.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report.strip() + "\n")

print("\n========== STAGE 4.13.4 COMPLETE ==========")
print("Report:", report_path)
print("Figures included:", len(figure_inventory.splitlines()))
print("Training comparisons:", len(training_perm_table))
print("Training bootstrap records:", len(training_boot_table))
print("Training McNemar comparisons:", len(training_mcnemar_table))
print("\nReport generated successfully.")
