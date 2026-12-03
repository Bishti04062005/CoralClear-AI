from pathlib import Path
import pandas as pd

ROOT = Path(".")
EXP = ROOT / "ml" / "experiments"
VALIDATION = EXP / "Stage4_14_Manuscript_Validation"
TABLES = VALIDATION / "final_manuscript_tables"
STAGE11 = EXP / "Stage4_11_Statistical_Strengthening"
STAGE12 = EXP / "Stage4_12_Training_Statistical_Comparison"

OUTPUT = VALIDATION / "audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

TOL = 1e-8
checks = []

def key(value):
    return str(value).strip().lower().replace(" ", "").replace("-", "").replace("_", "")

def add_check(table, comparison, metric, field, actual, expected, passed):
    checks.append({
        "Table": table,
        "Comparison": comparison,
        "Metric": metric,
        "Field": field,
        "Actual": actual,
        "Expected": expected,
        "Status": "PASS" if passed else "REVIEW"
    })

def compare_number(table, comparison, metric, field, actual, expected):
    try:
        a = float(actual)
        e = float(expected)
        passed = abs(a - e) <= TOL
    except (ValueError, TypeError):
        a, e, passed = actual, expected, False
    add_check(table, comparison, metric, field, a, e, passed)

def compare_bool(table, comparison, field, actual, expected):
    a = str(actual).strip().lower() in ("true", "1", "yes")
    e = str(expected).strip().lower() in ("true", "1", "yes")
    add_check(table, comparison, "", field, a, e, a == e)

def verify_pairwise(table_name, table_file, stage_dir):
    table = pd.read_csv(TABLES / table_file)
    boot = pd.read_csv(stage_dir / "paired_bootstrap_difference_confidence_intervals.csv")
    perm = pd.read_csv(stage_dir / "paired_permutation_tests.csv")

    # Standardize source column names.
    boot = boot.rename(columns={
        "Comparison": "Comparison",
        "comparison": "Comparison",
        "Metric": "Metric",
        "metric": "Metric",
        "Observed_Difference_First_Minus_Second": "Boot_Diff",
        "difference_first_minus_second": "Boot_Diff",
        "CI_95_Lower": "CI_Lower",
        "ci_2.5": "CI_Lower",
        "CI_95_Upper": "CI_Upper",
        "ci_97.5": "CI_Upper"
    })

    perm = perm.rename(columns={
        "Comparison": "Comparison",
        "comparison": "Comparison",
        "Metric": "Metric",
        "metric": "Metric",
        "Difference_First_Minus_Second": "Perm_Diff",
        "difference_first_minus_second": "Perm_Diff",
        "Permutation_P_Value": "Raw_P",
        "p_raw": "Raw_P",
        "Holm_Adjusted_P_Value": "Holm_P",
        "p_holm": "Holm_P",
        "Significant_At_0.05": "Significant",
        "significant_holm_0.05": "Significant"
    })

    for df in (table, boot, perm):
        df["_comparison_key"] = df["Comparison"].apply(key)
        df["_metric_key"] = df["Metric"].apply(key)

    if len(table) != len(boot) or len(table) != len(perm):
        add_check(table_name, "ALL", "", "Row count", len(table),
                  f"{len(boot)} bootstrap / {len(perm)} permutation rows", False)

    if table.duplicated(["_comparison_key", "_metric_key"]).any():
        add_check(table_name, "ALL", "", "Duplicate table keys", "Found", "None", False)

    if boot.duplicated(["_comparison_key", "_metric_key"]).any():
        add_check(table_name, "ALL", "", "Duplicate bootstrap keys", "Found", "None", False)

    if perm.duplicated(["_comparison_key", "_metric_key"]).any():
        add_check(table_name, "ALL", "", "Duplicate permutation keys", "Found", "None", False)

    boot_lookup = boot.set_index(["_comparison_key", "_metric_key"])
    perm_lookup = perm.set_index(["_comparison_key", "_metric_key"])

    for _, row in table.iterrows():
        k = (row["_comparison_key"], row["_metric_key"])
        comparison, metric = row["Comparison"], row["Metric"]

        if k not in boot_lookup.index or k not in perm_lookup.index:
            add_check(table_name, comparison, metric, "Source record", "Missing",
                      "Matching bootstrap and permutation records", False)
            continue

        b = boot_lookup.loc[k]
        p = perm_lookup.loc[k]

        # Reported point estimate comes from permutation output.
        compare_number(table_name, comparison, metric, "Difference (pp)",
                       row["Difference (percentage points)"], float(p["Perm_Diff"]) * 100)

        # Confidence interval comes from bootstrap output.
        compare_number(table_name, comparison, metric, "95% CI lower (pp)",
                       row["95% CI lower (percentage points)"], float(b["CI_Lower"]) * 100)
        compare_number(table_name, comparison, metric, "95% CI upper (pp)",
                       row["95% CI upper (percentage points)"], float(b["CI_Upper"]) * 100)

        compare_number(table_name, comparison, metric, "Raw permutation p-value",
                       row["Raw permutation p-value"], p["Raw_P"])
        compare_number(table_name, comparison, metric, "Holm-adjusted p-value",
                       row["Holm-adjusted p-value"], p["Holm_P"])
        compare_bool(table_name, comparison, "Significant after correction",
                     row["Significant after correction"], p["Significant"])

    print(f"{table_name}: checked {len(table)} rows against original source files.")

def verify_mcnemar():
    table = pd.read_csv(TABLES / "Table_4_McNemar_Tests.csv")

    sources = [
        (STAGE12 / "mcnemar_exact_tests.csv", "Training ablations"),
        (STAGE11 / "mcnemar_exact_tests.csv", "Image enhancement")
    ]

    source_frames = []

    # Normalize each source BEFORE concatenation.
    # Stage 4.11 and Stage 4.12 use different column capitalization.
    aliases = {
        "comparison": "Comparison",
        "first_only_correct": "First_Only_Correct",
        "second_only_correct": "Second_Only_Correct",
        "discordant_pairs": "Discordant_Pairs",
        "mcnemar_exact_p_value": "Raw_P_Value",
        "p_raw": "Raw_P_Value",
        "holm_adjusted_p_value": "Holm_Adjusted_P_Value",
        "p_holm": "Holm_Adjusted_P_Value",
        "significant_at_0.05": "Significant",
        "significant_holm_0.05": "Significant"
    }

    for path, family in sources:
        df = pd.read_csv(path)

        rename_map = {
            column: aliases[column.strip().lower()]
            for column in df.columns
            if column.strip().lower() in aliases
        }

        df = df.rename(columns=rename_map)
        df["Experiment_Family"] = family
        source_frames.append(df)

    source = pd.concat(source_frames, ignore_index=True)

    required_columns = [
        "Comparison",
        "Experiment_Family",
        "First_Only_Correct",
        "Second_Only_Correct",
        "Discordant_Pairs",
        "Raw_P_Value",
        "Holm_Adjusted_P_Value",
        "Significant"
    ]

    for column in required_columns:
        if column not in table.columns:
            raise ValueError(f"Table 4 missing column: {column}")
        if column not in source.columns:
            raise ValueError(f"Original McNemar sources missing column: {column}")

    for df in (table, source):
        df["_comparison_key"] = df["Comparison"].apply(key)
        df["_family_key"] = df["Experiment_Family"].apply(key)

    if len(table) != len(source):
        add_check(
            "Table 4", "ALL", "", "Row count",
            len(table), len(source), False
        )

    if table.duplicated(["_family_key", "_comparison_key"]).any():
        add_check(
            "Table 4", "ALL", "", "Duplicate table keys",
            "Found", "None", False
        )

    if source.duplicated(["_family_key", "_comparison_key"]).any():
        add_check(
            "Table 4", "ALL", "", "Duplicate source keys",
            "Found", "None", False
        )

    source_lookup = source.set_index(
        ["_family_key", "_comparison_key"]
    )

    fields = [
        "First_Only_Correct",
        "Second_Only_Correct",
        "Discordant_Pairs",
        "Raw_P_Value",
        "Holm_Adjusted_P_Value"
    ]

    for _, row in table.iterrows():
        k = (row["_family_key"], row["_comparison_key"])
        comparison = row["Comparison"]

        if k not in source_lookup.index:
            add_check(
                "Table 4", comparison, "", "Source record",
                "Missing", "Matching original McNemar record", False
            )
            continue

        original = source_lookup.loc[k]

        for field in fields:
            compare_number(
                "Table 4",
                comparison,
                "",
                field,
                row[field],
                original[field]
            )

        compare_bool(
            "Table 4",
            comparison,
            "Significant",
            row["Significant"],
            original["Significant"]
        )

    print(f"Table 4: checked {len(table)} rows against original source files.")

print("=" * 72)
print("STAGE 4.17.12 — STATISTICAL TABLE VERIFICATION")
print("=" * 72)

verify_pairwise(
    "Table 2",
    "Table_2_Training_Comparisons.csv",
    STAGE12
)

verify_pairwise(
    "Table 3",
    "Table_3_Enhancement_Comparisons.csv",
    STAGE11
)

verify_mcnemar()

audit = pd.DataFrame(checks)
audit_path = OUTPUT / "stage4_17_12_statistical_table_crosscheck.csv"
audit.to_csv(audit_path, index=False)

passed = int((audit["Status"] == "PASS").sum())
review = int((audit["Status"] == "REVIEW").sum())

report = [
    "# Stage 4.17.12 — Statistical Table Verification",
    "",
    "## Scope",
    "",
    "- Table 2: training comparisons against Stage 4.12 source CSVs.",
    "- Table 3: enhancement comparisons against Stage 4.11 source CSVs.",
    "- Table 4: McNemar tests against Stage 4.11 and Stage 4.12 source CSVs.",
    "- Point estimates are checked against permutation outputs.",
    "- Confidence intervals are checked against paired bootstrap outputs.",
    "- P-values, Holm-adjusted p-values and significance flags are checked against original statistical outputs.",
    "",
    "## Results",
    "",
    f"- Total field-level checks: {len(audit)}",
    f"- Passed: {passed}",
    f"- Require review: {review}",
    "",
    f"- Table 2 rows: {len(pd.read_csv(TABLES / 'Table_2_Training_Comparisons.csv'))}",
    f"- Table 3 rows: {len(pd.read_csv(TABLES / 'Table_3_Enhancement_Comparisons.csv'))}",
    f"- Table 4 rows: {len(pd.read_csv(TABLES / 'Table_4_McNemar_Tests.csv'))}",
    "",
    "## Overall status",
    "",
    ("PASS — all implemented field-level comparisons passed."
     if review == 0 else
     "REVIEW REQUIRED — one or more comparisons did not pass."),
    "",
    "The audit checks consistency with the supplied original statistical CSVs. "
    "It does not independently validate the experimental design, statistical assumptions, "
    "or external generalizability.",
    "",
    f"Detailed results: {audit_path.as_posix()}",
    ""
]

report_path = VALIDATION / "Stage4_17_12_Statistical_Table_Verification.md"
report_path.write_text("\n".join(report), encoding="utf-8")

print("\n" + "=" * 72)
print(f"Total checks: {len(audit)}")
print(f"PASS: {passed}")
print(f"REVIEW: {review}")
print("Detailed CSV:", audit_path)
print("Markdown report:", report_path)

if review == 0:
    print("\nALL IMPLEMENTED STATISTICAL TABLE CHECKS PASSED.")
else:
    print("\nREVIEW REQUIRED — inspect the detailed audit CSV.")
