# Stage 4.17.12 — Statistical Table Verification

## Scope

- Table 2: training comparisons against Stage 4.12 source CSVs.
- Table 3: enhancement comparisons against Stage 4.11 source CSVs.
- Table 4: McNemar tests against Stage 4.11 and Stage 4.12 source CSVs.
- Point estimates are checked against permutation outputs.
- Confidence intervals are checked against paired bootstrap outputs.
- P-values, Holm-adjusted p-values and significance flags are checked against original statistical outputs.

## Results

- Total field-level checks: 216
- Passed: 216
- Require review: 0

- Table 2 rows: 15
- Table 3 rows: 15
- Table 4 rows: 6

## Overall status

PASS — all implemented field-level comparisons passed.

The audit checks consistency with the supplied original statistical CSVs. It does not independently validate the experimental design, statistical assumptions, or external generalizability.

Detailed results: ml/experiments/Stage4_14_Manuscript_Validation/audit/stage4_17_12_statistical_table_crosscheck.csv
